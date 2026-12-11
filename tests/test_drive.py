"""Drive sync tests. Kaggle and rclone are faked; the generated runner really executes."""
import os
import subprocess
import sys
import types

import pytest

import kmodal
from kmodal import drive

FAKE_RCLONE = f'''#!{sys.executable}
import os, shutil, sys, time
a = sys.argv[3:]  # drop: --config FILE
root = os.environ["FAKE_DRIVE"]
p = lambda s: os.path.join(root, s[len("gdrive:"):]) if s.startswith("gdrive:") else s
if a[0] == "mkdir":
    os.makedirs(p(a[1]), exist_ok=True)
elif a[0] == "copy":
    if os.path.exists(os.path.join(root, "FAIL_PUSH")) and a[2].startswith("gdrive:"):
        sys.exit("quota exceeded")
    for r, _, fs in os.walk(p(a[1])):
        for f in fs:
            s = os.path.join(r, f)
            if "--min-age" in a and time.time() - os.path.getmtime(s) < 15:
                continue
            d = os.path.join(p(a[2]), os.path.relpath(s, p(a[1])))
            os.makedirs(os.path.dirname(d), exist_ok=True)
            shutil.copy2(s, d)
'''

JOB = '''
import os, kmodal
app = kmodal.App("drivetest", owner="tester")

@app.function(gpu=None, drive="kmodal/proj", drive_every=None)
def step(crash=False):
    f = os.path.join(kmodal.drive_path(), "ckpt.txt")
    n = int(open(f).read()) + 1 if os.path.exists(f) else 1
    open(f, "w").write(str(n))
    if crash:
        raise ValueError("boom")
    return n
'''


@pytest.fixture
def env(tmp_path, monkeypatch):
    bin_dir, remote = tmp_path / "bin", tmp_path / "gdrive"
    bin_dir.mkdir(), remote.mkdir()
    (bin_dir / "rclone").write_text(FAKE_RCLONE)
    (bin_dir / "rclone").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_DRIVE", str(remote))
    monkeypatch.setenv("RCLONE_CONF", "[gdrive]\ntype = drive")
    monkeypatch.setattr(drive, "STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(drive, "LOCAL_DIR", str(tmp_path / "local"))
    monkeypatch.setattr(drive, "_active", None)
    monkeypatch.chdir(tmp_path)
    return remote


@pytest.fixture
def job(env, tmp_path, monkeypatch):
    """Import JOB as a module and make `kaggle` run the generated runner in a fresh subprocess."""
    (tmp_path / "drivejob.py").write_text(JOB)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "drivejob", raising=False)
    state = {"n": 0}

    def fake(*args, check=True):
        out = ""
        if args[:2] == ("kernels", "push"):
            state["n"] += 1
            box = tmp_path / f"box{state['n']}"  # every job starts on a clean machine
            work = state["work"] = box / "working"
            work.mkdir(parents=True)
            code = open(os.path.join(args[3], "kmodal_run.py")).read()
            code = code.replace("/kaggle/working", str(work)).replace("/tmp/kmodal_src", str(box / "src"))
            code = code.replace("drive.start(*DRIVE)", f"drive.LOCAL_DIR = {str(box / 'local')!r}; "
                                f"drive.STATE_DIR = {str(box / 'state')!r}; drive.start(*DRIVE)")
            (box / "run.py").write_text(code)
            p = subprocess.run([sys.executable, "-I", str(box / "run.py")], capture_output=True, text=True)
            state["st"] = "error" if p.returncode else "complete"
        elif args[:2] == ("kernels", "status"):
            out = state["st"]
        elif args[:2] == ("kernels", "output"):
            data = (state["work"] / kmodal.RESULT_FILE).read_bytes()
            open(os.path.join(args[args.index("-p") + 1], kmodal.RESULT_FILE), "wb").write(data)
        return types.SimpleNamespace(stdout=out, stderr="", returncode=0)

    monkeypatch.setattr(kmodal, "_kaggle", fake)
    import drivejob
    return drivejob


def test_next_job_resumes_from_drive(job, env):
    assert job.step.remote() == 1
    assert job.step.remote() == 2
    assert (env / "kmodal/proj/ckpt.txt").read_text() == "2"


def test_files_are_synced_when_the_function_crashes(job, env):
    with pytest.raises(kmodal.RemoteError, match="boom"):
        job.step.remote(crash=True)
    assert (env / "kmodal/proj/ckpt.txt").read_text() == "1"


def test_missing_secret_stops_the_job_before_it_runs(job, env, monkeypatch):
    monkeypatch.delenv("RCLONE_CONF")
    with pytest.raises(kmodal.RemoteError, match="RCLONE_CONF"):
        job.step.remote()
    assert not (env / "kmodal").exists()


def test_failed_final_sync_keeps_the_result_and_warns(job, env, capsys):
    (env / "FAIL_PUSH").touch()
    assert job.step.remote() == 1
    assert "last Google Drive sync failed" in capsys.readouterr().out


def test_map_items_use_separate_folders(job, env):
    assert job.step.map([False, False], max_concurrency=1) == [1, 1]
    assert sorted(p.name for p in (env / "kmodal/proj").iterdir()) == ["m0", "m1"]


def test_background_sync_skips_fresh_files_and_commit_does_not(env):
    drive.start("proj", "RCLONE_CONF", every=0.1)
    old, new = (os.path.join(kmodal.drive_path(), n) for n in ("old", "new"))
    for f in (old, new):
        open(f, "w").write("x")
    os.utime(old, (0, 0))
    for _ in range(100):
        if (env / "proj/old").exists():
            break
        drive._active._stop.wait(0.1)
    assert (env / "proj/old").exists() and not (env / "proj/new").exists()
    kmodal.drive_commit()
    assert (env / "proj/new").exists()
    assert drive.finish() is None


def test_config_file_is_private(env):
    drive.start("proj", "RCLONE_CONF", every=None)
    assert os.stat(drive._active.conf).st_mode & 0o777 == 0o600


@pytest.mark.parametrize("bad", ["", "/", "../x", "a/../b"])
def test_bad_folder_is_rejected(bad):
    with pytest.raises(ValueError):
        kmodal.App("x").function(drive=bad)


def test_local_calls_use_a_plain_folder(env, tmp_path):
    assert kmodal.drive_path() == str(tmp_path / "kmodal_drive")
    kmodal.drive_commit()
