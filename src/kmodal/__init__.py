"""kmodal: a tiny Modal-style wrapper around the Kaggle CLI.

    import kmodal
    app = kmodal.App("myproj")

    @app.function(gpu="T4", pip=["transformers"])
    def train(lr):
        ...
        return {"loss": 0.1}

    if __name__ == "__main__":
        print(train.remote(lr=3e-4))

How it works: the file that defines the function (or its whole package, if it
lives in one), plus kmodal itself and any `include=` paths, is zipped and base64-embedded in a generated runner script.
The runner is pushed as a Kaggle script kernel; it imports your module there,
calls the function, and pickles the return value into /kaggle/working. Locally
we stream logs, wait for completion, download the outputs and unpickle the result.

Only *data* is pickled (args and return value), never code, so a local Python
version that differs from Kaggle's is fine.
"""

from __future__ import annotations

import base64
import concurrent.futures as cf
import glob
import inspect
import io
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Callable, Iterable

from .drive import clean_folder as _clean_folder, drive_commit, drive_path

__version__ = "0.1.0"

__all__ = ["App", "Function", "Call", "RemoteError", "upload", "input_path", "is_remote",
           "drive_path", "drive_commit"]

PICKLE_PROTOCOL = 4  # readable by every Python Kaggle is likely to run
RESULT_FILE = "kmodal_result.pkl"
RUNNER_FILE = "kmodal_run.py"
ACCELERATORS = {
    "T4": "NvidiaTeslaT4",       # GPU T4 x2
    "P100": "NvidiaTeslaP100",   # retired upstream, Kaggle swaps in a replacement
    "TPU": "TpuV5E8",
}
TERMINAL = ("complete", "error", "cancel")
_LOG_NOISE = re.compile(r"NbConvertApp|SyntaxWarning: invalid escape|cells\[i\]\[c\] = re\.sub|text = re\.sub\(r'_'")


def is_remote() -> bool:
    """True when running inside a kmodal job on Kaggle."""
    return os.environ.get("KMODAL_REMOTE") == "1"


def input_path(name: str) -> str:
    """Find where an attached dataset/kernel/model `name` (slug or owner/slug) is mounted under /kaggle/input."""
    slug = name.rstrip("/").split("/")[-1]
    direct = f"/kaggle/input/{slug}"
    if os.path.isdir(direct):
        return direct
    hits = sorted(glob.glob(f"/kaggle/input/**/{slug}", recursive=True), key=len)
    if hits:
        return hits[0]
    raise FileNotFoundError(f"{name!r} not mounted under /kaggle/input")


class RemoteError(RuntimeError):
    """The remote function raised, or the Kaggle run failed."""

    def __init__(self, msg: str, remote_traceback: str = ""):
        super().__init__(msg + (f"\n\n--- remote traceback ---\n{remote_traceback}" if remote_traceback else ""))
        self.remote_traceback = remote_traceback


# --------------------------------------------------------------------------- CLI helpers

def _kaggle_exe() -> str:
    local = os.path.join(os.path.dirname(sys.executable), "kaggle")  # prefer the one in this env
    return local if os.path.exists(local) else (shutil.which("kaggle") or "kaggle")


def _kaggle(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    exe = _kaggle_exe()
    p = subprocess.run([exe, "-W", *args], capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args)} failed:\n{p.stdout}\n{p.stderr}".strip())
    return p


_owner_cache: str | None = None


def _owner() -> str:
    global _owner_cache
    if _owner_cache:
        return _owner_cache
    owner = os.environ.get("KMODAL_OWNER") or os.environ.get("KAGGLE_USERNAME")
    if not owner:
        out = _kaggle("config", "view", check=False)
        m = re.search(r"username:\s*(\S+)", out.stdout + out.stderr)
        if not m:
            raise RuntimeError("Can't find your Kaggle username. Run `kaggle auth login`, "
                               "or set KMODAL_OWNER=<your-kaggle-username>.")
        owner = m.group(1)
    _owner_cache = owner
    return owner


def _slugify(s: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
    s = (s or "kmodal-job")[:50].strip("-")
    return s if len(s) >= 5 else (s + "-job")[:50]


# --------------------------------------------------------------------------- packaging

def _py_files(d: Path) -> list[Path]:
    return [f for f in d.rglob("*.py") if "__pycache__" not in f.parts]


def _module_layout(fn: Callable) -> tuple[Path, str, list[Path]]:
    """Return (import root, dotted module name, files to ship) for the module defining fn.
    A plain script ships just that file; a module inside a package ships the whole top-level package's .py files."""
    src = inspect.getsourcefile(fn)
    if not src or not os.path.isfile(src):
        raise RuntimeError("kmodal needs the function to live in a .py file (not a notebook/REPL cell).")
    path = Path(src).resolve()
    mod = fn.__module__
    if mod == "__main__":  # `python -m pkg.mod` keeps the real name in __spec__
        spec = getattr(sys.modules.get("__main__"), "__spec__", None)
        mod = spec.name if spec and spec.name else path.stem
    parts = mod.split(".")
    if parts[-1] == "__init__" or path.stem != parts[-1] and path.name != "__init__.py":
        parts = [path.stem]  # loaded under an unexpected name; treat as a plain script
    depth = len(parts) if path.name == "__init__.py" else len(parts) - 1
    root = path.parents[depth] if depth else path.parent
    files = _py_files(root / parts[0]) if len(parts) > 1 or path.name == "__init__.py" else [path]
    return root, ".".join(parts), files


def _zip_sources(root: Path, files: list[Path], include: list[str], include_base: Path) -> bytes:
    buf = io.BytesIO()
    pkg = Path(__file__).resolve().parent
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        seen = set()

        def add(f: Path, arc: str):
            if arc not in seen:
                seen.add(arc)
                z.write(f, arc)

        for f in files:
            add(f, str(f.relative_to(root)))
        for f in _py_files(pkg):  # ship kmodal itself so `import kmodal` works on Kaggle
            add(f, str(Path("kmodal") / f.relative_to(pkg)))
        for inc in include:
            p = Path(inc)
            p = p if p.is_absolute() else (include_base / p)
            inc_files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts]
            if not inc_files:
                raise FileNotFoundError(f"include path not found or empty: {inc}")
            for f in inc_files:
                try:
                    arc = f.resolve().relative_to(root.resolve())
                except ValueError:
                    arc = f.relative_to(p.parent)
                add(f, str(arc))
    data = buf.getvalue()
    if len(data) > 20 * 1024 * 1024:
        print(f"[kmodal] warning: code bundle is {len(data)/1e6:.0f} MB; put big files in a dataset (kmodal.upload)")
    return data


_RUNNER = r'''# Generated by kmodal. Do not edit.
import base64, importlib, io, os, pickle, subprocess, sys, traceback, zipfile
os.environ["KMODAL_REMOTE"] = "1"
RUN_ID = {run_id!r}
SRC = "/tmp/kmodal_src"
OUT = "/kaggle/working/{result_file}"
DRIVE = {drive!r}  # None or (folder, secret name, seconds between syncs)

def _save(d):
    d["run_id"] = RUN_ID
    with open(OUT, "wb") as f:
        pickle.dump(d, f, protocol={protocol})

def _finish(d):
    """Save the result first, then do the last Drive sync and record any failure."""
    _save(d)
    if DRIVE:
        from kmodal import drive
        err = drive.finish()
        if err:
            d["drive_error"] = err
            _save(d)

try:
    zipfile.ZipFile(io.BytesIO(base64.b64decode({bundle!r}))).extractall(SRC)
    pip = {pip!r}
    if pip:
        print("[kmodal] pip install", *pip, flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pip])
    for name in {secrets!r}:
        try:
            from kaggle_secrets import UserSecretsClient
            os.environ[name] = UserSecretsClient().get_secret(name)
        except Exception as e:
            print(f"[kmodal] warning: secret {{name}} unavailable ({{e}}). Attach it in the notebook's Add-ons > Secrets.", flush=True)
    sys.path.insert(0, SRC)
    os.chdir("/kaggle/working")
    mod = importlib.import_module({module!r})
    fn = getattr(mod, {func!r})
    fn = getattr(fn, "fn", fn)
    args, kwargs = pickle.loads(base64.b64decode({payload!r}))
    if DRIVE:
        from kmodal import drive
        drive.start(*DRIVE)
    print("[kmodal] running {module}.{func}", flush=True)
    value = fn(*args, **kwargs)
except BaseException as e:
    tb = traceback.format_exc()
    print(tb, file=sys.stderr, flush=True)
    _finish({{"ok": False, "error": f"{{type(e).__name__}}: {{e}}", "traceback": tb}})
    raise
result = {{"ok": True, "value": value}}
try:
    pickle.dumps(result, protocol={protocol})
except Exception as e:
    print(f"[kmodal] return value not picklable ({{e}}); returning repr()", flush=True)
    result = {{"ok": True, "value": repr(value), "unpicklable": True}}
_finish(result)
print("[kmodal] done", flush=True)
'''


# --------------------------------------------------------------------------- core

class App:
    def __init__(self, name: str, owner: str | None = None, outputs_dir: str = "kmodal_outputs"):
        self.name = name
        self.owner = owner
        self.outputs_dir = outputs_dir

    def function(self, gpu: str | None = "T4", *, pip: Iterable[str] = (), datasets: Iterable[str] = (),
                 kernels: Iterable[str] = (), models: Iterable[str] = (), competitions: Iterable[str] = (),
                 include: Iterable[str] = (), secrets: Iterable[str] = (), internet: bool = True,
                 timeout: int | None = None, private: bool = True, name: str | None = None,
                 drive: str | None = None, drive_every: float | None = 300, drive_secret: str = "RCLONE_CONF"):
        """Decorator. gpu: "T4" (default, T4 x2), "P100", "TPU", None for CPU, or a raw Kaggle accelerator id.
        datasets/kernels/models/competitions: Kaggle refs mounted read-only under /kaggle/input (see input_path).
        kernels= lets one job read another job's outputs, e.g. kernels=["me/myproj-train"].
        include: extra local files/dirs (relative to your script) shipped with the code.
        secrets: Kaggle Secret names exported as env vars (attach them in the Kaggle UI).
        drive: Google Drive folder to restore at start and sync back (see drive_path, drive_commit).
        drive_every: seconds between background syncs, None for only at the end.
        drive_secret: Kaggle Secret holding an rclone config with a [gdrive] section."""
        if drive is not None:
            drive = _clean_folder(drive)
            if not internet:
                raise ValueError("drive= needs internet=True")
        opts = dict(gpu=gpu, pip=list(pip), datasets=list(datasets), kernels=list(kernels), models=list(models),
                    competitions=list(competitions), include=list(include), secrets=list(secrets),
                    internet=internet, timeout=timeout, private=private, name=name,
                    drive=drive, drive_every=drive_every, drive_secret=drive_secret)

        def deco(fn: Callable) -> Function:
            return Function(self, fn, opts)
        return deco


class Function:
    def __init__(self, app: App, fn: Callable, opts: dict):
        self.app, self.fn, self.opts = app, fn, opts
        self.__name__ = fn.__name__
        self.__doc__ = fn.__doc__
        self.__wrapped__ = fn

    def __call__(self, *args, **kwargs):
        return self.fn(*args, **kwargs)

    def local(self, *args, **kwargs):
        return self.fn(*args, **kwargs)

    @property
    def slug(self) -> str:
        return _slugify(self.opts["name"] or f"{self.app.name}-{self.fn.__name__}")

    def spawn(self, *args, _slug: str | None = None, _stream: bool = True,
              _drive_sub: str = "", **kwargs) -> "Call":
        """Start a run and return immediately with a Call handle."""
        if is_remote():
            raise RuntimeError("Nested .remote() calls inside a Kaggle job are not supported.")
        o = self.opts
        owner = self.app.owner or _owner()
        slug = _slug or self.slug
        root, module, files = _module_layout(self.fn)
        run_id = uuid.uuid4().hex
        payload = pickle.dumps((args, kwargs), protocol=PICKLE_PROTOCOL)
        bundle = _zip_sources(root, files, o["include"], Path(inspect.getsourcefile(self.fn)).resolve().parent)
        drive = (o["drive"] + _drive_sub, o["drive_secret"], o["drive_every"]) if o["drive"] else None
        runner = _RUNNER.format(run_id=run_id, drive=drive, result_file=RESULT_FILE, protocol=PICKLE_PROTOCOL,
                                bundle=base64.b64encode(bundle).decode(), pip=o["pip"], secrets=o["secrets"],
                                module=module, func=self.fn.__name__,
                                payload=base64.b64encode(payload).decode())
        gpu = o["gpu"]
        acc = ACCELERATORS.get(gpu.upper(), gpu) if gpu else None
        meta = {
            "id": f"{owner}/{slug}", "title": slug, "code_file": RUNNER_FILE, "language": "python",
            "kernel_type": "script", "is_private": o["private"],
            "enable_gpu": bool(acc) and not acc.lower().startswith("tpu"),
            "enable_tpu": bool(acc) and acc.lower().startswith("tpu"),
            "enable_internet": o["internet"],
            "dataset_sources": o["datasets"], "kernel_sources": o["kernels"],
            "model_sources": o["models"], "competition_sources": o["competitions"],
        }
        with tempfile.TemporaryDirectory(prefix="kmodal-") as d:
            Path(d, RUNNER_FILE).write_text(runner)
            Path(d, "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
            cmd = ["kernels", "push", "-p", d]
            if acc:
                cmd += ["--accelerator", acc]
            if o["timeout"]:
                cmd += ["-t", str(int(o["timeout"]))]
            out = _kaggle(*cmd)
        text = out.stdout + out.stderr
        if re.search(r"error|invalid|failed", text, re.I) and not re.search(r"success", text, re.I):
            raise RuntimeError(f"kaggle push failed:\n{text}")
        m = re.search(r"version\s+(\d+)", text, re.I)
        url = re.search(r"https://\S+", text)
        call = Call(f"{owner}/{slug}", run_id, int(m.group(1)) if m else None,
                    Path(self.app.outputs_dir) / slug, stream=_stream)
        print(f"[kmodal] pushed {call.kernel}" + (f" v{call.version}" if call.version else "")
              + (f"  {url.group(0)}" if url else ""))
        return call

    def remote(self, *args, **kwargs) -> Any:
        """Run on Kaggle, stream logs, block until done and return the result."""
        return self.spawn(*args, **kwargs).get()

    def map(self, *iterables, max_concurrency: int = 2, kwargs: dict | None = None) -> list:
        """Run one Kaggle job per input (like Modal's .map). Kaggle caps concurrent GPU sessions, so keep this small."""
        # With drive=, each item gets its own subfolder (m0, m1, ...) so parallel jobs don't overwrite each other.
        items = list(zip(*iterables))
        kwargs = kwargs or {}

        def one(i_args):
            i, a = i_args
            return self.spawn(*a, _slug=_slugify(f"{self.slug[:44]}-m{i}"), _stream=False,
                              _drive_sub=f"/m{i}", **kwargs).get()

        with cf.ThreadPoolExecutor(max_workers=max_concurrency) as ex:
            return list(ex.map(one, enumerate(items)))


class Call:
    def __init__(self, kernel: str, run_id: str, version: int | None, output_dir: Path, stream: bool = True):
        self.kernel, self.run_id, self.version = kernel, run_id, version
        self.output_dir, self.stream = output_dir, stream
        self.status: str = "pushed"

    def _poll(self) -> str:
        ref = f"{self.kernel}/{self.version}" if self.version else self.kernel
        p = _kaggle("kernels", "status", ref, check=False)
        if p.returncode != 0 and self.version:
            p = _kaggle("kernels", "status", self.kernel, check=False)
        s = (p.stdout + p.stderr).lower()
        for k in ("complete", "error", "cancel", "running", "queued"):
            if k in s:
                return k
        return "unknown"

    def _follow_logs(self, stop: threading.Event):
        exe = _kaggle_exe()
        while not stop.is_set():
            proc = subprocess.Popen([exe, "-W", "kernels", "logs", "-f", self.kernel],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            got_any = False
            for line in proc.stdout:  # type: ignore[union-attr]
                got_any = True
                if stop.is_set():
                    break
                if _LOG_NOISE.search(line):
                    continue
                sys.stdout.write(line)
                sys.stdout.flush()
            proc.terminate()
            if got_any or stop.wait(10):
                return

    def wait(self, poll: float = 15.0) -> str:
        stop = threading.Event()
        follower = None
        t0, last = time.time(), None
        while True:
            st = self._poll()
            if st != last:
                print(f"[kmodal] {self.kernel}: {st} ({time.time() - t0:.0f}s)")
                last = st
            if st == "running" and self.stream and follower is None:
                follower = threading.Thread(target=self._follow_logs, args=(stop,), daemon=True)
                follower.start()
            if st in TERMINAL:
                if follower:
                    follower.join(timeout=10)
                stop.set()
                self.status = st
                return st
            time.sleep(poll)

    def download(self) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        _kaggle("kernels", "output", self.kernel, "-p", str(self.output_dir), "-o", "-q")
        return self.output_dir

    def _log_tail(self, n: int = 40) -> str:
        for f in sorted(self.output_dir.glob("*.log")):
            try:
                entries = json.loads(f.read_text())
                text = "".join(e.get("data", "") for e in entries)
            except Exception:
                text = f.read_text(errors="replace")
            return "\n".join(text.splitlines()[-n:])
        return ""

    def get(self) -> Any:
        """Wait, download outputs to ./kmodal_outputs/<slug>/, return the function's value (or raise RemoteError)."""
        for attempt in range(40):
            st = self.wait()
            res_file = self.download() / RESULT_FILE
            res = None
            if res_file.exists():
                with open(res_file, "rb") as f:
                    res = pickle.load(f)
            if res is not None and res.get("run_id") != self.run_id and st == "complete":
                # status/output still belong to the previous version; the new run hasn't started yet
                time.sleep(15)
                continue
            break
        if res is None or res.get("run_id") != self.run_id:
            raise RemoteError(f"{self.kernel} ended with status '{st}' and no result. Last log lines:\n{self._log_tail()}")
        if res.get("drive_error"):
            print(f"[kmodal] warning: the last Google Drive sync failed, so Drive may be out of date: {res['drive_error']}")
        if not res["ok"]:
            raise RemoteError(f"{self.kernel}: {res['error']}", res.get("traceback", ""))
        print(f"[kmodal] outputs in {self.output_dir}/")
        return res["value"]


# --------------------------------------------------------------------------- datasets ("volumes")

def upload(local_dir: str, name: str, owner: str | None = None, message: str = "kmodal upload",
           public: bool = False) -> str:
    """Create or version a Kaggle dataset from a local folder. Returns "owner/slug".
    Attach it with @app.function(datasets=[...]) and find it remotely with kmodal.input_path(name)."""
    owner = owner or _owner()
    slug = _slugify(name)
    src = Path(local_dir).resolve()
    if not src.is_dir():
        raise NotADirectoryError(local_dir)
    with tempfile.TemporaryDirectory(prefix="kmodal-ds-") as d:
        for entry in src.iterdir():  # symlink instead of copying big data
            if entry.name != "dataset-metadata.json":
                os.symlink(entry, Path(d, entry.name))
        Path(d, "dataset-metadata.json").write_text(json.dumps(
            {"title": slug, "id": f"{owner}/{slug}", "licenses": [{"name": "CC0-1.0"}]}))
        exists = _kaggle("datasets", "status", f"{owner}/{slug}", check=False)
        if exists.returncode == 0 and "ready" in exists.stdout.lower():
            _kaggle("datasets", "version", "-p", d, "-m", message, "-r", "zip")
        else:
            _kaggle("datasets", "create", "-p", d, "-r", "zip", *(["-u"] if public else []))
    print(f"[kmodal] dataset {owner}/{slug} uploaded (processing can take a minute before it's attachable)")
    return f"{owner}/{slug}"
