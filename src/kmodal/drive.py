"""Persistent storage on Google Drive for kmodal jobs, via rclone.

This is a sync, not a mount. The Drive folder is copied to a local folder when the job
starts, and new or changed files are copied back every few minutes and when the job ends.
Files are never deleted from Drive.
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import subprocess
import threading
import urllib.request
import zipfile

__all__ = ["drive_path", "drive_commit"]

RCLONE_VERSION = "v1.76.1"
RCLONE_SHA256 = "76e009a1d5d9325eeec3f9e0f6140c48f7b06a8cc66cec4d8ce8f1024ffa6c31"  # linux-amd64 zip
REMOTE = "gdrive"
STATE_DIR = "/tmp/kmodal_drive_state"  # config and binary, kept out of /kaggle/working
LOCAL_DIR = "/tmp/kmodal_drive"

_active: "_Drive | None" = None


def drive_path() -> str:
    """Folder synced with Google Drive. Outside a kmodal job this is just ./kmodal_drive."""
    if _active:
        return _active.local
    if os.environ.get("KMODAL_REMOTE") == "1":
        raise RuntimeError('No Drive folder for this job. Set @app.function(drive="folder/on/drive").')
    os.makedirs("kmodal_drive", exist_ok=True)
    return os.path.abspath("kmodal_drive")


def drive_commit() -> None:
    """Copy new and changed files to Drive now. Raises if the copy fails. Does nothing outside a kmodal job."""
    if _active:
        _active.push()
    elif os.environ.get("KMODAL_REMOTE") == "1":
        drive_path()  # raises the "no Drive folder" error


def clean_folder(folder: str) -> str:
    parts = [p for p in folder.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"drive= needs a folder path such as 'kmodal/myproj', got {folder!r}")
    return "/".join(parts)


def _load_conf(secret: str) -> str:
    conf = os.environ.get(secret)
    if not conf:
        try:
            from kaggle_secrets import UserSecretsClient
            conf = UserSecretsClient().get_secret(secret)
        except Exception as e:
            raise RuntimeError(
                f"Google Drive sync needs the Kaggle Secret {secret!r}, which this job can't read ({e}). "
                "Create it and attach it to this kernel in the Kaggle editor (Add-ons > Secrets).") from e
    if f"[{REMOTE}]" not in conf:
        raise RuntimeError(f"Secret {secret!r} must be an rclone config with a [{REMOTE}] section.")
    return conf.strip() + "\n"


def _rclone_exe() -> str:
    found = shutil.which("rclone")
    if found:
        return found
    name = f"rclone-{RCLONE_VERSION}-linux-amd64"
    url = f"https://github.com/rclone/rclone/releases/download/{RCLONE_VERSION}/{name}.zip"
    print(f"[kmodal] downloading rclone {RCLONE_VERSION}", flush=True)
    with urllib.request.urlopen(url, timeout=120) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != RCLONE_SHA256:
        raise RuntimeError("rclone download failed its checksum")
    exe = os.path.join(STATE_DIR, "rclone")
    with zipfile.ZipFile(io.BytesIO(data)) as z, open(exe, "wb") as f:
        f.write(z.read(f"{name}/rclone"))
    os.chmod(exe, 0o755)
    return exe


class _Drive:
    def __init__(self, folder: str, conf: str, local: str):
        self.remote, self.local = f"{REMOTE}:{folder}", local
        os.makedirs(local, exist_ok=True)
        os.makedirs(STATE_DIR, mode=0o700, exist_ok=True)
        self.conf = os.path.join(STATE_DIR, "rclone.conf")
        with open(os.open(self.conf, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
            f.write(conf)
        self.exe = _rclone_exe()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _rclone(self, *args: str) -> None:
        with self._lock:
            p = subprocess.run([self.exe, "--config", self.conf, *args], capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"rclone {args[0]} failed: {p.stderr.strip()[-1500:]}")

    def pull(self) -> None:
        self._rclone("mkdir", self.remote)
        self._rclone("copy", self.remote, self.local)

    def push(self, *flags: str) -> None:
        self._rclone("copy", self.local, self.remote, *flags)

    def start_background(self, every: float) -> None:
        def loop():
            while not self._stop.wait(every):
                try:
                    self.push("--min-age", "15s")  # skip files that may still be being written
                except Exception as e:
                    print(f"[kmodal] warning: Drive sync failed, will retry: {e}", flush=True)
        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join()
        self.push()


def start(folder: str, secret: str, every: float | None) -> None:
    """Called by the runner before the user's function. Raises if Drive can't be reached."""
    global _active
    d = _Drive(clean_folder(folder), _load_conf(secret), LOCAL_DIR)
    d.pull()
    print(f"[kmodal] restored Drive folder {folder!r} to {d.local}", flush=True)
    _active = d
    if every:
        d.start_background(every)


def finish() -> str | None:
    """Called by the runner after the user's function. Returns an error message instead of raising."""
    global _active
    d, _active = _active, None
    if d is None:
        return None
    try:
        d.close()
        print("[kmodal] final Drive sync done", flush=True)
        return None
    except Exception as e:
        print(f"[kmodal] warning: final Drive sync failed: {e}", flush=True)
        return str(e)
