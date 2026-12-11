# kmodal

**Modal-style remote functions on free Kaggle GPUs.** Decorate a Python function, call `.remote()`, and it runs on a Kaggle T4 x2 (or TPU). You see the logs live, and the return value comes back to your laptop.

```python
import kmodal

app = kmodal.App("myproj")

@app.function(gpu="T4", pip=["peft"], datasets=["me/my-data"])
def train(lr: float):
    import torch
    ...
    torch.save(model.state_dict(), "model.pt")   # downloaded to ./kmodal_outputs/myproj-train/
    return {"loss": loss.item()}

if __name__ == "__main__":
    print(train.remote(lr=3e-4))
```

```text
[kmodal] pushed you/myproj-train v1  https://www.kaggle.com/code/you/myproj-train
[kmodal] you/myproj-train: queued (1s)
[kmodal] you/myproj-train: running (16s)
step 0 loss 23.0628
step 50 loss 0.0108
...
[kmodal] you/myproj-train: complete (32s)
{'loss': 0.0099}
```

Under the hood it's just the official Kaggle CLI: no servers, no Docker, and it uses Kaggle's free weekly GPU quota (about 30 h).

## Install

```bash
pip install git+https://github.com/RaihanulHaque/kmodal
```

```bash
kaggle auth login
```

Also verify your phone number on kaggle.com (Settings). Without it, kernels get no GPU and no internet.

## Python API

| Modal | kmodal |
|---|---|
| `modal.App("x")` | `kmodal.App("x")` |
| `@app.function(gpu="T4")` | same. `gpu`: `"T4"` (T4 x2), `"P100"`, `"TPU"` (v5e-8), `None` = CPU, or any raw Kaggle accelerator id |
| `image.pip_install(...)` | `pip=[...]` (installed when the job starts; Kaggle's image already has torch, transformers, etc.) |
| `f.remote(...)` | `f.remote(...)`: streams logs, blocks, returns the value |
| `f.spawn(...)` + `.get()` | same; returns a `Call` with `.wait()`, `.download()`, `.get()` |
| `f.map(xs)` | `f.map(xs, max_concurrency=2)`: one Kaggle job per item |
| `f.local(...)` | same |
| Volumes | `kmodal.upload("./data", "my-data")` → `datasets=["you/my-data"]`; read with `kmodal.input_path("my-data")` |
| Persistent folder | `drive="kmodal/myproj"` syncs a Google Drive folder (experimental, see below) |
| Chaining jobs | `kernels=["you/myproj-train"]` mounts another job's outputs |
| Secrets | `secrets=["HF_TOKEN"]` → env var (add the secret in the Kaggle UI and attach it to the kernel; not yet verified that it stays attached across pushes) |
| Timeout | `timeout=3600` (seconds) |

Other options: `include=["configs/", "data.yaml"]` (extra local files shipped with the code), `models=[...]`, `competitions=[...]`, `internet=False`, `private=True` (default), `name="custom-slug"`. `kmodal.is_remote()` tells you whether code is running inside a job.

Files the function writes to its working directory (`/kaggle/working`) are downloaded to `./kmodal_outputs/<slug>/`, along with the full `.log`.

## CLI

```bash
kmodal run train.py::train --lr 3e-4 --epochs 5   # kwargs parsed as Python literals
kmodal run prep.py::prep --gpu none               # undecorated functions work too
kmodal quota                                      # GPU/TPU hours used / left
kmodal ls                                         # your kernels
kmodal status myproj-train
kmodal logs myproj-train                          # re-attach to a running job
kmodal output myproj-train                        # download outputs
kmodal upload ./data my-data                      # folder → private Kaggle dataset
```

`run` also takes `--pip`, `--dataset` (both repeatable), `--timeout`, and `--no-logs`. Ctrl-C stops waiting, but the job keeps running on Kaggle.

## Google Drive sync (experimental)

Keeps checkpoints and results in a Google Drive folder, so the next run can resume from them.

```python
@app.function(gpu="T4", drive="kmodal/myproj", timeout=6*3600)
def train():
    ckpt = os.path.join(kmodal.drive_path(), "last.pt")   # restored from Drive before this runs
    start = torch.load(ckpt)["epoch"] + 1 if os.path.exists(ckpt) else 0
    for epoch in range(start, 100):
        ...
        torch.save({"epoch": epoch, "model": model.state_dict()}, ckpt)
        kmodal.drive_commit()                             # optional: copy to Drive right now
```

It's a sync through [rclone](https://rclone.org), not a mount. The folder is downloaded when the job starts. New and changed files are uploaded every `drive_every` seconds (default 300, `None` for only at the end), on `kmodal.drive_commit()`, and when the function returns or raises.

**Setup**

1. Install rclone locally and sign in. The `drive.file` scope limits the token to files rclone itself created:
   ```bash
   rclone config create gdrive drive scope=drive.file
   ```
2. Print that one section, and save all of it, including the `[gdrive]` line, as a Kaggle Secret named `RCLONE_CONF` (or pass `drive_secret="OTHER_NAME"`):
   ```bash
   rclone config show gdrive
   ```
3. Attach the secret to the job's kernel in the Kaggle editor (Add-ons > Secrets). The kernel has to exist first, so the first run fails with a message saying the secret is missing.

Treat that config as a password: never commit it.

**Good to know**

- Let kmodal create the Drive folder. With `drive.file`, rclone can't see folders you made by hand.
- The whole folder is downloaded at the start of every run. Keep training data in Kaggle datasets.
- Files are never deleted from Drive, so clean up old checkpoints yourself.
- If the session is killed, anything since the last sync is lost. Call `drive_commit()` after checkpoints you care about.
- If the last sync fails, you still get the return value, plus a warning.
- `.map` gives each item its own subfolder (`m0`, `m1`, ...).
- In local runs, `drive_path()` is just `./kmodal_drive` and nothing is uploaded.

## How it works

1. kmodal zips the code that defines your function: a plain script ships as just that file, and a module inside a package ships the whole package's `.py` files. kmodal itself and anything in `include=` go in too. The zip is base64-embedded in a generated `kmodal_run.py`.
2. Arguments are pickled (protocol 4) and embedded as well. Only **data** is pickled, never code, so your local Python version doesn't need to match Kaggle's.
3. `kaggle kernels push` runs it as a private script kernel `<you>/<app>-<function>`. Each call is a new version of that kernel.
4. Locally, kmodal checks the status, streams `kaggle kernels logs -f`, then runs `kaggle kernels output` and unpickles the result. Remote exceptions are raised as `kmodal.RemoteError` with the remote traceback.

## Limits and gotchas

- **Cold start:** about 15 s to 3 min of queueing and boot per call. Good for jobs that take minutes to hours, not for quick calls.
- **Quota:** about 30 GPU-hours a week and up to about 12 h per session. Use `timeout=` so a stuck job can't burn hours.
- **Return values:** return plain Python, numpy, or CPU tensors (unpickling needs the same libraries locally). Return big things as files.
- **Script files only:** the function must live in a `.py` file, not a notebook cell. Code under `if __name__ == "__main__":` doesn't run remotely.
- **No nesting:** calling `.remote()` from inside a remote job isn't supported.
- **No serving:** web endpoints aren't possible on Kaggle.
- **Big data:** put data in Kaggle datasets (`kmodal upload`), not in `include=`. The code bundle is meant to stay small.
- **Fair use:** follow Kaggle's terms of use.

## License

MIT
