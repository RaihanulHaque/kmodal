"""kmodal command line.

    kmodal run train.py::train --lr 3e-4 --epochs 5   # run a function on Kaggle
    kmodal run train.py::prep --gpu none               # plain (undecorated) functions work too
    kmodal quota                                       # GPU/TPU hours left
    kmodal ls                                          # your kmodal jobs
    kmodal status <job>    kmodal logs <job>    kmodal output <job>
    kmodal upload ./data my-data                       # local folder -> Kaggle dataset
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import kmodal


def _kaggle_passthrough(*args: str) -> int:
    exe = kmodal._kaggle_exe()
    return subprocess.call([exe, "-W", *args])


def _ref(job: str) -> str:
    return job if "/" in job else f"{kmodal._owner()}/{kmodal._slugify(job)}"


def _parse_value(v: str):
    try:
        return ast.literal_eval(v)
    except (ValueError, SyntaxError):
        return v


def _parse_kwargs(extra: list[str]) -> dict:
    kw, i = {}, 0
    while i < len(extra):
        tok = extra[i]
        if not tok.startswith("--"):
            raise SystemExit(f"unexpected argument {tok!r}; pass function args as --name value")
        key = tok[2:]
        if "=" in key:
            key, val = key.split("=", 1)
            i += 1
        elif i + 1 < len(extra) and not extra[i + 1].startswith("--"):
            val = extra[i + 1]
            i += 2
        else:
            val, i = "True", i + 1
        kw[key.replace("-", "_")] = _parse_value(val)
    return kw


def _load_target(target: str):
    if "::" not in target:
        raise SystemExit("target must look like path/to/file.py::function_name")
    file, name = target.rsplit("::", 1)
    path = Path(file).resolve()
    if not path.is_file():
        raise SystemExit(f"no such file: {file}")
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    try:
        return path, getattr(mod, name)
    except AttributeError:
        raise SystemExit(f"{file} has no function {name!r}")


def cmd_run(a, extra):
    path, fn = _load_target(a.target)
    if not isinstance(fn, kmodal.Function):
        gpu = None if (a.gpu or "T4").lower() in ("none", "cpu") else (a.gpu or "T4")
        opts = dict(gpu=gpu, pip=a.pip or [], datasets=a.dataset or [], timeout=a.timeout)
        fn = kmodal.App(a.app or path.stem).function(**opts)(fn)
    elif a.gpu or a.pip or a.dataset or a.timeout:
        o = dict(fn.opts)
        if a.gpu:
            o["gpu"] = None if a.gpu.lower() in ("none", "cpu") else a.gpu
        o["pip"] = o["pip"] + (a.pip or [])
        o["datasets"] = o["datasets"] + (a.dataset or [])
        o["timeout"] = a.timeout or o["timeout"]
        fn = kmodal.Function(fn.app, fn.fn, o)
    result = fn.spawn(**_parse_kwargs(extra), _stream=not a.no_logs).get()
    print(json.dumps(result, indent=2, default=repr) if not isinstance(result, str) else result)


def cmd_ls(a, extra):
    return _kaggle_passthrough("kernels", "list", "--mine", "--page-size", "100", *(["-s", a.search] if a.search else []))


def main(argv=None):
    p = argparse.ArgumentParser(prog="kmodal", allow_abbrev=False, description="Modal-style remote functions on Kaggle GPUs.")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", allow_abbrev=False, help="run file.py::function on Kaggle; extra --name value pairs become kwargs")
    r.add_argument("target")
    r.add_argument("--gpu", help="T4 | P100 | TPU | none (overrides the decorator)")
    r.add_argument("--pip", action="append", help="extra pip package (repeatable)")
    r.add_argument("--dataset", action="append", help="owner/slug dataset to attach (repeatable)")
    r.add_argument("--timeout", type=int, help="seconds")
    r.add_argument("--app", help="app name for undecorated functions (default: file name)")
    r.add_argument("--no-logs", action="store_true", help="don't stream logs")

    sub.add_parser("quota", help="GPU/TPU hours used and left")
    ls = sub.add_parser("ls", help="list your Kaggle kernels")
    ls.add_argument("-s", "--search")
    for name, h in (("status", "job status"), ("logs", "stream a job's logs"), ("output", "download a job's outputs")):
        s = sub.add_parser(name, help=h)
        s.add_argument("job", help="slug (e.g. myproj-train) or owner/slug")
        if name == "output":
            s.add_argument("-p", "--path", default=None)
    up = sub.add_parser("upload", help="create/version a Kaggle dataset from a local folder")
    up.add_argument("dir")
    up.add_argument("name")
    up.add_argument("-m", "--message", default="kmodal upload")
    up.add_argument("--public", action="store_true")

    a, extra = p.parse_known_args(argv)
    if extra and a.cmd != "run":
        p.error(f"unrecognized arguments: {' '.join(extra)}")
    try:
        if a.cmd == "run":
            cmd_run(a, extra)
        elif a.cmd == "quota":
            return _kaggle_passthrough("quota")
        elif a.cmd == "ls":
            return cmd_ls(a, extra)
        elif a.cmd == "status":
            return _kaggle_passthrough("kernels", "status", _ref(a.job))
        elif a.cmd == "logs":
            return _kaggle_passthrough("kernels", "logs", "-f", _ref(a.job))
        elif a.cmd == "output":
            ref = _ref(a.job)
            path = a.path or str(Path("kmodal_outputs") / ref.split("/")[1])
            Path(path).mkdir(parents=True, exist_ok=True)
            rc = _kaggle_passthrough("kernels", "output", ref, "-p", path, "-o")
            print(f"[kmodal] outputs in {path}/")
            return rc
        elif a.cmd == "upload":
            kmodal.upload(a.dir, a.name, message=a.message, public=a.public)
    except kmodal.RemoteError as e:
        print(f"[kmodal] remote error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[kmodal] stopped waiting; the job keeps running on Kaggle (see `kmodal status`).", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
