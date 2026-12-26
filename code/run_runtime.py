import argparse
import hashlib
import json
import os
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
import scipy

WORKSPACE = Path(__file__).resolve().parents[1]
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def add_run_args(parser, dataset=True):
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="必须为 AIC/experiments/<run-id> 的精确路径")
    if dataset:
        parser.add_argument("--dataset", choices=("FAFB", "FAFB-full", "BANC", "MCNS"), default="FAFB")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_input_path(path):
    p = Path(path).resolve()
    parts = {x.lower() for x in p.parts}
    if any(x.startswith("dynamics") for x in parts):
        raise ValueError(f"拒绝旧 dynamics 实验输入: {p}")
    if any(x in {"logs", "checkpoints", "experiments"} for x in parts):
        raise ValueError(f"拒绝实验派生输入: {p}")
    return p


class Incomparable(RuntimeError):
    pass


class Run:
    def __init__(self, args, entry):
        if not RUN_ID_RE.fullmatch(args.run_id):
            raise ValueError("run-id 只能含字母、数字、点、下划线和连字符")
        self.run_id = args.run_id
        self.args = args
        self.entry = entry
        self.input_root = validate_input_path(args.input_root)
        if not self.input_root.is_dir():
            raise ValueError(f"input-root 不是目录: {self.input_root}")
        expected = (WORKSPACE / "experiments" / self.run_id).resolve()
        self.out = Path(args.output).resolve()
        if self.out != expected:
            raise ValueError(f"output 必须精确等于 {expected}")
        if self.out.exists():
            raise FileExistsError(f"拒绝覆盖已有 run: {self.out}")
        self.log_path = WORKSPACE / "logs" / f"{self.run_id}.log"
        if self.log_path.exists():
            raise FileExistsError(f"拒绝覆盖已有日志: {self.log_path}")
        self.out.mkdir(parents=True)
        self.log_path.parent.mkdir(exist_ok=True)
        self.started = utc_now()
        self.inputs = {}
        self.outputs = []
        self.status = "running"
        self.log(f"start entry={entry} input_root={self.input_root}")
        self.write_manifest()

    def log(self, message):
        line = f"{utc_now()} {message}\n"
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line)
        print(line, end="", flush=True)

    def input_file(self, relative, required=True):
        p = validate_input_path(self.input_root / relative)
        try:
            p.relative_to(self.input_root)
        except ValueError as e:
            raise ValueError(f"输入越界: {p}") from e
        if not p.is_file():
            if required:
                raise FileNotFoundError(f"缺少输入: {p}")
            return None
        key = str(p.relative_to(self.input_root))
        if key not in self.inputs:
            self.inputs[key] = dict(sha256=sha256(p), bytes=p.stat().st_size)
        return p

    def output_path(self, name):
        if Path(name).is_absolute():
            raise ValueError(f"输出名称不能是绝对路径: {name}")
        p = (self.out / name).resolve()
        try:
            p.relative_to(self.out)
        except ValueError as e:
            raise ValueError(f"输出名称越界: {name}") from e
        return p

    def write(self, name, text):
        p = self.output_path(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        if name != "manifest.json":
            self.outputs.append(name)
        return p

    def write_json(self, name, value):
        return self.write(name, json.dumps(value, indent=2, ensure_ascii=False,
                                           default=_json_default) + "\n")

    def write_csv(self, name, frame):
        p = self.output_path(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        frame.write_csv(p)
        self.outputs.append(name)
        return p

    def write_manifest(self):
        code = {}
        for p in sorted((WORKSPACE / "code").rglob("*.py")):
            code[str(p.relative_to(WORKSPACE))] = sha256(p)
        output_hashes = {}
        for output in sorted(self.out.rglob("*")):
            if output.is_file() and output.name != "manifest.json":
                output_hashes[str(output.relative_to(self.out))] = sha256(output)
        payload = dict(
            run_id=self.run_id, entry=self.entry, status=self.status,
            started_at=self.started, finished_at=getattr(self, "finished", None),
            command=[sys.executable, *sys.argv], cwd=os.getcwd(),
            parameters={k: str(v) if isinstance(v, Path) else v for k, v in vars(self.args).items()},
            input_root=str(self.input_root), output=str(self.out),
            inputs=self.inputs, code_sha256=code,
            outputs=sorted(output_hashes), output_sha256=output_hashes,
            environment=dict(python=sys.version, platform=platform.platform(),
                             numpy=np.__version__, polars=pl.__version__, scipy=scipy.__version__),
        )
        p = self.out / "manifest.json"
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def finish(self, status="completed"):
        self.status = status
        self.finished = utc_now()
        self.write_manifest()
        self.log(f"finish status={status}")

    def fail(self, exc):
        self.status = "failed"
        self.finished = utc_now()
        self.write_json("error.json", dict(type=type(exc).__name__, message=str(exc)))
        self.write_manifest()
        self.log(f"failed {type(exc).__name__}: {exc}")

    def incomparable(self, exc):
        self.status = "completed_incomparable"
        self.finished = utc_now()
        self.write_json("incomparable.json", dict(reason=str(exc)))
        self.write_manifest()
        self.log(f"finish status=completed_incomparable reason={exc}")


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def run_main(args, entry, function):
    run = Run(args, entry)
    try:
        result = function(run, args)
    except Incomparable as exc:
        run.incomparable(exc)
        return None
    except Exception as exc:
        run.fail(exc)
        raise
    run.finish(getattr(run, "status", "running") if getattr(run, "status", "running") != "running" else "completed")
    return result
