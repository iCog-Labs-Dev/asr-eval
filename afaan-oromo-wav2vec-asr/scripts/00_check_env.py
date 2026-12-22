#!/usr/bin/env python3
"""Environment sanity check for the Afaan Oromo wav2vec ASR project."""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def section(title: str) -> None:
    print(f"\n==================== {title} ====================")


def run(cmd: list[str], *, limit_lines: int | None = None) -> None:
    try:
        result = subprocess.run(
            cmd,
            check=False,
            text=True,
            capture_output=True,
        )
        output = result.stdout or result.stderr
        if limit_lines is not None:
            output = "\n".join(output.splitlines()[:limit_lines])
        print(output.rstrip())
    except FileNotFoundError:
        print(f"ERROR: {cmd[0]} not found")


def check_writable(var_name: str, path_str: str) -> bool:
    if not path_str:
        print(f"WARN: {var_name} is not set")
        return False

    path = Path(path_str).expanduser()
    try:
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)
            print(f"OK: {var_name}={path} (created)")
        probe = path / f".write_test_{os.getpid()}"
        probe.touch()
        probe.unlink()
        print(f"OK: {var_name}={path} is writable")
        return True
    except OSError as exc:
        print(f"ERROR: {var_name}={path} is NOT writable: {exc}")
        return False


def main() -> int:
    section("nvidia-smi")
    run(["nvidia-smi"])

    section("df -h")
    usage = shutil.disk_usage("/")
    gib = 1024**3
    total = usage.total / gib
    used = usage.used / gib
    avail = usage.free / gib
    pct = (usage.used / usage.total * 100) if usage.total else 0.0
    print(
        f"Filesystem      Size  Used Avail Use% Mounted on\n"
        f"/              {total:5.1f}G {used:5.1f}G {avail:5.1f}G {pct:3.0f}% /"
    )

    section("CPU info")
    run(["lscpu"], limit_lines=20)

    section("Python / PyTorch / CUDA")
    print("Python version:", platform.python_version())
    print("Platform:", platform.platform())
    try:
        import torch

        print("PyTorch version:", torch.__version__)
        print("CUDA version (torch.version.cuda):", torch.version.cuda)
        print("CUDA available:", torch.cuda.is_available())
        print("torch.cuda.device_count():", torch.cuda.device_count())
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    except ImportError:
        print("ERROR: PyTorch is not installed in this Python environment")
        print("torch.cuda.device_count(): unavailable")

    section("Workspace / HF_HOME checks")
    # OROMO_WORKSPACE defaults to ./workspace per configs/data_harmonize.yaml
    oromo_workspace = os.environ.get("OROMO_WORKSPACE", "./workspace")
    hf_home = os.environ.get(
        "HF_HOME", str(Path.home() / ".cache" / "huggingface")
    )

    status = 0
    if not check_writable("OROMO_WORKSPACE", oromo_workspace):
        status = 1
    if not check_writable("HF_HOME", hf_home):
        status = 1

    print("\nEnvironment check PASSED." if status == 0 else "\nEnvironment check FAILED.")
    return status


if __name__ == "__main__":
    sys.exit(main())
