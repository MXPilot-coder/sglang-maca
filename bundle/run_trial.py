"""Start SGLang-MetaX on one C500 and independently verify the service."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from evaluate import evaluate, request, require


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "model-manifest.json"
VERSIONS = {
    "sglang": "0.5.7+maca3.3.0.15",
    "sgl-kernel": "0.3.20+maca3.3.0.15.torch2.8.0",
    "mcoplib": "0.3.0+maca3.3.0.15.torch2.8",
    "torch": "2.8.0+metax3.3.0.2",
}


def digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model(directory, manifest):
    for item in manifest["files"]:
        path = directory / item["path"]
        require(path.stat().st_size == item["bytes"] and digest(path) == item["sha256"],
                f"Model digest differs for {item['path']}")
    return {"passed": True, "files_verified": len(manifest["files"])}


def hardware():
    import torch

    packages = {package: version(package) for package in VERSIONS}
    require(packages == VERSIONS, f"Unexpected installed versions: {packages}")
    sdk = Path("/opt/maca/Version.txt").read_text().strip().removeprefix("Version:").strip()
    require(sdk == "3.3.0.15" and torch.cuda.device_count() == 1, "Expected MACA 3.3.0.15 and exactly one GPU")
    gpu = torch.cuda.get_device_properties(0)
    require("MetaX C500" in gpu.name, f"Unexpected GPU: {gpu.name}")
    return {"device": gpu.name, "maca_version": sdk, "visible_vram_bytes": gpu.total_memory,
            "framework": packages["torch"], "packages": packages}


def gpu_workers(server):
    mapping = [tuple(map(int, row.split())) for row in subprocess.check_output(["ps", "-eo", "pid=,ppid="],
                                                                                text=True, timeout=10).splitlines()]
    descendants = {server.pid}
    while True:
        additions = {pid for pid, parent in mapping if parent in descendants} - descendants
        if not additions:
            break
        descendants.update(additions)
    smi = subprocess.check_output(["mx-smi", "--show-process"], text=True, timeout=10)
    groups = re.findall(r"^\|\s*(\d+)\s+(\d+)\s+(.+?)\s+(\d+)\s*\|", smi, flags=re.MULTILINE)
    return [{"gpu_index": int(gpu), "process": process, "allocated_mib": int(memory)}
            for gpu, pid, process, memory in groups if int(pid) in descendants and int(memory) > 0]


def wait_ready(server, origin):
    deadline = time.monotonic() + 210
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"SGLang exited during startup with code {server.returncode}")
        try:
            with request(origin, "/health") as reply:
                if reply.status == 200:
                    return
        except OSError:
            time.sleep(1)
    raise TimeoutError("SGLang did not become ready")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18087)
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    model = manifest["model"]
    report = {"passed": False, "execution": "single_node", "checks": {}, "model": model,
              "model_revision": manifest["revision"], "recorded_at": datetime.now(timezone.utc).isoformat(),
              "sources": {name: digest(ROOT / name) for name in ("run_trial.py", "evaluate.py", "model-manifest.json", "migration.patch")}}
    process = None
    phase = "preflight"
    try:
        report.update(hardware())
        phase = "model_snapshot"
        report["checks"][phase] = verify_model(args.model_dir, manifest)
        phase = "service_start"
        command = [sys.executable, "-m", "sglang.launch_server", "--model-path", str(args.model_dir.resolve()),
                   "--served-model-name", model, "--host", "127.0.0.1", "--port", str(args.port), "--tp-size", "1",
                   "--dtype", "bfloat16", "--context-length", "2048", "--mem-fraction-static", "0.20",
                   "--max-running-requests", "4", "--attention-backend", "triton", "--sampling-backend", "pytorch",
                   "--disable-cuda-graph", "--disable-custom-all-reduce", "--enable-metrics"]
        if args.deterministic:
            command.append("--enable-deterministic-inference")
        report["deterministic_inference"] = args.deterministic
        env = {**os.environ, "MACA_HOME": "/opt/maca", "MACA_PATH": "/opt/maca", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        origin = f"http://127.0.0.1:{args.port}"
        with (args.out / "service.log").open("wb") as log:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        wait_ready(process, origin)
        phase = "http_evaluation"
        report["checks"].update(evaluate(origin, model))
        phase = "gpu_evidence"
        workers = gpu_workers(process)
        report["checks"]["gpu_execution"] = {"passed": bool(workers), "workers": workers,
                                              "attention_backend": "triton", "dtype": "bfloat16"}
        report["passed"] = len(report["checks"]) == 9 and all(check["passed"] for check in report["checks"].values())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        report["error"] = {"stage": phase, "type": type(error).__name__, "message": str(error)}
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        (args.out / "evaluation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
