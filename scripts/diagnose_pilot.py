"""Offline Windows mock-only diagnostic for the original M8 pilot archive.

Run with -P -B from a fresh, verified extraction in a disconnected VM/host.
It never runs pilot.main, opens a model connection or evaluates a case.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

MANIFEST_HASH = "4bca400d92028dae7b6bc12630e69ed7d685fd12a3a81cfa1fda5221f5cae657"


def verify_inputs(directory):
    manifest = (directory / "bundle.sha256").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_HASH:
        raise ValueError("Unexpected bundle.sha256. Use the original Windows pilot.")
    for line in manifest.decode().splitlines():
        digest, name = line.split("  ", 1)
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch in {name}")


def observe(event, args):
    """Log code locations only, before the original hook rejects process starts."""
    if event not in {"subprocess.Popen", "os.system"}:
        return
    frame = sys._getframe(1)
    trace = []
    while frame and len(trace) < 16:
        module = frame.f_globals.get("__name__", "?")
        trace.append([module, frame.f_code.co_name, frame.f_lineno])
        frame = frame.f_back
    print(json.dumps({"event": event, "frames": trace}), flush=True)


def main():
    if (sys.argv[1:] != ["--offline-host"] or os.environ.get("PYTHONHASHSEED") != "0"
            or sys.platform != "win32" or not sys.flags.safe_path):
        raise SystemExit("Use Windows, disconnected host, seed 0 and -P -B with --offline-host.")
    directory = Path.cwd()
    verify_inputs(directory)
    sys.path.insert(0, str(directory))
    sys.addaudithook(observe)
    import pilot

    class Mock:
        def generate(self, prompt, schema):
            return schema(verdict="full", reason=json.dumps({
                "reason": "stated", "quotes": [{"source_id": "S1", "quote": "blue"}],
            }))

    with tempfile.TemporaryDirectory() as tmp:
        pilot.enable_loopback_only(Path(tmp) / "deepeval_state")
        pilot.verify_runtime_lock()
        sources = {"S1": "blue"}
        result = pilot.dag_judge(Mock(), "union", "blue", sources)
        verdict = pilot.verify_evidence(result, "union", sources)
        if pilot.BLOCKED or verdict["label"] != "full":
            raise SystemExit("Stop. Mock diagnostic blocked or invalid.")
    print("Mock DAG passed. Live preflight still required.")


if __name__ == "__main__":
    main()
