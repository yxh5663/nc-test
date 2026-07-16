"""Small SGLang WAN-compatible fake used by lifecycle integration tests."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


HELP_OPTIONS = """
--model-path --num-gpus --sp-degree --ulysses-degree --ring-degree
--enable-cfg-parallel --use-fsdp-inference --host --port
--output-path --input-save-path --performance-mode
--dit-layerwise-offload --dit-cpu-offload --text-encoder-cpu-offload
--image-encoder-cpu-offload --vae-cpu-offload
"""


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if "--help" in arguments or "-h" in arguments:
        print(HELP_OPTIONS)
        return 0
    if arguments and arguments[0] == "serve":
        arguments = arguments[1:]

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--num-gpus", type=int, required=True)
    parser.add_argument("--sp-degree", type=int, required=True)
    parser.add_argument("--ulysses-degree", type=int, required=True)
    parser.add_argument("--ring-degree", type=int, required=True)
    parser.add_argument("--enable-cfg-parallel", nargs="?", const="true")
    parser.add_argument("--use-fsdp-inference")
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--input-save-path", required=True)
    args, _ = parser.parse_known_args(arguments)

    output_dir = Path(args.output_path).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    Path(args.input_save_path).mkdir(parents=True, exist_ok=True)
    capture_path = Path(os.environ["FAKE_WAN_CAPTURE_PATH"])
    ready_delay = float(os.environ.get("FAKE_WAN_READY_DELAY", "0"))
    missing_output = os.environ.get("FAKE_WAN_MISSING_OUTPUT", "false").lower() == "true"
    never_complete = os.environ.get("FAKE_WAN_NEVER_COMPLETE", "false").lower() == "true"
    exit_before_ready = (
        os.environ.get("FAKE_WAN_EXIT_BEFORE_READY", "false").lower() == "true"
    )
    processing_polls = int(os.environ.get("FAKE_WAN_PROCESSING_POLLS", "1"))
    fail_index = int(os.environ.get("FAKE_WAN_FAIL_INDEX", "0"))
    lock = threading.Lock()
    jobs: dict[str, dict[str, Any]] = {}
    next_id = 0

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *values: object) -> None:
            return

        def _write(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._write(200, {"status": "ok"})
                return
            if parsed.path == "/v1/model_info":
                self._write(200, {"model_path": args.model_path})
                return
            prefix = "/v1/videos/"
            if parsed.path.startswith(prefix):
                job_id = parsed.path[len(prefix) :]
                with lock:
                    job = jobs.get(job_id)
                    if job is None:
                        self._write(404, {"error": "unknown job"})
                        return
                    job["polls"] += 1
                    if job["index"] == fail_index:
                        self._write(200, {"status": "failed", "error": "fake failure"})
                        return
                    if never_complete:
                        self._write(200, {"status": "processing"})
                        return
                    if job["polls"] <= processing_polls:
                        self._write(200, {"status": "processing"})
                        return
                    output_file = output_dir / f"{job_id}.mp4"
                    if not missing_output:
                        output_file.write_bytes(b"fake-mp4")
                    self._write(
                        200,
                        {"status": "completed", "file_path": str(output_file)},
                    )
                return
            self._write(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            nonlocal next_id
            if urlparse(self.path).path != "/v1/videos":
                self._write(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._write(400, {"error": "invalid json"})
                return
            with lock:
                next_id += 1
                job_id = f"job-{next_id}"
                jobs[job_id] = {"index": next_id, "polls": 0, "payload": payload}
                _append_jsonl(capture_path, {"job_id": job_id, "payload": payload})
            self._write(200, {"id": job_id})

    if exit_before_ready:
        print("fake WAN exits before readiness", flush=True)
        return 3

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print("fake WAN HTTP service started", flush=True)
    time.sleep(ready_delay)
    print("The server is fired up and ready to roll!", flush=True)

    stopping = threading.Event()

    def stop(_signum: int, _frame: object) -> None:
        stopping.set()

    for signum in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(signum, stop)
        except (OSError, ValueError):
            pass
    try:
        while not stopping.wait(0.1):
            pass
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
