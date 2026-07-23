#!/usr/bin/env python3
"""Small OpenAI-compatible server and benchmark used by integration tests."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence


def server_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fake_sglang serve")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--served-model-name", default="fake-model")
    parser.add_argument("--tp", type=int, required=True)
    parser.add_argument("--pp-size", type=int, default=1)
    parser.add_argument("--dp-size", type=int, default=1)
    parser.add_argument("--ep-size", type=int, default=1)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--mem-fraction-static", type=float, required=True)
    parser.add_argument("--context-length", type=int)
    parser.add_argument("--reasoning-parser")
    parser.add_argument("--tool-call-parser")
    parser.add_argument("--enable-symm-mem", action="store_true")
    parser.add_argument("--disable-radix-cache", action="store_true")
    parser.add_argument("--cuda-graph-max-bs", type=int)
    parser.add_argument("--dtype")
    parser.add_argument("--quantization")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--chat-template")
    return parser


class Handler(BaseHTTPRequestHandler):
    model_name = "fake-model"

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stdout.write((fmt % args) + "\n")
        sys.stdout.flush()

    def _send(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - stdlib callback name
        if self.path in {"/health", "/health_generate"}:
            self._send(200, {"status": "ok"})
        elif self.path == "/v1/models":
            self._send(200, {"object": "list", "data": [{"id": self.model_name}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802 - stdlib callback name
        length = int(self.headers.get("Content-Length", "0"))
        if length:
            self.rfile.read(length)
        if self.path == "/v1/chat/completions":
            self._send(
                200,
                {
                    "id": "fake-chat",
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "OK"}}
                    ],
                },
            )
        elif self.path == "/v1/completions":
            self._send(200, {"id": "fake-completion", "choices": [{"text": "OK"}]})
        else:
            self._send(404, {"error": "not found"})


def serve(argv: Sequence[str]) -> int:
    args = server_parser().parse_args(argv)
    Handler.model_name = args.served_model_name
    server = ThreadingHTTPServer((args.host, args.port), Handler)

    def stop(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    print(f"fake server ready on {args.host}:{args.port}", flush=True)
    try:
        server.serve_forever(poll_interval=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def vllm_server_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fake_vllm serve")
    parser.add_argument("model")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--served-model-name", required=True)
    parser.add_argument("--tensor-parallel-size", type=int, required=True)
    parser.add_argument("--pipeline-parallel-size", type=int, default=1)
    parser.add_argument("--data-parallel-size", type=int, default=1)
    parser.add_argument("--enable-expert-parallel", action="store_true")
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, required=True)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--reasoning-parser")
    parser.add_argument("--enable-auto-tool-choice", action="store_true")
    parser.add_argument("--tool-call-parser")
    parser.add_argument("--dtype")
    parser.add_argument("--quantization")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--chat-template")
    return parser


def serve_vllm(argv: Sequence[str]) -> int:
    args = vllm_server_parser().parse_args(argv)
    Handler.model_name = args.served_model_name
    server = ThreadingHTTPServer((args.host, args.port), Handler)

    def stop(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    print(f"fake vLLM server ready on {args.host}:{args.port}", flush=True)
    try:
        server.serve_forever(poll_interval=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def benchmark_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fake_sglang bench")
    parser.add_argument("--backend", required=True)
    parser.add_argument("--endpoint")
    parser.add_argument("--model", required=True)
    parser.add_argument("--served-model-name")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--random-range-ratio", type=float, required=True)
    parser.add_argument("--random-input-len", type=int, required=True)
    parser.add_argument("--random-output-len", type=int, required=True)
    parser.add_argument("--num-prompts", type=int, required=True)
    parser.add_argument("--max-concurrency", type=int, required=True)
    parser.add_argument("--request-rate", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--disable-ignore-eos", action="store_true")
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--percentile-metrics")
    parser.add_argument("--metric-percentiles")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--save-result", action="store_true")
    parser.add_argument("--result-dir")
    parser.add_argument("--result-filename")
    return parser


def benchmark(argv: Sequence[str], *, vllm_schema: bool = False) -> int:
    args = benchmark_parser().parse_args(argv)

    def env_metric(name: str, default: float) -> float:
        value = os.environ.get(name, "").strip()
        return float(value) if value else default

    metrics = {
        "peak_concurrent_requests": float(args.max_concurrency),
        "benchmark_duration": 1.25,
        "request_throughput": 1.6,
        "total_input_tokens": 160,
        "total_output_tokens": 50,
        "input_token_throughput": 128.0,
        "output_token_throughput": 40.0,
        "total_token_throughput": 168.0,
        "peak_output_token_throughput": 44.0,
        "mean_ttft_ms": env_metric("NC_FAKE_MEAN_TTFT_MS", 12.5),
        "p95_ttft_ms": 15.0,
        "p99_ttft_ms": 17.0,
        "mean_tpot_ms": env_metric("NC_FAKE_MEAN_TPOT_MS", 4.0),
        "p95_tpot_ms": 5.0,
        "p99_tpot_ms": 6.0,
        "mean_itl_ms": env_metric("NC_FAKE_MEAN_ITL_MS", 3.5),
        "p95_itl_ms": 4.5,
        "p99_itl_ms": 5.5,
    }
    if args.save_result and args.result_filename:
        output = Path(args.result_filename)
        if args.result_dir:
            output = Path(args.result_dir) / output
        output.parent.mkdir(parents=True, exist_ok=True)
        structured_metrics = dict(metrics)
        if vllm_schema:
            # vLLM persists both token totals but currently derives/prints no
            # standalone input-throughput field.  Exercise the parser fallback.
            structured_metrics.pop("input_token_throughput")
            structured_metrics["duration"] = structured_metrics.pop(
                "benchmark_duration"
            )
            structured_metrics["max_concurrent_requests"] = (
                structured_metrics.pop("peak_concurrent_requests")
            )
            structured_metrics["max_output_tokens_per_s"] = (
                structured_metrics.pop("peak_output_token_throughput")
            )
            structured_metrics["output_throughput"] = structured_metrics.pop(
                "output_token_throughput"
            )
        output.write_text(json.dumps(structured_metrics), encoding="utf-8")
    labels = (
        ("Peak concurrent requests", metrics["peak_concurrent_requests"]),
        ("Benchmark duration (s)", metrics["benchmark_duration"]),
        ("Total input tokens", metrics["total_input_tokens"]),
        ("Total generated tokens", metrics["total_output_tokens"]),
        ("Request throughput (req/s)", metrics["request_throughput"]),
        ("Input token throughput (tok/s)", metrics["input_token_throughput"]),
        ("Output token throughput (tok/s)", metrics["output_token_throughput"]),
        ("Total token throughput (tok/s)", metrics["total_token_throughput"]),
        ("Peak output token throughput", metrics["peak_output_token_throughput"]),
        ("Mean TTFT (ms)", metrics["mean_ttft_ms"]),
        ("P95 TTFT (ms)", metrics["p95_ttft_ms"]),
        ("P99 TTFT (ms)", metrics["p99_ttft_ms"]),
        ("Mean TPOT (ms)", metrics["mean_tpot_ms"]),
        ("P95 TPOT (ms)", metrics["p95_tpot_ms"]),
        ("P99 TPOT (ms)", metrics["p99_tpot_ms"]),
        ("Mean ITL (ms)", metrics["mean_itl_ms"]),
        ("P95 ITL (ms)", metrics["p95_itl_ms"]),
        ("P99 ITL (ms)", metrics["p99_itl_ms"]),
    )
    for label, value in labels:
        print(f"{label}: {value}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(argv if argv is not None else sys.argv[1:])
    if not arguments:
        print("expected serve or bench", file=sys.stderr)
        return 2
    mode, rest = arguments[0], arguments[1:]
    if mode == "serve":
        return serve(rest)
    if mode == "vllm-serve":
        return serve_vllm(rest)
    if mode == "bench":
        return benchmark(rest)
    if mode == "vllm-bench":
        return benchmark(rest, vllm_schema=True)
    print(f"unknown mode: {mode}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
