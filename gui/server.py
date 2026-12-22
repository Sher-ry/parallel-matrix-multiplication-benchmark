#!/usr/bin/env python3
"""
Lightweight local web dashboard server for Parallel Matrix Multiplication Benchmark.
Runs the pure C++ CLI binary as an isolated subprocess so GUI rendering never
contaminates benchmark timing or OS scheduling metrics.
"""

import argparse
import csv
import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BIN_PATH = ROOT_DIR / "build" / "matmul_bench"
HTML_PATH = Path(__file__).resolve().parent / "index.html"
CSV_PATH = ROOT_DIR / "results" / "benchmark.csv"

VALID_ALGOS = {
    "seq_naive",
    "seq_ikj",
    "seq_tiled",
    "pthread_naive",
    "pthread_ikj",
    "pthread_tiled",
    "pthread_pool",
    "pthread_false_sharing",
}
VALID_AFFINITIES = {"none", "physical", "packed"}

BENCH_LOCK = threading.Lock()


def run_cli(args: list, timeout: int = 180) -> dict:
    if not BIN_PATH.exists():
        raise FileNotFoundError(
            f"Benchmark binary not found at {BIN_PATH}. Run 'make build' first."
        )
    proc = subprocess.run(
        [str(BIN_PATH), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(err)
    return json.loads(proc.stdout)


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        # Keep terminal output concise
        pass

    def _send_json(self, status: int, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, path: Path):
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send_html(HTML_PATH)
            return

        if self.path == "/api/sysinfo":
            try:
                data = run_cli(["--sysinfo", "--json"], timeout=10)
                self._send_json(200, data)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        if self.path == "/api/algos":
            try:
                data = run_cli(["--list-algos", "--json"], timeout=10)
                self._send_json(200, data)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        if self.path == "/api/saved-csv":
            if not CSV_PATH.exists():
                self._send_json(200, {"rows": []})
                return
            try:
                rows = []
                with CSV_PATH.open("r", newline="") as f:
                    for r in csv.DictReader(f):
                        rows.append({
                            "experiment": r.get("experiment", "saved"),
                            "algorithm": r["algorithm"],
                            "matrix_size": int(r["matrix_size"]),
                            "threads": int(r["threads"]),
                            "block_size": int(r["block_size"]),
                            "affinity": r["affinity"],
                            "trials": int(r["trials"]),
                            "median_ms": float(r["median_ms"]),
                            "mean_ms": float(r["mean_ms"]),
                            "min_ms": float(r["min_ms"]),
                            "max_ms": float(r["max_ms"]),
                            "stddev_ms": float(r["stddev_ms"]),
                            "gflops": float(r["gflops"]),
                            "user_ms": float(r["user_ms"]),
                            "sys_ms": float(r["sys_ms"]),
                            "vol_ctx_switches": float(r["vol_ctx_switches"]),
                            "invol_ctx_switches": float(r["invol_ctx_switches"]),
                            "minor_faults": float(r["minor_faults"]),
                            "verified": r["verified"] in ("1", "true", "True"),
                            "verify_passed": r["verify_passed"] in ("1", "true", "True"),
                            "max_abs_error": float(r["max_abs_error"]),
                        })
                self._send_json(200, {"rows": rows})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        if self.path != "/api/run":
            self._send_json(404, {"error": "Not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            req = json.loads(raw)

            algo = str(req.get("algo", "pthread_tiled"))
            size = int(req.get("size", 512))
            threads = int(req.get("threads", 4))
            block = int(req.get("block", 32))
            affinity = str(req.get("affinity", "physical"))
            warmup = int(req.get("warmup", 1))
            trials = int(req.get("trials", 3))
            verify = bool(req.get("verify", False))

            if algo not in VALID_ALGOS:
                self._send_json(400, {"error": f"Invalid algorithm: {algo}"})
                return
            if affinity not in VALID_AFFINITIES:
                self._send_json(400, {"error": f"Invalid affinity: {affinity}"})
                return
            if not (16 <= size <= 4096):
                self._send_json(400, {"error": "Matrix size must be between 16 and 4096"})
                return
            if not (1 <= threads <= 64):
                self._send_json(400, {"error": "Threads must be between 1 and 64"})
                return
            if not (4 <= block <= 512):
                self._send_json(400, {"error": "Block size must be between 4 and 512"})
                return
            if not (0 <= warmup <= 10) or not (1 <= trials <= 30):
                self._send_json(400, {"error": "Invalid warmup/trials count"})
                return

            cli_args = [
                "--algo", algo,
                "--size", str(size),
                "--threads", str(threads),
                "--block", str(block),
                "--affinity", affinity,
                "--warmup", str(warmup),
                "--trials", str(trials),
                "--json",
            ]
            if verify:
                cli_args.append("--verify")

            # Serialize benchmark subprocesses so runs never contend for CPU cores
            with BENCH_LOCK:
                result = run_cli(cli_args, timeout=180)
            self._send_json(200, result)
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})


def main():
    parser = argparse.ArgumentParser(description="Start the local benchmark web dashboard.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    args = parser.parse_args()

    if not BIN_PATH.exists():
        print(f"Warning: {BIN_PATH} not found. Run 'make build' before executing benchmarks.")

    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"Parallel Matrix Multiplication Benchmark GUI running at http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
