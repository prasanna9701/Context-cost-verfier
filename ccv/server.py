"""Lightweight HTTP API Server for Context Cost Verifier.
Enables non-Python apps (Flutter/Dart, Next.js, Go) to calculate prompt costs over HTTP.
"""

import json
from http.server import HTTPServer, BaseHTTPRequestHandler
import sys
import argparse

from .verifier import PromptCostVerifier, PRICING_CATALOG


class CostVerifierHandler(BaseHTTPRequestHandler):
    verifier = PromptCostVerifier()

    def _send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def do_OPTIONS(self):
        self.send_response(200)
        self._send_cors_headers()
        self.end_headers()

    def do_GET(self):
        if self.path in ("/", "/health"):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(json.dumps({"status": "ok", "service": "ccv-prompt-cost-verifier"}).encode("utf-8"))
        elif self.path == "/v1/models":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self._send_cors_headers()
            self.end_headers()
            models_info = {
                k: {
                    "input_cost_per_million": v.input_cost_per_million,
                    "output_cost_per_million": v.output_cost_per_million,
                    "tokenizer": v.tokenizer_preset,
                }
                for k, v in PRICING_CATALOG.items()
            }
            self.wfile.write(json.dumps(models_info, indent=2).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path in ("/v1/verify-cost", "/v1/verify"):
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode("utf-8")
            try:
                data = json.loads(body) if body else {}
            except json.JSONDecodeError:
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self._send_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"error": "Invalid JSON body"}).encode("utf-8"))
                return

            segments = data.get("segments") or {}
            # If user provided flattened keys instead of nested `segments`
            for k in ("system", "instructions", "retrieved", "history", "examples", "tools"):
                if k in data and k not in segments:
                    segments[k] = data[k]

            query = data.get("query", "")
            model = data.get("model", "qwen2.5-7b")
            gpu = data.get("gpu")
            expected_output_tokens = int(data.get("expected_output_tokens", 150))
            monthly_requests = int(data.get("monthly_requests", 50000))

            try:
                report = self.verifier.calculate_cost(
                    segments=segments,
                    query=query,
                    model=model,
                    expected_output_tokens=expected_output_tokens,
                    monthly_requests=monthly_requests,
                    gpu=gpu,
                )
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self._send_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps(report.to_dict(), indent=2).encode("utf-8"))
            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self._send_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        # Clean logging
        sys.stderr.write(f"[ccv-api] {self.address_string()} - {format % args}\n")


def run_server(port: int = 8000, host: str = "0.0.0.0"):
    server_address = (host, port)
    httpd = HTTPServer(server_address, CostVerifierHandler)
    print(f"🚀 Context Cost Verifier API server listening at http://{host}:{port}")
    print(f"   - Health check : http://localhost:{port}/health")
    print(f"   - Model list   : http://localhost:{port}/v1/models")
    print(f"   - Verify cost  : POST http://localhost:{port}/v1/verify-cost")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...")
        httpd.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Context Cost Verifier HTTP API Server")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000)")
    parser.add_argument("--host", default="0.0.0.0", help="Host address (default: 0.0.0.0)")
    args = parser.parse_args()
    run_server(port=args.port, host=args.host)
