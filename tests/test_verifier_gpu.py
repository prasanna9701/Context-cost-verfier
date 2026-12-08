"""Tests for GPU compute cost modeling in ccv.verifier and prompt_cost_tester.interactive."""

from pathlib import Path
import sys

import pytest

from ccv import GPU_CATALOG, GpuProfile, PromptCostVerifier, calculate_prompt_cost


def test_gpu_cost_calculation_matches_physics_and_pricing():
    verifier = PromptCostVerifier()
    try:
        report = verifier.calculate_cost(
            segments={"system": "You are a helpful assistant.", "retrieved": "Return window is 14 days."},
            query="Can I return my laptop?",
            model="qwen2.5-7b",
            expected_output_tokens=200,
            monthly_requests=25_000,
            gpu="t4",
        )
    except OSError as e:
        pytest.skip(f"tokenizer unavailable offline: {e}")

    assert report.gpu_key == "t4"
    assert report.gpu_type == "NVIDIA T4 16GB"
    assert report.gpu_hourly_cost_usd == pytest.approx(0.35)

    # qwen2.5-7b on T4: prefill 10 ms / 1k tok, decode 20 ms / tok
    expected_prefill = (report.total_prompt_tokens / 1000.0) * 10.0
    expected_decode = 200 * 20.0
    expected_gpu_s = (expected_prefill + expected_decode) / 1000.0
    expected_gpu_cost = expected_gpu_s * (0.35 / 3600.0)

    assert report.estimated_prefill_ms == pytest.approx(expected_prefill)
    assert report.estimated_decode_ms == pytest.approx(expected_decode)
    assert report.estimated_gpu_seconds == pytest.approx(expected_gpu_s)
    assert report.gpu_cost_per_request == pytest.approx(expected_gpu_cost)
    assert report.estimated_energy_j == pytest.approx(expected_gpu_s * GPU_CATALOG["t4"].avg_power_watts)
    assert sum(report.gpu_ms_by_segment.values()) == pytest.approx(expected_prefill)
    assert sum(report.gpu_cost_by_segment.values()) == pytest.approx(report.gpu_input_cost_per_request)
    assert report.monthly_gpu_cost_projections["custom"] == pytest.approx(expected_gpu_cost * 25_000)

    as_dict = report.to_dict()
    assert as_dict["gpu_key"] == "t4"
    assert as_dict["estimated_gpu_seconds"] == round(expected_gpu_s, 4)
    assert as_dict["gpu_cost_per_request_usd"] == round(expected_gpu_cost, 6)
    assert len(as_dict["gpu_cost_comparison"]) == len(GPU_CATALOG)


def test_compare_gpus_scales_latency_and_cost():
    verifier = PromptCostVerifier()
    try:
        reports = verifier.compare_gpus(
            segments={"system": "Assistant"},
            query="Hello",
            model="qwen2.5-7b",
            gpus=["t4", "a100", "h100"],
            expected_output_tokens=100,
            monthly_requests=10_000,
        )
    except OSError as e:
        pytest.skip(f"tokenizer unavailable offline: {e}")

    by_gpu = {r.gpu_key: r for r in reports}
    assert by_gpu["a100"].estimated_gpu_seconds == pytest.approx(by_gpu["t4"].estimated_gpu_seconds * 0.25)
    assert by_gpu["h100"].estimated_gpu_seconds == pytest.approx(by_gpu["t4"].estimated_gpu_seconds * 0.15)


def test_custom_gpu_profile():
    custom = GpuProfile("custom-l40s", "NVIDIA L40S 48GB", hourly_cost_usd=1.80, avg_power_watts=200.0, speed_multiplier=0.30)
    verifier = PromptCostVerifier()
    try:
        report = verifier.calculate_cost(
            segments={"system": "Test"},
            query="Check GPU",
            model="qwen2.5-7b",
            expected_output_tokens=50,
            custom_gpu=custom,
        )
    except OSError as e:
        pytest.skip(f"tokenizer unavailable offline: {e}")

    assert report.gpu_key == "custom-l40s"
    assert report.gpu_hourly_cost_usd == pytest.approx(1.80)
    assert report.estimated_decode_ms == pytest.approx(50 * 20.0 * 0.30)


def test_interactive_reports_and_pdf_include_gpu_cost(tmp_path):
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from prompt_cost_tester import interactive

    eg = interactive.PRELOADED_EXAMPLES["1"]
    query = "can i return the product."
    verifier = PromptCostVerifier()
    assessment = interactive.assess_query_completeness(query, eg["expected_output_tokens"], history=eg["history"])
    scoped_retrieved, is_scoped = interactive.select_retrieved_kb(assessment["matched_products"], eg["retrieved"])
    segments = {
        "system": eg["system"],
        "instructions": eg["instructions"],
        "examples": eg["examples"],
        "retrieved": scoped_retrieved,
        "history": eg["history"],
    }
    try:
        report = verifier.calculate_cost(
            segments=segments,
            query=query,
            model=eg["model"],
            expected_output_tokens=assessment["adjusted_output_tokens"],
            monthly_requests=eg["monthly_requests"],
        )
    except OSError as e:
        pytest.skip(f"tokenizer unavailable offline: {e}")

    guidance = interactive.build_reframed_guidance(
        verifier=verifier,
        model_input=eg["model"],
        segments=segments,
        full_kb=eg["retrieved"],
        is_scoped=is_scoped,
        query=query,
        base_output_tokens=eg["expected_output_tokens"],
        volume=eg["monthly_requests"],
        current_report=report,
        assessment=assessment,
    )

    text_report = interactive.format_full_report(1, query, report, assessment, guidance, eg["monthly_requests"], "2026-12-08 22:30:00")
    md_report = interactive.format_markdown_report(1, query, report, assessment, guidance, eg["monthly_requests"], "2026-12-08 22:30:00")
    pdf_path = interactive.generate_pdf_report(
        tmp_path / "test_gpu_report.pdf",
        1,
        query,
        report,
        assessment,
        guidance,
        eg["monthly_requests"],
        "2026-12-08 22:30:00",
    )

    assert "GPU Cost / Single Call" in text_report
    assert "7. GPU HARDWARE COST & LATENCY COMPARISON" in text_report
    assert "## 7. GPU Hardware Cost & Latency Comparison" in md_report
    assert pdf_path.exists() and pdf_path.stat().st_size > 10_000

    api_gpu_pdf, seg_pdf = interactive.generate_dual_pdf_reports(
        tmp_path / "dual_report.pdf",
        1,
        query,
        report,
        assessment,
        guidance,
        eg["monthly_requests"],
        "2026-12-08 22:30:00",
    )
    assert api_gpu_pdf.exists() and api_gpu_pdf.stat().st_size > 10_000
    assert seg_pdf.exists() and seg_pdf.stat().st_size > 10_000
    assert seg_pdf.name == "dual_report_segment_breakdown.pdf"


def test_live_endpoint_measurement_and_interactive_cli(tmp_path):
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from ccv import probe_live_endpoint
    from ccv.attribution import Prompter
    from prompt_cost_tester import interactive

    try:
        prompter = Prompter.for_model("qwen2.5-0.5b")
    except OSError as e:
        pytest.skip(f"tokenizer unavailable offline: {e}")

    class FakeLiveVLLM(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _json(self, obj):
            data = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/v1/models":
                self._json({"data": [{"id": "qwen2.5-7b"}]})
            else:
                self._json({"version": "vllm-test-0.29"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = prompter.render(body["messages"], body.get("tools"))
            n_in = prompter.count(prompt)
            reply = "Please specify the product name, purchase date, and condition."
            words = reply.split(" ")
            n_out = len(words)

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for i, w in enumerate(words):
                chunk = {"choices": [{"index": 0, "delta": {"content": w if i == 0 else " " + w}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(f"data: {json.dumps({'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\n".encode())
            self.wfile.write(
                f"data: {json.dumps({'choices': [], 'usage': {'prompt_tokens': n_in, 'completion_tokens': n_out}, 'metrics': {'time_to_first_token_ms': 12.5, 'generation_time_ms': 245.0, 'queue_time_ms': 0.2}})}\n\n".encode()
            )
            self.wfile.write(b"data: [DONE]\n\n")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeLiveVLLM)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    endpoint = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        probe = probe_live_endpoint(endpoint)
        assert probe["ok"], probe
        assert probe["models"] == ["qwen2.5-7b"]
        assert probe["version"] == "vllm-test-0.29"

        verifier = PromptCostVerifier()
        report = verifier.calculate_live_cost(
            segments={"system": "You are a support assistant."},
            query="can i return the product.",
            endpoint=endpoint,
            model="qwen2.5-0.5b",
            served_model="qwen2.5-7b",
            gpu="t4",
            gpu_index=-1,
            monthly_requests=25_000,
        )
        assert report.measurement_mode == "live"
        assert report.expected_output_tokens == 9
        assert report.estimated_prefill_ms == pytest.approx(12.5)
        assert report.estimated_decode_ms == pytest.approx(245.0)
        assert report.estimated_gpu_seconds == pytest.approx((12.5 + 245.0) / 1000.0)
        assert report.live_metrics["server_metrics"] is True
        assert report.live_metrics["served_model"] == "qwen2.5-7b"

        out_pdf = tmp_path / "live_cli_report.pdf"
        interactive.main([
            "--endpoint", endpoint,
            "--served-model", "qwen2.5-7b",
            "--gpu-index", "-1",
            "--example", "1",
            "--query", "can i return the product.",
            "--export-pdf", str(out_pdf),
        ])
        assert out_pdf.exists() and out_pdf.stat().st_size > 10_000
        seg_out = out_pdf.with_name("live_cli_report_segment_breakdown.pdf")
        assert seg_out.exists() and seg_out.stat().st_size > 10_000
    finally:
        srv.shutdown()
