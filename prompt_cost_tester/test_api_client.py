"""
HTTP Client Test:
Demonstrates how any external service (or web app) can call the Context Cost Verifier
HTTP API over REST to verify prompt costs dynamically.
"""

import httpx
import json


def test_http_api(base_url="http://localhost:8000"):
    print(f"Connecting to Context Cost Verifier API at {base_url}...")
    
    # 1. Health check
    try:
        r = httpx.get(f"{base_url}/health")
        print(f"✓ Health check: {r.json()}")
    except Exception as e:
        print(f"❌ Server not running at {base_url}. Start it with: python -m ccv.server --port 8000")
        return

    # 2. Get supported models
    r = httpx.get(f"{base_url}/v1/models")
    print(f"✓ Available models: {list(r.json().keys())}")

    # 3. Post a prompt cost verification request
    payload = {
        "model": "gpt-4o",
        "system": "You are a clinical decision support assistant.",
        "instructions": "Be concise. Use structured JSON.",
        "retrieved": [
            {"title": "PatientRecord", "text": "Blood pressure 145/95 mmHg, fasting glucose 126 mg/dL."}
        ],
        "query": "Is medication titration indicated?",
        "expected_output_tokens": 150,
        "monthly_requests": 50000
    }

    print("\nSending verification request...")
    res = httpx.post(f"{base_url}/v1/verify-cost", json=payload)
    data = res.json()

    print("\nAPI Response:")
    print(f"  Model                   : {data['model']}")
    print(f"  Total Prompt Tokens     : {data['total_prompt_tokens']}")
    print(f"  Cost / Single Request   : ${data['total_cost_per_request_usd']}")
    print(f"  Monthly Cost (50k calls): ${data['monthly_projections_usd']['50k']}")
    print(f"  Estimated Prefill       : {data['estimated_prefill_ms']} ms")
    print("  Segment Tokens          :", json.dumps(data['tokens_by_segment'], indent=4))
    print("  Savings Insights        :", data['savings_insights'])


if __name__ == "__main__":
    test_http_api()
