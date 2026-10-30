# Prompt Cost Tester (`prompt_cost_tester`)

This project demonstrates how to use **`context-cost-verifier` (`ccv`)** as an **extension / SDK / API** to calculate the cost, exact token attribution, and latency of prompts in any external application.

---

## What It Does

1. **Exact Segment Token Attribution**: Attributes every token to its specific segment:
   - `system`: System instructions & persona
   - `instructions`: Guidelines & constraints
   - `retrieved`: RAG documents, medical records, search results
   - `examples`: Few-shot demonstration pairs
   - `history`: Prior multi-turn conversation
   - `query`: The current user question
   - `template`: Chat template format tokens (`<|im_start|>`, etc.)
2. **Cost Calculation**: Computes exact per-call and monthly projected costs across models:
   - `qwen2.5-7b` & `llama3.1-8b` (Self-hosted GPU or cloud API)
   - `gpt-4o` & `gpt-4o-mini`
   - `claude-3-5-sonnet` & `claude-3-5-haiku`
   - `deepseek-chat`
3. **Context Reduction & Savings Simulation**: Tells you how much money and prefill latency you save by compressing or pruning retrieved context.
4. **Multi-Language Support**:
   - **Python**: Direct `from ccv import PromptCostVerifier, calculate_prompt_cost`
   - **Flutter / Dart / Web**: Over lightweight REST API (`POST http://localhost:8000/v1/verify-cost`)

---

## Quickstart

### 1. Run the Python Demonstration Suite
In this repository's virtual environment:
```bash
python prompt_cost_tester/main.py
```
This runs 4 automated tests:
- **Test 1**: Clinical prompt verification with token breakdown and monthly projections.
- **Test 2**: Cross-model cost comparison (self-hosted vs. frontier APIs).
- **Test 3**: Context reduction simulation (measuring dollar savings from pruning retrieved docs).
- **Test 4**: OpenAI standard messages list format.

---

### 2. Run as a Local HTTP API (For Flutter / SynCare / Web Apps)
Start the built-in HTTP server:
```bash
python -m ccv.server --port 8000
# or
ccv api --port 8000
```

Then test the API client:
```bash
python prompt_cost_tester/test_api_client.py
```

Or query via `curl`:
```bash
curl -X POST http://localhost:8000/v1/verify-cost \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-4o-mini",
    "system": "You are SynCare AI assistant.",
    "retrieved": "Patient vitals: BP 140/90 mmHg, HR 78 bpm.",
    "query": "Is BP elevated?",
    "expected_output_tokens": 100
  }'
```

---

### 3. Using in Flutter (`SynCare`)
See [syncare_integration_example.dart](syncare_integration_example.dart) for a complete Dart client that sends prompts to the verifier and parses the cost breakdown.

---

## Python SDK Code Example

```python
from ccv import calculate_prompt_cost, PromptCostVerifier

# Quick calculation
report = calculate_prompt_cost(
    segments={
        "system": "You are a medical assistant.",
        "retrieved": "Patient EHR: BP 142/92 mmHg.",
    },
    query="Does this patient have hypertension?",
    model="gpt-4o-mini",
    monthly_requests=50_000,
)

print(report.summary())
print(f"Total prompt tokens: {report.total_prompt_tokens}")
print(f"Cost per call: ${report.total_cost_per_request:.6f}")
print(f"Monthly cost (50k calls): ${report.monthly_projections['50k']:.2f}")
```
