import json
from pathlib import Path
from ccv import PromptCostVerifier, calculate_prompt_cost, ModelPricing


def test_basic_prompt_cost():
    print("=" * 70)
    print("TEST 1: Basic Clinical / Health Assistant Prompt Cost")
    print("=" * 70)

    # Define prompt segments like an AI application would construct
    segments = {
        "system": "You are SynCare AI, a clinical decision support assistant.",
        "instructions": (
            "Review the patient EHR documents below. "
            "Highlight any abnormal vitals or drug interactions. "
            "Respond in structured JSON format with 'findings' and 'recommendations'."
        ),
        "examples": "User: Check vitals.\nAI: {\"findings\": \"Normal\", \"recommendations\": \"None\"}",
        "retrieved": [
            {
                "title": "EHR-2026-LabReport",
                "text": (
                    "Patient: 54yo male. BP: 142/92 mmHg. Fasting glucose: 118 mg/dL. "
                    "Total cholesterol: 215 mg/dL, HDL: 42 mg/dL, LDL: 140 mg/dL. "
                    "Current medication: Lisinopril 10mg daily, Metformin 500mg BID."
                )
            },
            {
                "title": "Clinical-Guideline-HTN",
                "text": (
                    "ACC/AHA Guidelines for Stage 2 Hypertension (BP >= 140/90 mmHg): "
                    "Initiate dual antihypertensive therapy if goal is not achieved within 4 weeks. "
                    "Consider adding Amlodipine 5mg or Hydrochlorothiazide 12.5mg."
                )
            }
        ],
        "history": [
            {"role": "user", "content": "Hello doctor, can you review today's patient vitals?"},
            {"role": "assistant", "content": "I am reviewing the lab results now. What specific query do you have?"}
        ]
    }

    query = "Does this patient require a medication adjustment for blood pressure?"

    # Calculate cost using Qwen 2.5 7B
    report = calculate_prompt_cost(
        segments=segments,
        query=query,
        model="qwen2.5-7b",
        expected_output_tokens=200,
        monthly_requests=50_000,
    )

    print(report.summary())
    return report


def test_model_cost_comparison():
    print("\n" + "=" * 70)
    print("TEST 2: Cross-Model Cost Comparison (Self-Hosted vs Frontier APIs)")
    print("=" * 70)

    verifier = PromptCostVerifier()

    sample_segments = {
        "system": "You are an intelligent clinical diagnostic assistant.",
        "retrieved": "Detailed electronic health record: Patient reports persistent cough for 3 weeks...",
        "history": [],
    }
    query = "List the top 3 differential diagnoses."

    models_to_test = ["qwen2.5-7b", "gpt-4o-mini", "gpt-4o", "claude-3-5-sonnet", "deepseek-chat"]
    reports = verifier.compare_models(
        segments=sample_segments,
        query=query,
        models=models_to_test,
        expected_output_tokens=250,
        monthly_requests=100_000,
    )

    print(f"{'Model':<20} {'Prompt Tokens':>14} {'Cost / Call':>14} {'100k Calls / Mo':>18}")
    print("-" * 70)
    for r in reports:
        print(f"{r.model:<20} {r.total_prompt_tokens:>14} ${r.total_cost_per_request:>13.6f} ${r.monthly_projections['100k']:>16.2f}")


def test_context_savings_simulation():
    print("\n" + "=" * 70)
    print("TEST 3: Context Reduction / Truncation Savings Simulation")
    print("=" * 70)

    verifier = PromptCostVerifier()

    # Large retrieved context simulation (e.g. 5 large documents)
    large_docs = [
        f"Medical Record #{i}: Extensive clinical notes, nurse observation logs, detailed lab history over past 6 months..." * 10
        for i in range(1, 6)
    ]

    base_segments = {
        "system": "You are a clinical summarizer.",
        "retrieved": large_docs,
    }
    query = "Summarize the primary diagnosis."

    print("Analyzing baseline vs compressed context on GPT-4o:")
    print("-" * 70)

    # Full context
    base_report = verifier.calculate_cost(segments=base_segments, query=query, model="gpt-4o", monthly_requests=50_000)
    print(f"1. Full Context (5 docs)    : {base_report.total_prompt_tokens:>5} tokens | ${base_report.total_cost_per_request:.5f}/call | ${base_report.monthly_projections['custom']:.2f}/mo")

    # 50% Context (e.g. keeping top 2-3 most relevant docs)
    half_docs = large_docs[:2]
    half_report = verifier.calculate_cost(segments={"system": base_segments["system"], "retrieved": half_docs}, query=query, model="gpt-4o", monthly_requests=50_000)
    savings_monthly = base_report.monthly_projections['custom'] - half_report.monthly_projections['custom']
    savings_pct = (savings_monthly / base_report.monthly_projections['custom']) * 100

    print(f"2. Pruned Context (2 docs)  : {half_report.total_prompt_tokens:>5} tokens | ${half_report.total_cost_per_request:.5f}/call | ${half_report.monthly_projections['custom']:.2f}/mo")
    print(f"\n💡 Pruning 60% of context saves ${savings_monthly:,.2f}/month (-{savings_pct:.1f}%) with ~{base_report.estimated_prefill_ms - half_report.estimated_prefill_ms:.1f}ms lower latency!")


def test_standard_messages_list():
    print("\n" + "=" * 70)
    print("TEST 4: Calculate Cost from Standard OpenAI Messages List")
    print("=" * 70)

    verifier = PromptCostVerifier()

    # If the app simply has an OpenAI-style messages array:
    messages = [
        {"role": "system", "content": "You are a customer support agent for healthcare appointments."},
        {"role": "user", "content": "I would like to reschedule my cardiology consultation."},
        {"role": "assistant", "content": "Certainly. Please provide your patient ID and preferred date."},
        {"role": "user", "content": "Patient ID is P-9821, prefer next Tuesday afternoon."},
    ]

    report = verifier.calculate_cost_from_messages(
        messages=messages,
        model="gpt-4o-mini",
        expected_output_tokens=100,
        monthly_requests=25_000,
    )
    print(report.summary())


def test_syncare_developer_prompt_cost():
    """Calculates context cost when a developer prompts an AI to modify the SynCare project."""
    print("\n" + "=" * 70)
    print("TEST 5: SynCare Developer Project-Change Prompt Cost")
    print("=" * 70)

    tester_dir = Path(__file__).resolve().parent
    repo_root = tester_dir.parent
    dart_file = tester_dir / "syncare_integration_example.dart"
    server_file = repo_root / "ccv" / "server.py"

    retrieved_docs = []
    if dart_file.exists():
        retrieved_docs.append({
            "title": "prompt_cost_tester/syncare_integration_example.dart",
            "text": dart_file.read_text(encoding="utf-8"),
        })
    if server_file.exists():
        retrieved_docs.append({
            "title": "ccv/server.py",
            "text": server_file.read_text(encoding="utf-8"),
        })

    segments = {
        "system": "You are an expert Flutter and Python developer assistant working on the SynCare (ccv-syncare) repository.",
        "instructions": (
            "Review the SynCare Flutter client and CCV HTTP API server files below. "
            "Propose exact, backward-compatible code edits with minimal diff."
        ),
        "examples": (
            "Developer: Add a timeout of 5 seconds to ContextCostClient.verifyPromptCost.\n"
            "AI: Chain `.timeout(const Duration(seconds: 5))` onto `http.post(...)` and handle TimeoutException."
        ),
        "retrieved": retrieved_docs,
        "history": [
            {"role": "user", "content": "We added syncare_integration_example.dart to connect our Flutter app to /v1/verify-cost."},
            {"role": "assistant", "content": "Got it. ContextCostClient currently sends system, retrieved, and query to /v1/verify-cost and parses tokens_by_segment and savings_insights."}
        ],
    }
    query = (
        "Update ContextCostClient in syncare_integration_example.dart so verifyPromptCost also accepts optional "
        "instructions and history segments, sends them to /v1/verify-cost, and parses reduction_simulations into PromptCostReport."
    )

    verifier = PromptCostVerifier()
    report = verifier.calculate_cost(
        segments=segments,
        query=query,
        model="gpt-4o-mini",
        expected_output_tokens=350,
        monthly_requests=50_000,
    )
    print(report.summary())

    print("\nCross-Model Cost for the Same SynCare Developer Prompt:")
    print(f"{'Model':<20} {'Prompt Tokens':>14} {'Cost / Call':>14} {'50k Calls / Mo':>18}")
    print("-" * 70)
    for r in verifier.compare_models(
        segments=segments,
        query=query,
        models=["qwen2.5-7b", "gpt-4o-mini", "gpt-4o", "claude-3-5-sonnet", "deepseek-chat"],
        expected_output_tokens=350,
        monthly_requests=50_000,
    ):
        print(f"{r.model:<20} {r.total_prompt_tokens:>14} ${r.total_cost_per_request:>13.6f} ${r.monthly_projections['50k']:>16.2f}")

    return report


if __name__ == "__main__":
    test_basic_prompt_cost()
    test_model_cost_comparison()
    test_context_savings_simulation()
    test_standard_messages_list()
    test_syncare_developer_prompt_cost()
