"""
Interactive Prompt Cost Calculator:
Allows you to type or paste any prompt and see its exact token and dollar cost.
Supports prompt segments including system, instructions, few-shot examples,
retrieved context, chat history, and user queries. Also includes built-in
example templates and interactive session history tracking.
"""

import json
from typing import Any, Dict, List, Optional, Union
from ccv import PromptCostVerifier, PRICING_CATALOG, CostReport

PRELOADED_EXAMPLES = {
    "1": {
        "name": "SynCare Clinical Decision Support",
        "description": "Medical assistant prompt with clinical guidelines, EHR records, few-shot JSON format, and doctor chat history.",
        "model": "gpt-4o-mini",
        "system": "You are SynCare AI, a clinical decision support assistant.",
        "instructions": (
            "Review the patient EHR documents below. "
            "Highlight any abnormal vitals or drug interactions. "
            "Respond in structured JSON format with 'findings' and 'recommendations'."
        ),
        "examples": (
            "User: Check vitals for patient.\n"
            "AI: {\"findings\": \"BP 142/92 mmHg (Stage 2 HTN), Fasting glucose 118 mg/dL (Pre-diabetes)\", "
            "\"recommendations\": \"Review antihypertensive dosage; lifestyle counseling\"}"
        ),
        "retrieved": (
            "Patient: 54yo male. BP: 142/92 mmHg. Fasting glucose: 118 mg/dL. "
            "Current medication: Lisinopril 10mg daily, Metformin 500mg BID. "
            "ACC/AHA Guidelines: Initiate dual antihypertensive therapy if Stage 2 BP goal is not achieved within 4 weeks."
        ),
        "history": [
            {"role": "user", "content": "Doctor started review for patient vitals today."},
            {"role": "assistant", "content": "I have loaded today's lab results and medication logs. What specific query do you have?"}
        ],
        "query": "Does this patient require a medication adjustment for blood pressure?",
        "expected_output_tokens": 200,
        "monthly_requests": 50000,
    },
    "2": {
        "name": "Customer Support RAG Assistant",
        "description": "Telecom customer support prompt with policy knowledge base, QA examples, and prior customer dialogue.",
        "model": "gpt-4o-mini",
        "system": "You are a courteous customer support assistant for Apex Telecom.",
        "instructions": "Answer user questions using only the provided knowledge base articles. If unsure, offer to transfer to a live agent.",
        "examples": (
            "User: What is the return window for new handsets?\n"
            "AI: Handsets can be returned within 30 days of purchase in original packaging with proof of purchase."
        ),
        "retrieved": (
            "Knowledge Base Article #402: International Roaming Passes.\n"
            "Passes cost $10/day for 2GB high-speed data across 140+ countries. "
            "To activate, text ROAM to 5555 or toggle International Roaming under Account Settings."
        ),
        "history": [
            {"role": "user", "content": "Hello, I will be traveling to France next week on business."},
            {"role": "assistant", "content": "Hello! We have convenient roaming packages for France. How can I help prepare your mobile plan?"}
        ],
        "query": "How much does the roaming pass cost per day and how do I activate it?",
        "expected_output_tokens": 120,
        "monthly_requests": 25000,
    },
    "3": {
        "name": "Code Refactoring & Performance Optimizer",
        "description": "Developer assistant with system persona, optimization guidelines, few-shot code transformation, and chat context.",
        "model": "claude-3-5-sonnet",
        "system": "You are an expert systems software engineer specializing in Python performance optimization.",
        "instructions": "Analyze code snippets for asymptotic complexity and memory efficiency. Suggest vectorized solutions.",
        "examples": (
            "User: Optimize sum of squares in Python loop.\n"
            "AI: Use NumPy: np.sum(arr ** 2) or sum(x * x for x in arr) to avoid allocating intermediate lists."
        ),
        "retrieved": (
            "def find_duplicates(items):\n"
            "    seen = set()\n"
            "    dups = []\n"
            "    for x in items:\n"
            "        if x in seen:\n"
            "            dups.append(x)\n"
            "        seen.add(x)\n"
            "    return dups"
        ),
        "history": [
            {"role": "user", "content": "I have an ETL pipeline with performance bottlenecks when processing 10M records."},
            {"role": "assistant", "content": "Please share the relevant loop or helper function so I can identify hotspots."}
        ],
        "query": "How can I refactor find_duplicates for maximum speed and lower memory?",
        "expected_output_tokens": 300,
        "monthly_requests": 10000,
    },
}


def parse_history_input(raw: str) -> List[Dict[str, str]]:
    """Parses various history input formats (JSON array, delimited turns, or plain text)."""
    text = raw.strip()
    if not text:
        return []

    # 1. Try parsing JSON array or dict
    if (text.startswith("[") and text.endswith("]")) or (text.startswith("{") and text.endswith("}")):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [
                    {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
                    for m in parsed if isinstance(m, dict) and "content" in m
                ]
            elif isinstance(parsed, dict) and "role" in parsed and "content" in parsed:
                return [{"role": str(parsed["role"]), "content": str(parsed["content"])}]
        except Exception:
            pass

    # 2. Try parsing delimited turns (e.g. "User: ... | Assistant: ..." or newline separated)
    lines = [line.strip() for line in text.replace("\\n", "\n").split("\n") if line.strip()]
    if len(lines) == 1 and "|" in lines[0]:
        lines = [part.strip() for part in lines[0].split("|") if part.strip()]

    turns: List[Dict[str, str]] = []
    for line in lines:
        lower = line.lower()
        if lower.startswith(("user:", "human:", "u:")):
            content = line.split(":", 1)[1].strip()
            turns.append({"role": "user", "content": content})
        elif lower.startswith(("assistant:", "ai:", "bot:", "a:")):
            content = line.split(":", 1)[1].strip()
            turns.append({"role": "assistant", "content": content})
        else:
            role = "assistant" if (turns and turns[-1]["role"] == "user") else "user"
            turns.append({"role": role, "content": line})

    return turns


def prompt_multiline(title: str, prompt_text: str = "   > ") -> str:
    """Collects multi-line text until an empty line or 'END' is entered."""
    print(f"   Enter {title} line-by-line (type 'END' or press Enter on an empty line to finish):")
    lines = []
    while True:
        try:
            line = input(prompt_text)
            if not line or line.strip() == "END":
                break
            lines.append(line)
        except (EOFError, KeyboardInterrupt):
            break
    return "\n".join(lines)


def prompt_interactive_history() -> List[Dict[str, str]]:
    """Interactively prompts turn-by-turn for conversational chat history."""
    print("   Enter conversation turns (leave User blank to finish):")
    turns: List[Dict[str, str]] = []
    turn_num = 1
    while True:
        try:
            u = input(f"     Turn {turn_num} User: ").strip()
            if not u:
                break
            a = input(f"     Turn {turn_num} Assistant: ").strip()
            turns.append({"role": "user", "content": u})
            if a:
                turns.append({"role": "assistant", "content": a})
            turn_num += 1
        except (EOFError, KeyboardInterrupt):
            break
    return turns


def show_session_history(session_history: List[Dict[str, Any]]) -> None:
    """Displays a formatted table of all prompt tests conducted in this session."""
    if not session_history:
        print("\n[Session History] No prompts calculated yet in this session.\n")
        return

    print("\n" + "=" * 85)
    print(f"                           SESSION VERIFICATION HISTORY ({len(session_history)} runs)")
    print("=" * 85)
    print(f"{'Run':<6} {'Model':<18} {'Prompt Tok':<12} {'Cost / Call':<14} {'Monthly':<13} {'Active Segments'}")
    print("-" * 85)
    for item in session_history:
        run_id = f"#{item['run']}"
        model = item["model"]
        tokens = f"{item['total_tokens']:,}"
        cost_call = f"${item['cost_per_request']:.6f}"
        monthly = f"${item['monthly_cost']:,.2f}"
        active = ", ".join(item["segments_tokens"].keys())
        print(f"{run_id:<6} {model:<18} {tokens:<12} {cost_call:<14} {monthly:<13} {active}")
    print("=" * 85 + "\n")


def view_detailed_run(session_history: List[Dict[str, Any]]) -> None:
    """Allows user to inspect the full summary report of a previous run from session history."""
    if not session_history:
        print("\nNo runs available to inspect.\n")
        return
    show_session_history(session_history)
    try:
        choice = input("Enter Run # to view detailed report (or press Enter to return): ").strip().lstrip("#")
        if not choice:
            return
        run_idx = int(choice) - 1
        if 0 <= run_idx < len(session_history):
            item = session_history[run_idx]
            print("\n" + "=" * 65)
            print(f"      DETAILED REPORT FOR RUN #{item['run']} ({item['model']})")
            print("=" * 65)
            print(item["report"].summary())
            print(f"\nUser Query: {item['query']}")
            print("=" * 65 + "\n")
        else:
            print(f"Run #{choice} not found.")
    except (ValueError, EOFError, KeyboardInterrupt):
        return


def main():
    verifier = PromptCostVerifier()
    session_history: List[Dict[str, Any]] = []

    print("=" * 70)
    print("              INTERACTIVE PROMPT COST VERIFIER")
    print("=" * 70)
    print("Attributes tokens and exact costs across all prompt segments:")
    print("System, Instructions, Examples, Retrieved Context, History, and Query.")
    print(f"\nAvailable catalog models: {', '.join(PRICING_CATALOG.keys())}")

    while True:
        print("\n" + "-" * 70)
        print("OPTIONS: [Enter] Custom Prompt | [1-3] Load Prebuilt Example | [h] View History | [q] Quit")
        for key, eg in PRELOADED_EXAMPLES.items():
            print(f"  [{key}] {eg['name']} - {eg['description']}")
        print("-" * 70)

        try:
            choice = input("Select an option (default: Custom Prompt): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if choice in ("q", "quit", "exit"):
            print("Goodbye!")
            break
        elif choice in ("h", "history"):
            show_session_history(session_history)
            continue
        elif choice in ("d", "detail"):
            view_detailed_run(session_history)
            continue

        preloaded = PRELOADED_EXAMPLES.get(choice)
        if preloaded:
            print(f"\n[Loaded Example: {preloaded['name']}]")
            default_model = preloaded["model"]
            default_system = preloaded["system"]
            default_instructions = preloaded["instructions"]
            default_examples = preloaded["examples"]
            default_retrieved = preloaded["retrieved"]
            default_history = preloaded["history"]
            default_query = preloaded["query"]
            default_output_tokens = preloaded["expected_output_tokens"]
            default_volume = preloaded["monthly_requests"]
        else:
            default_model = "gpt-4o-mini"
            default_system = ""
            default_instructions = ""
            default_examples = ""
            default_retrieved = ""
            default_history = []
            default_query = ""
            default_output_tokens = 150
            default_volume = 50000

        try:
            # Model selection
            model_prompt = f"Select model (default: {default_model}): "
            model_input = input(model_prompt).strip() or default_model
            if model_input not in PRICING_CATALOG:
                print(f"Notice: '{model_input}' not in standard catalog. Using standard baseline pricing.")

            print("\n--- Enter Prompt Segments (press Enter to keep default / skip) ---")

            # 1. System Prompt
            if default_system:
                print(f"1. System Prompt / Persona [default: {default_system[:50]}...]:")
                system_in = input("   System: ").strip()
                system = system_in if system_in else default_system
            else:
                system = input("1. System Prompt / Persona: ").strip()

            # 2. Instructions
            if default_instructions:
                print(f"2. Instructions / Rules [default: {default_instructions[:50]}...]:")
                inst_in = input("   Instructions: ").strip()
                instructions = inst_in if inst_in else default_instructions
            else:
                instructions = input("2. Instructions / Rules: ").strip()

            # 3. Few-shot Examples
            print("3. Few-shot Examples / Demonstrations:")
            if default_examples:
                print(f"   [default: {default_examples[:50].replace(chr(10), ' ')}...]")
            print("   (Enter text, type '+' for multi-line entry, or press Enter to accept default/skip)")
            ex_in = input("   Examples: ").strip()
            if ex_in == "+":
                examples = prompt_multiline("few-shot examples")
            elif ex_in:
                examples = ex_in.replace("\\n", "\n")
            else:
                examples = default_examples

            # 4. Retrieved Context / Docs
            print("4. Retrieved RAG Context / Documents:")
            if default_retrieved:
                print(f"   [default: {default_retrieved[:50]}...]")
            print("   (Enter text, type '+' for multi-line entry, or press Enter to accept default/skip)")
            ret_in = input("   Retrieved Context: ").strip()
            if ret_in == "+":
                retrieved = prompt_multiline("retrieved context docs")
            elif ret_in:
                retrieved = ret_in.replace("\\n", "\n")
            else:
                retrieved = default_retrieved

            # 5. Chat History
            print("5. Prior Chat History:")
            if default_history:
                hist_preview = str(default_history)[:50]
                print(f"   [default: {hist_preview}...]")
            print("   (Enter: JSON array, 'User: ... | Assistant: ...', '+' for turns, or press Enter to accept default/skip)")
            hist_in = input("   Chat History: ").strip()
            if hist_in == "+":
                history_data = prompt_interactive_history()
            elif hist_in:
                history_data = parse_history_input(hist_in)
            else:
                history_data = default_history

            # 6. User Query
            if default_query:
                query_prompt = f"6. User Query / Question [default: {default_query}]: "
                query_in = input(query_prompt).strip()
                query = query_in if query_in else default_query
            else:
                query = input("6. User Query / Question (required): ").strip()

            if not query:
                print("Error: User query is required to calculate prompt cost.")
                continue

            # Output tokens & volume
            out_prompt = f"\nExpected output tokens (default: {default_output_tokens}): "
            out_in = input(out_prompt).strip()
            output_tokens = int(out_in) if out_in.isdigit() else default_output_tokens

            vol_prompt = f"Expected monthly calls (default: {default_volume:,}): "
            vol_in = input(vol_prompt).strip()
            volume = int(vol_in) if vol_in.isdigit() else default_volume

        except (EOFError, KeyboardInterrupt):
            print("\nAborted prompt input.")
            continue

        print("\nCalculating token attribution and costs...")
        report = verifier.calculate_cost(
            segments={
                "system": system,
                "instructions": instructions,
                "examples": examples,
                "retrieved": retrieved,
                "history": history_data,
            },
            query=query,
            model=model_input,
            expected_output_tokens=output_tokens,
            monthly_requests=volume,
        )

        print("\n" + report.summary())

        # Save to session history
        run_record = {
            "run": len(session_history) + 1,
            "model": report.model,
            "total_tokens": report.total_prompt_tokens,
            "output_tokens": output_tokens,
            "cost_per_request": report.total_cost_per_request,
            "monthly_cost": report.monthly_projections.get("custom", report.monthly_projections.get("50k", 0.0)),
            "monthly_volume": volume,
            "query": (query[:40] + "...") if len(query) > 40 else query,
            "segments_tokens": {k: v for k, v in report.tokens_by_segment.items() if v > 0},
            "report": report,
        }
        session_history.append(run_record)

        print(f"\n[Saved to session history as Run #{run_record['run']}]")


if __name__ == "__main__":
    main()
