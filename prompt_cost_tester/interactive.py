"""
Interactive Prompt Cost Calculator:
Allows you to type or paste any prompt and see its exact token and dollar cost.
Supports prompt segments including system, instructions, few-shot examples,
retrieved context, chat history, and user queries. Also includes built-in
example templates and interactive session history tracking.
"""

import json
import re
from typing import Any, Dict, List, Optional, Union
from ccv import PromptCostVerifier, PRICING_CATALOG, CostReport

PRODUCT_CATALOG = [
    {
        "name": "SmartWatch Pro X1",
        "keywords": ("smartwatch pro x1", "smartwatch", "pro x1", "watch"),
        "policy": "30-day return window from delivery. Must include original box and magnetic charger. Free returns if defective; 15% restocking fee if opened without defect.",
    },
    {
        "name": "NoiseCancel Studio Headphones",
        "keywords": ("noisecancel studio headphones", "noisecancel", "headphones", "headset"),
        "policy": "45-day return window for a full refund with a free prepaid return label. Ear cushions and headband must be clean and undamaged.",
    },
    {
        "name": "UltraBook Air 14 Laptop",
        "keywords": ("ultrabook air 14 laptop", "ultrabook", "air 14", "laptop"),
        "policy": "14-day return window. Must have no physical or liquid damage and be factory-reset with Find My Device disabled. 10% restocking fee applies to opened non-defective units.",
    },
    {
        "name": "EspressoMax Home Brewer",
        "keywords": ("espressomax home brewer", "espressomax", "brewer", "espresso", "coffee"),
        "policy": "30-day return window only if unused and sealed in original packaging. Once opened or brewed, it is not eligible for refund and is covered only by a 1-year warranty exchange.",
    },
    {
        "name": "ErgoMesh Office Chair",
        "keywords": ("ergomesh office chair", "ergomesh", "office chair", "chair"),
        "policy": "60-day trial and return window. Customer pays a $25 return pickup fee unless the item arrived damaged or missing parts.",
    },
]

_KB_TEXT = "Product Return Policy Knowledge Base:\n" + "\n".join(
    f"{i}. {p['name']}: {p['policy']}" for i, p in enumerate(PRODUCT_CATALOG, 1)
)

PRELOADED_EXAMPLES = {
    "2": {
        "name": "Customer Support RAG Assistant",
        "description": "Customer support prompt with 5 products, their return policies, QA examples, and prior customer dialogue.",
        "model": "qwen2.5-7b",
        "system": "You are a courteous customer support assistant for Apex Retail Store.",
        "instructions": (
            "Answer customer questions about products and their return policies using only the provided policy knowledge base. "
            "State the exact return window, condition requirements, and any applicable fees. "
            "If unsure, offer to transfer to a live agent."
        ),
        "examples": (
            "User: Can I return the ErgoMesh Office Chair if I just don't find it comfortable?\n"
            "AI: Yes. The ErgoMesh Office Chair has a 60-day trial and return window. "
            "A $25 return pickup fee applies unless the chair arrived damaged or with missing parts."
        ),
        "retrieved": _KB_TEXT,
        "history": [
            {"role": "user", "content": "Hi, I placed an order last week for an UltraBook Air 14 Laptop and an EspressoMax Home Brewer."},
            {"role": "assistant", "content": "Hello! I can help you check the return options for items in your order. Which product are you looking to return and what is its condition?"}
        ],
        "query": "I opened and tested the UltraBook Air 14 Laptop 10 days after delivery—can I return it, and what fee applies?",
        "expected_output_tokens": 120,
        "monthly_requests": 25000,
    },
}


def _extract_products(text: str) -> List[str]:
    """Returns names of products from PRODUCT_CATALOG mentioned in text."""
    lower = text.lower()
    return [
        p["name"]
        for p in PRODUCT_CATALOG
        if any(re.search(rf"\b{re.escape(kw)}\b", lower) for kw in p["keywords"])
    ]


def assess_query_completeness(
    query: str,
    base_output_tokens: int,
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Checks query completeness against the KB and identifies missing details that inflate cost."""
    lower = query.lower()

    matched_products = _extract_products(query)
    history_products = _extract_products(" ".join(m.get("content", "") for m in (history or [])))
    asks_all_products = bool(re.search(r"\b(all|every|each|compare|list)\b.*\b(product|item|polic)", lower))
    has_product = bool(matched_products) or asks_all_products

    has_timeframe = bool(
        re.search(r"\b\d+\s*(day|days|week|weeks|month|months|yr|year|years)\b", lower)
        or re.search(r"\b(today|yesterday|last week|last month)\b", lower)
    )
    asks_policy_info = bool(
        re.search(r"\b(what is|what's|tell me|explain|policy|window|fee|fees)\b", lower)
        and not re.search(r"\b(can i|could i|may i|am i able to|eligible)\b", lower)
    )
    needs_timeframe = not asks_policy_info

    has_condition = bool(
        re.search(
            r"\b(opened|unopened|sealed|unused|used|brewed|tested|defective|defect|"
            r"damaged|damage|missing parts|no damage|undamaged|clean|factory[- ]reset|reset)\b",
            lower,
        )
    )

    warnings: List[str] = []
    missing_fields: List[str] = []
    cost_drivers: List[Dict[str, str]] = []

    if not has_product:
        missing_fields.append("product name")
        warnings.append(
            "Missing product name: none of the 5 products in the knowledge base were specified "
            "(return windows vary from 14 to 60 days across products)."
        )
        cost_drivers.append({
            "item": "Product name",
            "reason": (
                "Return windows (14-60 days) and fees vary across all 5 products. "
                "Omitting it forces a multi-product explanation (+output tokens), a clarifying follow-up turn (~2x cost), "
                "and prevents scoping retrieved context to 1 product."
            ),
        })
    elif asks_all_products and not matched_products:
        cost_drivers.append({
            "item": "Single product focus",
            "reason": (
                "Asking about all products keeps all 5 policies in retrieved context and increases output length."
            ),
        })

    if needs_timeframe and not has_timeframe:
        missing_fields.append("return timeframe (days since delivery)")
        warnings.append(
            "Missing return timeframe: eligibility depends on days since delivery "
            "(14, 30, 45, or 60 days depending on product)."
        )
        cost_drivers.append({
            "item": "Return timeframe (days since delivery)",
            "reason": (
                "Eligibility depends on exact days since delivery (14, 30, 45, or 60 days). "
                "Without it, the model outputs conditional branches and needs a follow-up turn (~2x cost)."
            ),
        })

    if not has_condition:
        cost_drivers.append({
            "item": "Item condition / defect status",
            "reason": (
                "Fees and refund eligibility change by condition (sealed vs. opened vs. defective/damaged, "
                "e.g., 10%-15% restocking fee, $25 pickup fee, or warranty-only). Leaving it out risks an extra clarification turn."
            ),
        })

    if not missing_fields:
        return {
            "status": "COMPLETE",
            "matched_products": matched_products or ["All 5 products"],
            "history_products": history_products,
            "asks_policy_info": asks_policy_info,
            "has_timeframe": has_timeframe,
            "has_condition": has_condition,
            "missing_fields": [],
            "cost_drivers": cost_drivers,
            "warnings": [],
            "adjusted_output_tokens": base_output_tokens,
            "estimated_turns": 1,
            "retry_multiplier": 1.0,
        }

    # Incomplete queries require longer clarifying/multi-policy responses and extra follow-up turns.
    if len(missing_fields) == 1:
        adjusted_output = int(round(base_output_tokens * 1.67))
        estimated_turns = 2
    else:
        adjusted_output = int(round(base_output_tokens * 2.0))
        estimated_turns = 2

    return {
        "status": "INCOMPLETE",
        "matched_products": matched_products,
        "history_products": history_products,
        "asks_policy_info": asks_policy_info,
        "has_timeframe": has_timeframe,
        "has_condition": has_condition,
        "missing_fields": missing_fields,
        "cost_drivers": cost_drivers,
        "warnings": warnings,
        "adjusted_output_tokens": adjusted_output,
        "estimated_turns": estimated_turns,
        "retry_multiplier": float(estimated_turns),
    }


def build_reframed_guidance(
    verifier: PromptCostVerifier,
    model_input: str,
    segments: Dict[str, Any],
    query: str,
    base_output_tokens: int,
    volume: int,
    current_report: CostReport,
    assessment: Dict[str, Any],
) -> Dict[str, Any]:
    """Computes a context-aware reframed query and exact cost comparison for the current context."""
    matched = [p for p in assessment["matched_products"] if p != "All 5 products"]
    from_history = False
    if matched:
        target_product = matched[0]
    elif assessment["history_products"]:
        target_product = assessment["history_products"][0]
        from_history = True
    else:
        target_product = PRODUCT_CATALOG[0]["name"]

    product_entry = next((p for p in PRODUCT_CATALOG if p["name"] == target_product), PRODUCT_CATALOG[0])
    single_kb = f"Product Return Policy Knowledge Base:\n1. {product_entry['name']}: {product_entry['policy']}"

    needs_reframe = assessment["status"] == "INCOMPLETE" or not assessment["has_condition"]
    if needs_reframe:
        if assessment["asks_policy_info"]:
            reframed_query = (
                f"What is the return window, condition requirement, and fee for an opened {target_product}?"
            )
        else:
            reframed_query = (
                f"I opened the {target_product} 10 days after delivery with no damage—"
                f"can I return it, and what fee applies?"
            )
    else:
        reframed_query = query

    reframed_report = (
        verifier.calculate_cost(
            segments=segments,
            query=reframed_query,
            model=model_input,
            expected_output_tokens=base_output_tokens,
            monthly_requests=volume,
        )
        if needs_reframe
        else current_report
    )

    scoped_report = verifier.calculate_cost(
        segments={**segments, "retrieved": single_kb},
        query=reframed_query,
        model=model_input,
        expected_output_tokens=base_output_tokens,
        monthly_requests=volume,
    )

    return {
        "needs_reframe": needs_reframe,
        "target_product": target_product,
        "from_history": from_history,
        "reframed_query": reframed_query,
        "reframed_report": reframed_report,
        "scoped_report": scoped_report,
    }


def format_reframing_guidance(
    report: CostReport,
    assessment: Dict[str, Any],
    guidance: Dict[str, Any],
    volume: int,
) -> str:
    """Formats missing cost drivers and context-specific question reframing recommendations."""
    lines: List[str] = []
    lines.append("\nMissing Details Increasing Cost:")
    if assessment["cost_drivers"]:
        for driver in assessment["cost_drivers"]:
            lines.append(f"  - Missing {driver['item']}: {driver['reason']}")
    else:
        lines.append("  - None: product name, timeframe, and condition are all specified (1-turn resolution).")

    current_resolved = report.total_cost_per_request * assessment["retry_multiplier"]
    reframed_report = guidance["reframed_report"]
    scoped_report = guidance["scoped_report"]

    has_missing_for_retry = assessment["status"] == "INCOMPLETE"
    lines.append("\nHow to Reframe Your Question to Reduce Cost:")
    if has_missing_for_retry:
        source_note = " (from your chat history)" if guidance["from_history"] else ""
        lines.append(f"  Target Product{source_note}: {guidance['target_product']}")
        lines.append(f"  Suggested Question : \"{guidance['reframed_query']}\"")

        reframed_saved = current_resolved - reframed_report.total_cost_per_request
        reframed_pct = (reframed_saved / current_resolved * 100.0) if current_resolved > 0 else 0.0
        lines.extend([
            f"  1) Reframe (avoids {assessment['estimated_turns']}-turn retry & extra output tokens):",
            f"     Current resolved : ${current_resolved:.6f}/query "
            f"({report.total_prompt_tokens} in + {report.expected_output_tokens} out x {assessment['estimated_turns']} turns)",
            f"     Reframed (1 turn): ${reframed_report.total_cost_per_request:.6f}/query "
            f"({reframed_report.total_prompt_tokens} in + {reframed_report.expected_output_tokens} out) -> "
            f"saves ${reframed_saved:.6f}/query (-{reframed_pct:.1f}%, ${reframed_saved * volume:,.2f}/mo at {volume:,} calls)",
        ])
    elif not assessment["has_condition"]:
        lines.append(
            "  Your question identifies the product, and adding item condition upfront prevents follow-up turns on fees:"
        )
        lines.append(f"  Suggested Question : \"{guidance['reframed_query']}\"")
    else:
        lines.append("  Your question already includes product, timeframe, and condition (no multi-turn retry overhead).")

    ret_before = report.tokens_by_segment.get("retrieved", 0)
    ret_after = scoped_report.tokens_by_segment.get("retrieved", 0)
    scoped_saved = current_resolved - scoped_report.total_cost_per_request
    scoped_pct = (scoped_saved / current_resolved * 100.0) if current_resolved > 0 else 0.0
    step_label = "2)" if has_missing_for_retry else "1)"
    lines.extend([
        f"  {step_label} With single-product KB retrieval for {guidance['target_product']} "
        f"(drops retrieved context from {ret_before} -> {ret_after} tok):",
        f"     Scoped cost      : ${scoped_report.total_cost_per_request:.6f}/query "
        f"({scoped_report.total_prompt_tokens} in + {scoped_report.expected_output_tokens} out) -> "
        f"saves ${scoped_saved:.6f}/query (-{scoped_pct:.1f}%, ${scoped_saved * volume:,.2f}/mo at {volume:,} calls)",
    ])

    lines.extend([
        "",
        "Query Completeness & Accuracy Assessment:",
        f"  Status                 : {assessment['status']}",
        f"  Matched Product(s)     : {', '.join(assessment['matched_products']) if assessment['matched_products'] else 'None (ambiguous)'}",
        f"  Return Timeframe Given : {'Yes' if assessment['has_timeframe'] else 'No'}",
        f"  Condition Stated       : {'Yes' if assessment['has_condition'] else 'No'}",
        f"  Expected Output Tokens : {report.expected_output_tokens} tok (baseline: {guidance['reframed_report'].expected_output_tokens} tok)",
    ])
    if assessment["warnings"]:
        retry_overhead = current_resolved - report.total_cost_per_request
        lines.append(
            f"  Retry / Multi-Turn Est.: ~{assessment['estimated_turns']} turns needed "
            f"(${current_resolved:.6f} total/resolved query; +${retry_overhead * volume:,.2f}/mo at {volume:,} calls)"
        )
    else:
        lines.append("  Accuracy Risk          : Low (query specifies product and timeframe for exact KB lookup)")

    return "\n".join(lines)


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
            print(item["report"].summary(include_simulations=False))
            if item.get("guidance_text"):
                print(item["guidance_text"])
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
        print("OPTIONS: [2] Load Prebuilt Example | [h] View History | [q] Quit")
        for key, eg in PRELOADED_EXAMPLES.items():
            print(f"  [{key}] {eg['name']} - {eg['description']}")
        print("-" * 70)

        try:
            choice = input("Select an option (default: 2): ").strip().lower() or "2"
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
        if not preloaded:
            print("Invalid option. Please select [2], [h], or [q].")
            continue

        print(f"\n[Loaded Example: {preloaded['name']}]")
        model_input = preloaded["model"]
        system = preloaded["system"]
        instructions = preloaded["instructions"]
        examples = preloaded["examples"]
        retrieved = preloaded["retrieved"]
        history_data = preloaded["history"]
        base_output_tokens = preloaded["expected_output_tokens"]
        volume = preloaded["monthly_requests"]

        print("\nLoaded 5-Product Return Policy Knowledge Base:")
        for idx, prod in enumerate(PRODUCT_CATALOG, 1):
            print(f"  {idx}. {prod['name']}")

        try:
            print(f"\nDefault customer question: {preloaded['query']}")
            query_in = input("What is the customer question? (press Enter for default): ").strip()
            query = query_in if query_in else preloaded["query"]
        except (EOFError, KeyboardInterrupt):
            print("\nAborted prompt input.")
            continue

        assessment = assess_query_completeness(query, base_output_tokens, history=history_data)
        output_tokens = assessment["adjusted_output_tokens"]
        segments = {
            "system": system,
            "instructions": instructions,
            "examples": examples,
            "retrieved": retrieved,
            "history": history_data,
        }

        print("\nCalculating token attribution and costs...")
        report = verifier.calculate_cost(
            segments=segments,
            query=query,
            model=model_input,
            expected_output_tokens=output_tokens,
            monthly_requests=volume,
        )

        guidance = build_reframed_guidance(
            verifier=verifier,
            model_input=model_input,
            segments=segments,
            query=query,
            base_output_tokens=base_output_tokens,
            volume=volume,
            current_report=report,
            assessment=assessment,
        )
        guidance_text = format_reframing_guidance(report, assessment, guidance, volume)

        print("\n" + report.summary(include_simulations=False))
        print(guidance_text)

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
            "guidance_text": guidance_text,
        }
        session_history.append(run_record)

        print(f"\n[Saved to session history as Run #{run_record['run']}]")


if __name__ == "__main__":
    main()
