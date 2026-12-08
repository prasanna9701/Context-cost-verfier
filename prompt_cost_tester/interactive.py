"""
Interactive Prompt Cost Calculator:
Allows you to type or paste any prompt and see its exact token and dollar cost.
Supports prompt segments including system, instructions, few-shot examples,
retrieved context, chat history, and user queries. Also includes built-in
example templates and interactive session history tracking.
"""

from datetime import datetime
import json
import os
from pathlib import Path
import re
import tempfile
import textwrap
from typing import Any, Dict, List, Optional, Tuple
from ccv import PromptCostVerifier, PRICING_CATALOG, CostReport
from ccv.tasks import load_tasks

if "MPLCONFIGDIR" not in os.environ:
    _mpl_default = Path.home() / ".matplotlib"
    if not (_mpl_default.exists() and os.access(_mpl_default, os.W_OK)):
        os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "ccv_matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch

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

BENCHMARK_DIR = Path(__file__).resolve().parent.parent / "benchmark"
_WORKLOAD_ORDER = {"qa": 0, "extraction": 1, "tool_call": 2}
_KESTREL_DEFAULT_OUTPUT_TOKENS = {"qa": 25, "extraction": 65, "tool_call": 45}


def _load_kestrel_tasks() -> List[Dict[str, Any]]:
    """Loads Kestrel Robotics benchmark tasks ordered by workload (qa, extraction, tool_call)."""
    if not (BENCHMARK_DIR / "tasks").exists():
        return []
    tasks = load_tasks(BENCHMARK_DIR)
    return sorted(tasks, key=lambda t: (_WORKLOAD_ORDER.get(t["workload"], 99), t["id"]))


def _kestrel_menu_description() -> str:
    """Builds a concise description of the available Kestrel Robotics benchmark tasks."""
    try:
        tasks = _load_kestrel_tasks()
    except Exception:
        tasks = []
    if not tasks:
        return "Kestrel Robotics benchmark v1.0 tasks (qa, extraction, tool_call) with shared tool catalog."
    ids = ", ".join(t["id"] for t in tasks)
    return f"Kestrel Robotics benchmark v1.0 ({len(tasks)} tasks: {ids}; 8 shared tools, 5 docs, history)."


PRELOADED_EXAMPLES = {
    "1": {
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
    "2": {
        "name": "Kestrel Robotics Benchmark",
        "description": _kestrel_menu_description(),
        "kind": "kestrel",
        "model": "qwen2.5-7b",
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


def select_retrieved_kb(matched_products: List[str], full_kb: str) -> Tuple[str, bool]:
    """Scopes the retrieved KB to only the matched product(s) when specific products are named."""
    specific = [p for p in matched_products if p != "All 5 products"]
    if not specific or len(specific) >= len(PRODUCT_CATALOG):
        return full_kb, False
    entries = [p for p in PRODUCT_CATALOG if p["name"] in specific]
    if not entries:
        return full_kb, False
    scoped = "Product Return Policy Knowledge Base:\n" + "\n".join(
        f"{i}. {p['name']}: {p['policy']}" for i, p in enumerate(entries, 1)
    )
    return scoped, True


def build_reframed_guidance(
    verifier: PromptCostVerifier,
    model_input: str,
    segments: Dict[str, Any],
    full_kb: str,
    is_scoped: bool,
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

    unscoped_report = verifier.calculate_cost(
        segments={**segments, "retrieved": full_kb},
        query=query,
        model=model_input,
        expected_output_tokens=current_report.expected_output_tokens,
        monthly_requests=volume,
    ) if is_scoped else current_report

    reframed_report = (
        verifier.calculate_cost(
            segments={**segments, "retrieved": full_kb},
            query=reframed_query,
            model=model_input,
            expected_output_tokens=base_output_tokens,
            monthly_requests=volume,
        )
        if needs_reframe
        else unscoped_report
    )

    scoped_report = (
        current_report
        if (is_scoped and not needs_reframe)
        else verifier.calculate_cost(
            segments={**segments, "retrieved": single_kb},
            query=reframed_query,
            model=model_input,
            expected_output_tokens=base_output_tokens,
            monthly_requests=volume,
        )
    )

    return {
        "needs_reframe": needs_reframe,
        "is_scoped": is_scoped,
        "target_product": target_product,
        "from_history": from_history,
        "reframed_query": reframed_query,
        "unscoped_report": unscoped_report,
        "reframed_report": reframed_report,
        "scoped_report": scoped_report,
        "baseline_output_tokens": reframed_report.expected_output_tokens,
        "context_summary": f"{len(PRODUCT_CATALOG)} products in PRODUCT_CATALOG",
    }


def assess_kestrel_task(
    task: Dict[str, Any],
    query: str,
    base_output_tokens: int,
) -> Dict[str, Any]:
    """Assesses context overhead and history reliance for a Kestrel Robotics benchmark task."""
    workload = task["workload"]
    seg = task["segments"]
    retrieved = seg.get("retrieved") or []
    tools = seg.get("tools") or []
    history = seg.get("history") or []
    gold_idx = task.get("gold_doc")
    has_gold = isinstance(gold_idx, int) and 0 <= gold_idx < len(retrieved)
    gold_title = retrieved[gold_idx]["title"] if has_gold else "N/A"
    target_tool_name = (task.get("grader") or {}).get("name") if workload == "tool_call" else None

    has_explicit_id = bool(re.search(r"\b(KR4?-\d+|INV-\d+|SC-[A-Z]+-\d+|K[2349]|Stowbot)\b", query))
    history_required = bool(history) and not has_explicit_id

    cost_drivers: List[Dict[str, str]] = []
    if len(retrieved) > 1 and has_gold:
        cost_drivers.append({
            "prefix": "",
            "item": f"Unscoped Retrieved Context ({len(retrieved)} docs)",
            "reason": (
                f"All {len(retrieved)} documents are included when only gold_doc #{gold_idx + 1} "
                f"('{gold_title}') is needed to answer."
            ),
        })
    if tools:
        if workload in ("qa", "extraction"):
            cost_drivers.append({
                "prefix": "",
                "item": f"Unused Tool Catalogue ({len(tools)} tools)",
                "reason": (
                    f"All {len(tools)} Kestrel tool schemas are attached even though '{workload}' "
                    "instructions forbid calling tools."
                ),
            })
        else:
            cost_drivers.append({
                "prefix": "",
                "item": f"Unscoped Tool Catalogue ({len(tools)} tools)",
                "reason": (
                    f"All {len(tools)} Kestrel tool schemas are attached when only "
                    f"'{target_tool_name}' is required."
                ),
            })
    if history_required:
        cost_drivers.append({
            "prefix": "",
            "item": "History-Dependent Query",
            "reason": (
                f"Query depends on {len(history) // 2} prior conversation turn(s) for device/order/location context."
            ),
        })

    gold_badge = f"1 of {len(retrieved)} ({gold_title})" if has_gold else f"{len(retrieved)} docs"
    tools_badge = (
        f"{len(tools)} loaded ({'1' if target_tool_name else '0'} needed)"
        if tools
        else "None loaded"
    )

    return {
        "mode": "kestrel",
        "status": "OPTIMIZABLE" if ((len(retrieved) > 1 and has_gold) or tools) else "COMPLETE",
        "task_id": task["id"],
        "workload": workload,
        "gold_doc_title": gold_title,
        "retrieved_count": len(retrieved),
        "tools_count": len(tools),
        "target_tool": target_tool_name,
        "history_required": history_required,
        "matched_products": [task["id"]],
        "history_products": [],
        "asks_policy_info": False,
        "has_timeframe": True,
        "has_condition": True,
        "missing_fields": [],
        "section4_title": "4. BENCHMARK CONTEXT AUDIT & COST DRIVERS",
        "drivers_empty_msg": "None: benchmark context is already scoped to the gold document and required tools.",
        "checks": [
            ("Task / Workload", f"{task['id']} ({workload})", True),
            ("Gold Document", gold_badge, not (len(retrieved) > 1 and has_gold)),
            ("Tool Catalogue", tools_badge, not bool(tools)),
        ],
        "cost_drivers": cost_drivers,
        "warnings": [],
        "adjusted_output_tokens": base_output_tokens,
        "estimated_turns": 1,
        "retry_multiplier": 1.0,
    }


def build_kestrel_guidance(
    verifier: PromptCostVerifier,
    model_input: str,
    task: Dict[str, Any],
    query: str,
    base_output_tokens: int,
    volume: int,
    current_report: CostReport,
) -> Dict[str, Any]:
    """Computes exact ablation/scoping scenarios (gold_doc only, scoped tools, combined) for a Kestrel task."""
    seg = task["segments"]
    retrieved = seg.get("retrieved") or []
    tools = seg.get("tools") or []
    gold_idx = task.get("gold_doc")
    has_gold = isinstance(gold_idx, int) and 0 <= gold_idx < len(retrieved)
    gold_title = retrieved[gold_idx]["title"] if has_gold else "All retrieved docs"
    gold_retrieved = [retrieved[gold_idx]] if has_gold else retrieved

    target_tool_name = (task.get("grader") or {}).get("name") if task["workload"] == "tool_call" else None
    scoped_tools = (
        [t for t in tools if (t.get("function") or {}).get("name") == target_tool_name]
        if target_tool_name
        else []
    )

    gold_doc_report = (
        verifier.calculate_cost(
            segments={**seg, "retrieved": gold_retrieved},
            query=query,
            model=model_input,
            expected_output_tokens=base_output_tokens,
            monthly_requests=volume,
        )
        if (has_gold and len(retrieved) > 1)
        else current_report
    )

    scoped_tools_report = (
        verifier.calculate_cost(
            segments={**seg, "tools": scoped_tools},
            query=query,
            model=model_input,
            expected_output_tokens=base_output_tokens,
            monthly_requests=volume,
        )
        if tools
        else current_report
    )

    optimized_report = (
        verifier.calculate_cost(
            segments={**seg, "retrieved": gold_retrieved, "tools": scoped_tools},
            query=query,
            model=model_input,
            expected_output_tokens=base_output_tokens,
            monthly_requests=volume,
        )
        if ((has_gold and len(retrieved) > 1) or tools)
        else current_report
    )

    base_cost = current_report.total_cost_per_request

    def _row(label: str, rep: CostReport) -> Dict[str, Any]:
        cost = rep.total_cost_per_request
        saved = max(0.0, base_cost - cost)
        pct = (saved / base_cost * 100.0) if base_cost > 0 else 0.0
        return {
            "label": label,
            "in_tok": rep.total_prompt_tokens,
            "out_tok": rep.expected_output_tokens,
            "turns": 1,
            "resolved_cost": cost,
            "monthly_cost": cost * volume,
            "saved_pct": pct,
            "monthly_saved": saved * volume,
        }

    scenario_rows: List[Dict[str, Any]] = [_row("Full Benchmark Prompt", current_report)]
    if has_gold and len(retrieved) > 1:
        scenario_rows.append(_row(f"Gold Doc Only (1/{len(retrieved)} docs)", gold_doc_report))
    if tools:
        tool_lbl = f"Scoped Tool (1/{len(tools)} tools)" if target_tool_name else f"Drop Unused Tools (0/{len(tools)})"
        scenario_rows.append(_row(tool_lbl, scoped_tools_report))
    if has_gold and len(retrieved) > 1 and tools:
        scenario_rows.append(_row("Gold Doc + Scoped Tools", optimized_report))

    ret_before = current_report.tokens_by_segment.get("retrieved", 0)
    ret_after = optimized_report.tokens_by_segment.get("retrieved", 0)
    tools_before = current_report.tokens_by_segment.get("tools", 0)
    tools_after = optimized_report.tokens_by_segment.get("tools", 0)
    tot_before = current_report.total_prompt_tokens
    tot_after = optimized_report.total_prompt_tokens

    if target_tool_name:
        recommendation = (
            f"Keep only gold_doc '{gold_title}' (retrieved: {ret_before} -> {ret_after} tok) and scope tools "
            f"to '{target_tool_name}' ({tools_before} -> {tools_after} tok) to cut prompt {tot_before} -> {tot_after} tok."
        )
    else:
        recommendation = (
            f"Keep only gold_doc '{gold_title}' (retrieved: {ret_before} -> {ret_after} tok) and drop the unused "
            f"tool catalogue ({tools_before} -> 0 tok) to cut prompt {tot_before} -> {tot_after} tok."
        )

    return {
        "mode": "kestrel",
        "needs_reframe": False,
        "is_scoped": False,
        "target_product": f"{task['id']} ({task['workload']})",
        "from_history": False,
        "reframed_query": recommendation,
        "unscoped_report": current_report,
        "reframed_report": scoped_tools_report,
        "scoped_report": optimized_report,
        "scenario_rows": scenario_rows,
        "baseline_output_tokens": base_output_tokens,
        "section5_title": "5. CONTEXT SCOPING & COST COMPARISON",
        "pdf_opt_title": "COST OPTIMIZATION & CONTEXT SCOPING ANALYSIS",
        "callout_header": f"Task: {task['id']} ({task['workload']})   |   Gold Doc: {gold_title}",
        "callout_sublabel": "Recommended Context Scoping:",
        "callout_value": recommendation,
        "scope_effect_line": (
            f"Retrieved {ret_before} -> {ret_after} tok | Tools {tools_before} -> {tools_after} tok "
            f"| Total {tot_before} -> {tot_after} tok"
        ),
        "context_summary": (
            f"Kestrel Robotics benchmark v1.0 task '{task['id']}' ({task['workload']}); "
            f"{len(retrieved)} retrieved docs, {len(tools)} tools"
        ),
    }


def _collect_projection_rows(report: CostReport, volume: int, retry_multiplier: float) -> List[Tuple[str, int, float, float]]:
    """Builds sorted (label, count, single_call_monthly, resolved_monthly) projection rows."""
    tiers: Dict[int, str] = {
        10_000: "10,000 / mo",
        50_000: "50,000 / mo",
        100_000: "100,000 / mo",
        1_000_000: "1,000,000 / mo",
    }
    if volume in tiers:
        tiers[volume] = f"{volume:,} / mo (Target)"
    else:
        tiers[volume] = f"{volume:,} / mo (Target)"

    rows: List[Tuple[str, int, float, float]] = []
    for count in sorted(tiers):
        single = report.total_cost_per_request * count
        resolved = single * retry_multiplier
        rows.append((tiers[count], count, single, resolved))
    return rows


def _collect_scenario_rows(
    report: CostReport,
    assessment: Dict[str, Any],
    guidance: Dict[str, Any],
    volume: int,
) -> List[Dict[str, Any]]:
    """Builds comparison rows for Unscoped / Current vs. Reframed vs. Scoped KB scenarios."""
    if "scenario_rows" in guidance:
        return guidance["scenario_rows"]

    current_resolved = report.total_cost_per_request * assessment["retry_multiplier"]
    unscoped_report = guidance["unscoped_report"]
    reframed_report = guidance["reframed_report"]
    scoped_report = guidance["scoped_report"]

    if guidance["is_scoped"] and assessment["status"] == "COMPLETE":
        unscoped_cost = unscoped_report.total_cost_per_request
        sc_cost = report.total_cost_per_request
        saved = unscoped_cost - sc_cost
        pct = (saved / unscoped_cost * 100.0) if unscoped_cost > 0 else 0.0
        return [
            {
                "label": "Unscoped 5-Product KB",
                "in_tok": unscoped_report.total_prompt_tokens,
                "out_tok": unscoped_report.expected_output_tokens,
                "turns": 1,
                "resolved_cost": unscoped_cost,
                "monthly_cost": unscoped_cost * volume,
                "saved_pct": 0.0,
                "monthly_saved": 0.0,
            },
            {
                "label": "Current (Single-Product KB)",
                "in_tok": report.total_prompt_tokens,
                "out_tok": report.expected_output_tokens,
                "turns": 1,
                "resolved_cost": sc_cost,
                "monthly_cost": sc_cost * volume,
                "saved_pct": pct,
                "monthly_saved": saved * volume,
            },
        ]

    rows: List[Dict[str, Any]] = [
        {
            "label": "Current Query",
            "in_tok": report.total_prompt_tokens,
            "out_tok": report.expected_output_tokens,
            "turns": assessment["estimated_turns"],
            "resolved_cost": current_resolved,
            "monthly_cost": current_resolved * volume,
            "saved_pct": 0.0,
            "monthly_saved": 0.0,
        }
    ]

    if assessment["status"] == "INCOMPLETE" and not guidance["is_scoped"]:
        ref_cost = reframed_report.total_cost_per_request
        ref_saved = current_resolved - ref_cost
        ref_pct = (ref_saved / current_resolved * 100.0) if current_resolved > 0 else 0.0
        rows.append({
            "label": "Reframed Query (Full KB)",
            "in_tok": reframed_report.total_prompt_tokens,
            "out_tok": reframed_report.expected_output_tokens,
            "turns": 1,
            "resolved_cost": ref_cost,
            "monthly_cost": ref_cost * volume,
            "saved_pct": ref_pct,
            "monthly_saved": ref_saved * volume,
        })

    sc_cost = scoped_report.total_cost_per_request
    sc_saved = current_resolved - sc_cost
    sc_pct = (sc_saved / current_resolved * 100.0) if current_resolved > 0 else 0.0
    rows.append({
        "label": "Reframed + Single-Product KB" if assessment["status"] == "INCOMPLETE" else "Current + Single-Product KB",
        "in_tok": scoped_report.total_prompt_tokens,
        "out_tok": scoped_report.expected_output_tokens,
        "turns": 1,
        "resolved_cost": sc_cost,
        "monthly_cost": sc_cost * volume,
        "saved_pct": sc_pct,
        "monthly_saved": sc_saved * volume,
    })
    return rows


def format_full_report(
    run_number: int,
    query: str,
    report: CostReport,
    assessment: Dict[str, Any],
    guidance: Dict[str, Any],
    volume: int,
    timestamp: str,
) -> str:
    """Formats the complete prompt cost, completeness, and reframing analysis as a structured report."""
    w = 88
    sep_heavy = "=" * w
    sep_light = "-" * w
    current_resolved = report.total_cost_per_request * assessment["retry_multiplier"]
    baseline_out = guidance["reframed_report"].expected_output_tokens

    lines: List[str] = [
        "",
        sep_heavy,
        f"PROMPT COST VERIFICATION REPORT (Run #{run_number})".center(w),
        sep_heavy,
        f"Generated : {timestamp:<24} Model   : {report.model}",
        f"Volume    : {volume:,} calls / month".ljust(36) + f"Status  : {assessment['status']} (~{assessment['estimated_turns']} turn(s))",
        f"Query     : \"{query}\"",
        sep_light,
        "",
        "1. EXECUTIVE SUMMARY",
        sep_light,
        f"  Total Prompt Tokens   : {report.total_prompt_tokens:,} tok",
        f"  Expected Output       : {report.expected_output_tokens:,} tok (baseline: {baseline_out:,} tok)",
        f"  Cost per Single Call  : ${report.total_cost_per_request:.6f} USD "
        f"(Input: ${report.input_cost_per_request:.6f}, Output: ${report.output_cost_per_request:.6f})",
    ]
    if assessment["retry_multiplier"] > 1.0:
        retry_overhead = current_resolved - report.total_cost_per_request
        lines.append(
            f"  Est. Resolved Cost    : ${current_resolved:.6f} USD / query "
            f"(~{assessment['estimated_turns']} turns; +${retry_overhead * volume:,.2f}/mo overhead)"
        )
    else:
        lines.append(f"  Est. Resolved Cost    : ${current_resolved:.6f} USD / query (1 turn; no retry overhead)")
    lines.append(f"  Est. Prefill Latency  : {report.estimated_prefill_ms:.1f} ms")

    lines.extend([
        "",
        "2. SEGMENT TOKEN & COST BREAKDOWN",
        sep_light,
        f"  {'Segment':<16} {'Tokens':>8} {'Share %':>10} {'Cost / Req':>15} {f'Monthly ({volume:,})':>18}",
        "  " + "-" * 72,
    ])
    for seg, count in report.tokens_by_segment.items():
        if count > 0:
            pct = report.percentages_by_segment.get(seg, 0.0)
            cost = report.cost_by_segment.get(seg, 0.0)
            lines.append(f"  {seg:<16} {count:>8,} {pct:>9.1f}% ${cost:>14.6f} ${cost * volume:>17.2f}")
    lines.extend([
        "  " + "-" * 72,
        f"  {'TOTAL (Input)':<16} {report.total_prompt_tokens:>8,} {'100.0%':>10} "
        f"${report.input_cost_per_request:>14.6f} ${report.input_cost_per_request * volume:>17.2f}",
        f"  {'Output (Est.)':<16} {report.expected_output_tokens:>8,} {'-':>10} "
        f"${report.output_cost_per_request:>14.6f} ${report.output_cost_per_request * volume:>17.2f}",
    ])

    proj_rows = _collect_projection_rows(report, volume, assessment["retry_multiplier"])
    has_retry = assessment["retry_multiplier"] > 1.0
    lines.extend([
        "",
        "3. MONTHLY VOLUME PROJECTIONS",
        sep_light,
    ])
    if has_retry:
        resolved_hdr = f"Resolved (~{assessment['estimated_turns']} turns)"
        lines.append(f"  {'Monthly Volume':<24} {'Single-Call Cost':>20} {resolved_hdr:>24}")
        lines.append("  " + "-" * 72)
        for label, _, single, resolved in proj_rows:
            lines.append(f"  {label:<24} ${single:>19,.2f} ${resolved:>23,.2f}")
    else:
        lines.append(f"  {'Monthly Volume':<24} {'Projected Cost':>20}")
        lines.append("  " + "-" * 48)
        for label, _, single, _ in proj_rows:
            lines.append(f"  {label:<24} ${single:>19,.2f}")

    if "checks" in assessment:
        checks = assessment["checks"]
    else:
        matched_str = ", ".join(assessment["matched_products"]) if assessment["matched_products"] else "MISSING"
        timeframe_str = (
            "Present" if assessment["has_timeframe"]
            else ("Not required (general policy)" if assessment["asks_policy_info"] else "MISSING")
        )
        condition_str = "Present" if assessment["has_condition"] else "MISSING"
        checks = [
            ("Product Name", matched_str, matched_str != "MISSING"),
            ("Return Timeframe", timeframe_str, timeframe_str != "MISSING"),
            ("Condition / Defect", condition_str, condition_str != "MISSING"),
        ]

    lines.extend([
        "",
        assessment.get("section4_title", "4. QUERY COMPLETENESS & MISSING COST DRIVERS"),
        sep_light,
    ])
    for lbl, val, _ in checks:
        lines.append(f"  {lbl:<19}: {val}")
    lines.extend([
        "",
        "  Details Increasing Cost:",
    ])
    if assessment["cost_drivers"]:
        for driver in assessment["cost_drivers"]:
            prefix = driver.get("prefix", "Missing ")
            lines.append(f"    * {prefix}{driver['item']}: {driver['reason']}")
    else:
        lines.append(f"    * {assessment.get('drivers_empty_msg', 'None: product name, timeframe, and condition are all specified.')}")

    scenario_rows = _collect_scenario_rows(report, assessment, guidance, volume)
    lines.extend([
        "",
        guidance.get("section5_title", "5. QUESTION REFRAMING & COST COMPARISON"),
        sep_light,
    ])
    if "callout_header" in guidance:
        lines.extend([
            f"  {guidance['callout_header']}",
            f"  {guidance['callout_sublabel']} {guidance['callout_value']}",
            f"  Scoping Effect     : {guidance['scope_effect_line']}",
        ])
    else:
        ret_before = guidance["unscoped_report"].tokens_by_segment.get("retrieved", 0)
        ret_after = guidance["scoped_report"].tokens_by_segment.get("retrieved", 0)
        source_note = " (from chat history)" if guidance["from_history"] else ""
        lines.append(f"  Target Product{source_note}: {guidance['target_product']}")
        if guidance["needs_reframe"]:
            lines.append(f"  Suggested Reframed Question : \"{guidance['reframed_query']}\"")
        else:
            lines.append("  Question Framing            : Already complete (no retry turns expected).")
        lines.append(f"  Single-Product KB Effect    : Scopes retrieved context from {ret_before} -> {ret_after} tok")

    lines.extend([
        "",
        f"  {'Scenario':<29} {'In':>5} {'Out':>5} {'Turns':>5} {'Resolved/Q':>12} {f'Mo ({volume:,})':>12} {'Savings':>12}",
        "  " + "-" * 86,
    ])
    for row in scenario_rows:
        sav_str = f"-{row['saved_pct']:.1f}%" if row["saved_pct"] > 0 else "-"
        lines.append(
            f"  {row['label']:<29} {row['in_tok']:>5,} {row['out_tok']:>5,} {row['turns']:>5} "
            f"${row['resolved_cost']:>11.6f} ${row['monthly_cost']:>11.2f} {sav_str:>12}"
        )

    lines.extend([
        "",
        "6. OPTIMIZATION INSIGHTS",
        sep_light,
    ])
    for insight in report.savings_insights:
        lines.append(f"  * {insight}")
    best_row = scenario_rows[-1]
    if best_row["monthly_saved"] > 0:
        lines.append(
            f"  * Applying the top optimization saves ${best_row['monthly_saved']:,.2f}/mo "
            f"(-{best_row['saved_pct']:.1f}%) at {volume:,} calls/month."
        )
    lines.append(sep_heavy)
    return "\n".join(lines)


def format_markdown_report(
    run_number: int,
    query: str,
    report: CostReport,
    assessment: Dict[str, Any],
    guidance: Dict[str, Any],
    volume: int,
    timestamp: str,
) -> str:
    """Formats the same verification report as clean Markdown for file export."""
    current_resolved = report.total_cost_per_request * assessment["retry_multiplier"]
    baseline_out = guidance["reframed_report"].expected_output_tokens
    proj_rows = _collect_projection_rows(report, volume, assessment["retry_multiplier"])
    scenario_rows = _collect_scenario_rows(report, assessment, guidance, volume)

    lines: List[str] = [
        f"# Prompt Cost Verification Report (Run #{run_number})",
        "",
        f"- **Generated:** {timestamp}",
        f"- **Model:** `{report.model}`",
        f"- **Monthly Volume:** {volume:,} calls",
        f"- **Query Status:** `{assessment['status']}` (~{assessment['estimated_turns']} turn(s))",
        f"- **Query:** {query}",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Total Prompt Tokens:** {report.total_prompt_tokens:,}",
        f"- **Expected Output Tokens:** {report.expected_output_tokens:,} (baseline: {baseline_out:,})",
        f"- **Cost per Single Call:** ${report.total_cost_per_request:.6f} USD (Input: ${report.input_cost_per_request:.6f}, Output: ${report.output_cost_per_request:.6f})",
        f"- **Estimated Resolved Cost / Query:** ${current_resolved:.6f} USD",
        f"- **Estimated Prefill Latency:** {report.estimated_prefill_ms:.1f} ms",
        "",
        "## 2. Segment Token & Cost Breakdown",
        "",
        f"| Segment | Tokens | Share % | Cost / Req | Monthly ({volume:,} calls) |",
        "|---|---:|---:|---:|---:|",
    ]
    for seg, count in report.tokens_by_segment.items():
        if count > 0:
            pct = report.percentages_by_segment.get(seg, 0.0)
            cost = report.cost_by_segment.get(seg, 0.0)
            lines.append(f"| `{seg}` | {count:,} | {pct:.1f}% | ${cost:.6f} | ${cost * volume:.2f} |")
    lines.append(
        f"| **TOTAL (Input)** | **{report.total_prompt_tokens:,}** | **100.0%** | "
        f"**${report.input_cost_per_request:.6f}** | **${report.input_cost_per_request * volume:.2f}** |"
    )
    lines.append(
        f"| Output (Est.) | {report.expected_output_tokens:,} | - | "
        f"${report.output_cost_per_request:.6f} | ${report.output_cost_per_request * volume:.2f} |"
    )

    lines.extend([
        "",
        "## 3. Monthly Volume Projections",
        "",
        "| Monthly Volume | Single-Call Cost | Resolved Cost |" if assessment["retry_multiplier"] > 1.0 else "| Monthly Volume | Projected Cost |",
        "|---|---:|---:|" if assessment["retry_multiplier"] > 1.0 else "|---|---:|",
    ])
    for label, _, single, resolved in proj_rows:
        if assessment["retry_multiplier"] > 1.0:
            lines.append(f"| {label} | ${single:,.2f} | ${resolved:,.2f} |")
        else:
            lines.append(f"| {label} | ${single:,.2f} |")

    md_sec4 = assessment.get("section4_title", "4. QUERY COMPLETENESS & MISSING COST DRIVERS")
    md_sec4_title = md_sec4.split(". ", 1)[1].title() if ". " in md_sec4 else md_sec4
    lines.extend([
        "",
        f"## 4. {md_sec4_title}",
        "",
    ])
    if "checks" in assessment:
        for lbl, val, _ in assessment["checks"]:
            lines.append(f"- **{lbl}:** {val}")
        lines.append("")
    if assessment["cost_drivers"]:
        for driver in assessment["cost_drivers"]:
            prefix = driver.get("prefix", "Missing ")
            lines.append(f"- **{prefix}{driver['item']}:** {driver['reason']}")
    else:
        lines.append(f"- {assessment.get('drivers_empty_msg', 'None: product name, timeframe, and condition are all specified.')}")

    md_sec5 = guidance.get("section5_title", "5. QUESTION REFRAMING & COST COMPARISON")
    md_sec5_title = md_sec5.split(". ", 1)[1].title() if ". " in md_sec5 else md_sec5
    lines.extend([
        "",
        f"## 5. {md_sec5_title}",
        "",
    ])
    if "callout_header" in guidance:
        lines.extend([
            f"- **{guidance['callout_header']}**",
            f"- **{guidance['callout_sublabel']}** {guidance['callout_value']}",
        ])
    else:
        lines.extend([
            f"- **Target Product:** {guidance['target_product']}" + (" *(from chat history)*" if guidance["from_history"] else ""),
            f"- **Suggested Question:** `{guidance['reframed_query']}`",
        ])
    lines.extend([
        "",
        f"| Scenario | Input Tok | Output Tok | Turns | Resolved / Query | Monthly ({volume:,}) | Savings |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in scenario_rows:
        sav = f"-{row['saved_pct']:.1f}% (${row['monthly_saved']:,.2f}/mo)" if row["saved_pct"] > 0 else "-"
        lines.append(
            f"| {row['label']} | {row['in_tok']:,} | {row['out_tok']:,} | {row['turns']} | "
            f"${row['resolved_cost']:.6f} | ${row['monthly_cost']:.2f} | {sav} |"
        )

    lines.extend(["", "## 6. Optimization Insights", ""])
    for insight in report.savings_insights:
        lines.append(f"- {insight}")
    best_row = scenario_rows[-1]
    if best_row["monthly_saved"] > 0:
        lines.append(
            f"- Applying the top optimization saves **${best_row['monthly_saved']:,.2f}/mo (-{best_row['saved_pct']:.1f}%)** at {volume:,} calls/month."
        )
    return "\n".join(lines) + "\n"


def _style_pdf_table(tbl, header_bg: str = "#1E293B", zebra_bg: str = "#F8FAFC", bold_last: bool = False, font_size: float = 8.0) -> None:
    """Applies consistent typography, padding, and subtle borders to a matplotlib table."""
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(font_size)
    cells = tbl.get_celld()
    max_row = max(r for r, _ in cells)
    for (r, c), cell in cells.items():
        cell.set_linewidth(0.5)
        cell.set_edgecolor("#CBD5E1")
        cell.PAD = 0.08
        if r == 0:
            cell.set_facecolor(header_bg)
            cell.get_text().set_color("#FFFFFF")
            cell.get_text().set_fontweight("bold")
        else:
            is_total = bold_last and r >= max_row - 1
            cell.set_facecolor("#EFF6FF" if is_total else (zebra_bg if r % 2 == 0 else "#FFFFFF"))
            cell.get_text().set_color("#0F172A")
            if is_total:
                cell.get_text().set_fontweight("bold")


class _PdfFlow:
    """Tracks vertical cursor across 8.5x11 PDF pages so boxes, tables, and charts never overlap."""

    def __init__(self, run_number: int, model: str, volume: int, timestamp: str):
        self.run_number = run_number
        self.model = model
        self.volume = volume
        self.timestamp = timestamp
        self.pages: List[plt.Figure] = []
        self.fig: Optional[plt.Figure] = None
        self.y = 0.965
        self.bottom_margin = 0.06

    def new_page(self, subtitle: Optional[str] = None) -> None:
        fig = plt.figure(figsize=(8.5, 11.0))
        fig.patch.set_facecolor("#FFFFFF")
        self.fig = fig
        self.pages.append(fig)
        if len(self.pages) == 1:
            fig.add_artist(FancyBboxPatch(
                (0.05, 0.905), 0.90, 0.062, boxstyle="round,pad=0.004,rounding_size=0.008",
                facecolor="#0F172A", edgecolor="none", transform=fig.transFigure,
            ))
            fig.text(0.068, 0.943, "PROMPT COST VERIFICATION REPORT", color="#FFFFFF", fontsize=14, fontweight="bold")
            fig.text(
                0.068, 0.917,
                f"Run #{self.run_number}   |   Generated: {self.timestamp}   |   Model: {self.model}   |   Target Volume: {self.volume:,} calls/mo",
                color="#CBD5E1", fontsize=8.5,
            )
            self.y = 0.888
        else:
            banner_title = subtitle or f"PROMPT COST VERIFICATION REPORT (Cont. - Run #{self.run_number})"
            fig.add_artist(FancyBboxPatch(
                (0.05, 0.918), 0.90, 0.048, boxstyle="round,pad=0.004,rounding_size=0.008",
                facecolor="#0F172A", edgecolor="none", transform=fig.transFigure,
            ))
            fig.text(0.068, 0.946, banner_title, color="#FFFFFF", fontsize=12.5, fontweight="bold")
            fig.text(
                0.068, 0.925,
                f"Run #{self.run_number}  |  Model: {self.model}  |  Generated: {self.timestamp}",
                color="#CBD5E1", fontsize=8.5,
            )
            self.y = 0.898

    def ensure_space(self, needed_h: float, cont_title: Optional[str] = None) -> None:
        if self.fig is None or (self.y - needed_h) < self.bottom_margin:
            self.new_page(subtitle=cont_title)

    def section_heading(self, title: str, needed_body_h: float = 0.08, cont_title: Optional[str] = None) -> None:
        self.ensure_space(0.028 + needed_body_h, cont_title=cont_title)
        self.y -= 0.018
        self.fig.text(0.05, self.y, title, color="#0F172A", fontsize=10.5, fontweight="bold", va="bottom")
        self.y -= 0.010

    def finalize(self, pdf: PdfPages) -> None:
        total = len(self.pages)
        for idx, fig in enumerate(self.pages, 1):
            fig.text(0.5, 0.025, f"Page {idx} of {total}  •  Context Cost Verifier (ccv)",
                     ha="center", color="#94A3B8", fontsize=8)
            pdf.savefig(fig)
            plt.close(fig)


def generate_pdf_report(
    out_path: Path,
    run_number: int,
    query: str,
    report: CostReport,
    assessment: Dict[str, Any],
    guidance: Dict[str, Any],
    volume: int,
    timestamp: str,
) -> Path:
    """Generates a reactive multi-page PDF cost verification & reframing report sized to its content."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    current_resolved = report.total_cost_per_request * assessment["retry_multiplier"]
    baseline_out = guidance["reframed_report"].expected_output_tokens
    proj_rows = _collect_projection_rows(report, volume, assessment["retry_multiplier"])
    scenario_rows = _collect_scenario_rows(report, assessment, guidance, volume)
    active_segs = [(seg, count) for seg, count in report.tokens_by_segment.items() if count > 0]
    is_complete = assessment["status"] == "COMPLETE"

    flow = _PdfFlow(run_number, report.model, volume, timestamp)
    flow.new_page()

    # User query card (height scales with wrapped query line count)
    wrapped_query = textwrap.fill(f'"{query}"', width=94)
    q_lines = wrapped_query.count("\n") + 1
    q_box_h = 0.044 + q_lines * 0.0165
    flow.ensure_space(q_box_h)
    q_bottom = flow.y - q_box_h
    flow.fig.add_artist(FancyBboxPatch(
        (0.05, q_bottom), 0.90, q_box_h, boxstyle="round,pad=0.004,rounding_size=0.008",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.8, transform=flow.fig.transFigure,
    ))
    flow.fig.text(0.065, flow.y - 0.018, "USER QUERY", color="#475569", fontsize=8, fontweight="bold")
    badge_bg = "#DCFCE7" if is_complete else "#FEF3C7"
    badge_fg = "#166534" if is_complete else "#92400E"
    flow.fig.add_artist(FancyBboxPatch(
        (0.735, flow.y - 0.027), 0.20, 0.022, boxstyle="round,pad=0.002,rounding_size=0.006",
        facecolor=badge_bg, edgecolor=badge_fg, linewidth=0.7, transform=flow.fig.transFigure,
    ))
    flow.fig.text(0.835, flow.y - 0.016, f"{assessment['status']} (~{assessment['estimated_turns']} turn(s))",
                  color=badge_fg, fontsize=7.5, fontweight="bold", ha="center", va="center")
    flow.fig.text(0.065, flow.y - 0.036, wrapped_query, color="#0F172A", fontsize=9, va="top", linespacing=1.3)
    flow.y = q_bottom - 0.018

    # 1. Executive Summary KPI cards
    kpi_h = 0.072
    flow.section_heading("1. EXECUTIVE SUMMARY", needed_body_h=kpi_h)
    kpis = [
        ("PROMPT TOKENS", f"{report.total_prompt_tokens:,}", "input tokens"),
        ("EXPECTED OUTPUT", f"{report.expected_output_tokens:,}", f"baseline: {baseline_out:,} tok"),
        ("SINGLE-CALL COST", f"${report.total_cost_per_request:.6f}", f"{report.estimated_prefill_ms:.1f} ms prefill"),
        ("RESOLVED COST", f"${current_resolved:.6f}", f"{assessment['estimated_turns']} turn(s) est."),
    ]
    card_w = 0.213
    kpi_bottom = flow.y - kpi_h
    for idx, (label, val, sub) in enumerate(kpis):
        x0 = 0.05 + idx * (card_w + 0.016)
        flow.fig.add_artist(FancyBboxPatch(
            (x0, kpi_bottom), card_w, kpi_h, boxstyle="round,pad=0.003,rounding_size=0.008",
            facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.8, transform=flow.fig.transFigure,
        ))
        flow.fig.text(x0 + 0.012, kpi_bottom + 0.057, label, color="#64748B", fontsize=7.5, fontweight="bold")
        flow.fig.text(x0 + 0.012, kpi_bottom + 0.028, val, color="#0F172A", fontsize=12.5, fontweight="bold")
        flow.fig.text(x0 + 0.012, kpi_bottom + 0.008, sub, color="#475569", fontsize=7.5)
    flow.y = kpi_bottom - 0.018

    # 2. Segment Token & Cost Breakdown (height scales with active segments)
    seg_table_rows = [
        [
            seg,
            f"{count:,}",
            f"{report.percentages_by_segment.get(seg, 0.0):.1f}%",
            f"${report.cost_by_segment.get(seg, 0.0):.6f}",
            f"${report.cost_by_segment.get(seg, 0.0) * volume:.2f}",
        ]
        for seg, count in active_segs
    ]
    seg_table_rows.append([
        "TOTAL (Input)",
        f"{report.total_prompt_tokens:,}",
        "100.0%",
        f"${report.input_cost_per_request:.6f}",
        f"${report.input_cost_per_request * volume:.2f}",
    ])
    seg_table_rows.append([
        "Output (Est.)",
        f"{report.expected_output_tokens:,}",
        "-",
        f"${report.output_cost_per_request:.6f}",
        f"${report.output_cost_per_request * volume:.2f}",
    ])
    seg_h = max(0.20, (len(seg_table_rows) + 1) * 0.027 + 0.02)
    flow.section_heading("2. SEGMENT TOKEN & COST BREAKDOWN", needed_body_h=seg_h)
    seg_bottom = flow.y - seg_h

    ax_tbl = flow.fig.add_axes([0.05, seg_bottom, 0.475, seg_h])
    ax_tbl.axis("off")
    seg_tbl = ax_tbl.table(
        cellText=seg_table_rows,
        colLabels=["Segment", "Tokens", "Share %", "Cost / Req", f"Mo ({volume:,})"],
        colWidths=[0.28, 0.14, 0.16, 0.22, 0.20],
        loc="upper center",
        cellLoc="right",
    )
    for r in range(len(seg_table_rows) + 1):
        seg_tbl[(r, 0)].get_text().set_ha("left")
    _style_pdf_table(seg_tbl, bold_last=True, font_size=7.8)
    seg_tbl.scale(1.0, 1.32)

    bar_pad_b = 0.042
    ax_bar = flow.fig.add_axes([0.645, seg_bottom + bar_pad_b, 0.305, max(0.14, seg_h - bar_pad_b - 0.01)])
    seg_names = [s for s, _ in reversed(active_segs)]
    seg_pcts = [report.percentages_by_segment.get(s, 0.0) for s in seg_names]
    seg_counts = [c for _, c in reversed(active_segs)]
    colors = ["#D97706" if (s == "retrieved" and p >= 40.0) else "#2563EB" for s, p in zip(seg_names, seg_pcts)]
    bars = ax_bar.barh(seg_names, seg_pcts, color=colors, height=0.6)
    ax_bar.set_xlim(0, max(seg_pcts or [10]) * 1.40)
    ax_bar.set_xlabel("Prompt Token Share (%)", fontsize=8, color="#334155")
    ax_bar.tick_params(axis="both", labelsize=7.5, colors="#334155")
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, cnt, pct in zip(bars, seg_counts, seg_pcts):
        ax_bar.text(bar.get_width() + max(seg_pcts or [10]) * 0.02, bar.get_y() + bar.get_height() / 2,
                    f"{cnt} ({pct:.1f}%)", va="center", fontsize=7, color="#0F172A")
    flow.y = seg_bottom - 0.018

    # 3. Monthly Volume Projections
    has_retry = assessment["retry_multiplier"] > 1.0
    proj_headers = ["Monthly Volume", "Input Cost", "Output Cost", "Single-Call Total"]
    if has_retry:
        proj_headers.append(f"Resolved (~{assessment['estimated_turns']} turns)")
    proj_cells = []
    for label, count, single, resolved in proj_rows:
        row = [
            label,
            f"${report.input_cost_per_request * count:,.2f}",
            f"${report.output_cost_per_request * count:,.2f}",
            f"${single:,.2f}",
        ]
        if has_retry:
            row.append(f"${resolved:,.2f}")
        proj_cells.append(row)
    proj_h = (len(proj_cells) + 1) * 0.029 + 0.02
    flow.section_heading("3. MONTHLY VOLUME PROJECTIONS", needed_body_h=proj_h)
    proj_bottom = flow.y - proj_h
    ax_proj = flow.fig.add_axes([0.05, proj_bottom, 0.90, proj_h])
    ax_proj.axis("off")
    proj_tbl = ax_proj.table(cellText=proj_cells, colLabels=proj_headers, loc="upper center", cellLoc="right")
    for r in range(len(proj_cells) + 1):
        proj_tbl[(r, 0)].get_text().set_ha("left")
    _style_pdf_table(proj_tbl, font_size=8.2)
    proj_tbl.scale(1.0, 1.42)

    # ---- Start Optimization & Reframing Page ----
    opt_title = guidance.get("pdf_opt_title", "COST OPTIMIZATION & QUESTION REFRAMING ANALYSIS")
    flow.new_page(subtitle=opt_title)

    # 4. Query Completeness & Missing Cost Drivers (box expands dynamically with bullet count!)
    if "checks" in assessment:
        checks = assessment["checks"]
    else:
        matched_val = ", ".join(assessment["matched_products"]) if assessment["matched_products"] else "MISSING"
        tf_val = "Present" if assessment["has_timeframe"] else ("N/A (policy info)" if assessment["asks_policy_info"] else "MISSING")
        cond_val = "Present" if assessment["has_condition"] else "MISSING"
        checks = [
            ("Product Name", matched_val, matched_val != "MISSING"),
            ("Return Timeframe", tf_val, tf_val != "MISSING"),
            ("Condition / Defect", cond_val, cond_val != "MISSING"),
        ]

    if assessment["cost_drivers"]:
        wrapped_drivers = [
            textwrap.fill(f"• {d.get('prefix', 'Missing ')}{d['item']}: {d['reason']}", width=102)
            for d in assessment["cost_drivers"]
        ]
    else:
        empty_msg = assessment.get(
            "drivers_empty_msg",
            "None: product name, timeframe, and condition are all specified (1-turn resolution).",
        )
        wrapped_drivers = [f"• {empty_msg}"]

    line_step = 0.0165
    bullet_gap = 0.011
    drivers_text_h = sum((b.count("\n") + 1) * line_step + bullet_gap for b in wrapped_drivers)
    drivers_box_h = 0.022 + drivers_text_h
    badge_h = 0.048
    sec4_h = badge_h + 0.014 + drivers_box_h

    sec4_heading = assessment.get("section4_title", "4. QUERY COMPLETENESS & MISSING COST DRIVERS")
    flow.section_heading(sec4_heading, needed_body_h=sec4_h, cont_title=opt_title)
    badge_bottom = flow.y - badge_h
    chk_w = 0.288
    for idx, (lbl, val, ok) in enumerate(checks):
        x0 = 0.05 + idx * (chk_w + 0.018)
        bg = "#F0FDF4" if ok else "#FEF2F2"
        bd = "#86EFAC" if ok else "#FCA5A5"
        fg = "#166534" if ok else "#991B1B"
        flow.fig.add_artist(FancyBboxPatch(
            (x0, badge_bottom), chk_w, badge_h, boxstyle="round,pad=0.003,rounding_size=0.006",
            facecolor=bg, edgecolor=bd, linewidth=0.8, transform=flow.fig.transFigure,
        ))
        flow.fig.text(x0 + 0.012, badge_bottom + 0.031, lbl, color="#475569", fontsize=7.5, fontweight="bold")
        flow.fig.text(x0 + 0.012, badge_bottom + 0.010, textwrap.shorten(val, width=32, placeholder="..."),
                      color=fg, fontsize=8.5, fontweight="bold")

    drivers_bottom = badge_bottom - 0.014 - drivers_box_h
    flow.fig.add_artist(FancyBboxPatch(
        (0.05, drivers_bottom), 0.90, drivers_box_h, boxstyle="round,pad=0.004,rounding_size=0.008",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.8, transform=flow.fig.transFigure,
    ))
    y_drv = drivers_bottom + drivers_box_h - 0.014
    for idx, bullet in enumerate(wrapped_drivers):
        col = "#0F172A" if assessment["cost_drivers"] else "#166534"
        wt = "normal" if assessment["cost_drivers"] else "bold"
        flow.fig.text(0.065, y_drv, bullet, color=col, fontsize=8.2, fontweight=wt, va="top", linespacing=1.28)
        y_drv -= (bullet.count("\n") + 1) * line_step + bullet_gap
    flow.y = drivers_bottom - 0.018

    # 5. Question Reframing & Cost Comparison (callout + table + bar chart sized dynamically)
    if "callout_header" in guidance:
        callout_hdr = guidance["callout_header"]
        reframe_label = guidance["callout_sublabel"]
        callout_body = guidance["callout_value"]
    else:
        ret_before = guidance["unscoped_report"].tokens_by_segment.get("retrieved", 0)
        ret_after = guidance["scoped_report"].tokens_by_segment.get("retrieved", 0)
        source_note = " (from chat history)" if guidance["from_history"] else ""
        callout_hdr = (
            f"Target Product{source_note}: {guidance['target_product']}   |   "
            f"Single-Product KB Scope: retrieved {ret_before} -> {ret_after} tok"
        )
        reframe_label = "Suggested Reframed Question:" if guidance["needs_reframe"] else "Current Question (Already Complete):"
        callout_body = f'"{guidance["reframed_query"]}"'

    wrapped_reframe = textwrap.fill(callout_body, width=94)
    ref_lines = wrapped_reframe.count("\n") + 1
    ref_box_h = 0.052 + ref_lines * 0.0165
    comp_h = (len(scenario_rows) + 1) * 0.029 + 0.014
    cbar_h = max(0.105, len(scenario_rows) * 0.038 + 0.035)
    sec5_h = ref_box_h + 0.014 + comp_h + 0.042 + cbar_h

    sec5_heading = guidance.get("section5_title", "5. QUESTION REFRAMING & COST COMPARISON")
    flow.section_heading(sec5_heading, needed_body_h=sec5_h, cont_title=opt_title)
    ref_bottom = flow.y - ref_box_h
    flow.fig.add_artist(FancyBboxPatch(
        (0.05, ref_bottom), 0.90, ref_box_h, boxstyle="round,pad=0.004,rounding_size=0.008",
        facecolor="#EFF6FF", edgecolor="#3B82F6", linewidth=0.9, transform=flow.fig.transFigure,
    ))
    flow.fig.text(
        0.065, flow.y - 0.016,
        callout_hdr,
        color="#1E40AF", fontsize=8.2, fontweight="bold",
    )
    flow.fig.text(0.065, flow.y - 0.036, reframe_label, color="#475569", fontsize=7.8, fontweight="bold")
    flow.fig.text(0.065, flow.y - 0.053, wrapped_reframe, color="#0F172A", fontsize=8.5, va="top", linespacing=1.28)

    comp_bottom = ref_bottom - 0.014 - comp_h
    ax_comp = flow.fig.add_axes([0.05, comp_bottom, 0.90, comp_h])
    ax_comp.axis("off")
    comp_cells = [
        [
            r["label"],
            f"{r['in_tok']:,}",
            f"{r['out_tok']:,}",
            str(r["turns"]),
            f"${r['resolved_cost']:.6f}",
            f"${r['monthly_cost']:.2f}",
            f"-{r['saved_pct']:.1f}% (${r['monthly_saved']:,.2f})" if r["saved_pct"] > 0 else "-",
        ]
        for r in scenario_rows
    ]
    comp_tbl = ax_comp.table(
        cellText=comp_cells,
        colLabels=["Scenario", "In Tok", "Out Tok", "Turns", "Resolved / Q", f"Mo ({volume:,})", "Savings"],
        colWidths=[0.27, 0.09, 0.09, 0.07, 0.14, 0.13, 0.21],
        loc="upper center",
        cellLoc="right",
    )
    for r in range(len(comp_cells) + 1):
        comp_tbl[(r, 0)].get_text().set_ha("left")
    _style_pdf_table(comp_tbl, font_size=7.8)
    comp_tbl.scale(1.0, 1.42)

    cbar_bottom = comp_bottom - 0.018 - cbar_h
    ax_cbar = flow.fig.add_axes([0.27, cbar_bottom + 0.025, 0.64, max(0.08, cbar_h - 0.03)])
    c_labels = [r["label"] for r in reversed(scenario_rows)]
    c_costs = [r["monthly_cost"] for r in reversed(scenario_rows)]
    c_saves = [r["saved_pct"] for r in reversed(scenario_rows)]
    c_colors = []
    rev_rows = list(reversed(scenario_rows))
    for idx, r in enumerate(rev_rows):
        if r["saved_pct"] == 0:
            c_colors.append("#DC2626" if not is_complete else "#64748B")
        elif idx == 0:
            c_colors.append("#16A34A")
        else:
            c_colors.append("#2563EB")
    cbars = ax_cbar.barh(c_labels, c_costs, color=c_colors, height=0.55)
    ax_cbar.set_xlim(0, max(c_costs or [1.0]) * 1.38)
    ax_cbar.set_xlabel(f"Estimated Monthly Cost (USD at {volume:,} queries/mo)", fontsize=8, color="#334155")
    ax_cbar.tick_params(axis="both", labelsize=7.5, colors="#334155")
    ax_cbar.spines["top"].set_visible(False)
    ax_cbar.spines["right"].set_visible(False)
    ax_cbar.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, cost, sav in zip(cbars, c_costs, c_saves):
        lbl_txt = f"${cost:.2f}/mo" + (f" (-{sav:.1f}%)" if sav > 0 else "")
        ax_cbar.text(bar.get_width() + max(c_costs or [1.0]) * 0.02, bar.get_y() + bar.get_height() / 2,
                     lbl_txt, va="center", fontsize=7.5, fontweight="bold", color="#0F172A")
    flow.y = cbar_bottom - 0.015

    # 6. Optimization Insights & Context Summary
    insight_lines: List[str] = list(report.savings_insights)
    best_row = scenario_rows[-1]
    if best_row["monthly_saved"] > 0:
        insight_lines.append(
            f"Top Optimization: '{best_row['label']}' saves ${best_row['monthly_saved']:,.2f}/mo "
            f"(-{best_row['saved_pct']:.1f}%) at {volume:,} queries/month."
        )
    context_desc = guidance.get("context_summary", f"{len(PRODUCT_CATALOG)} products in PRODUCT_CATALOG")
    insight_lines.append(
        f"Evaluated Context: {context_desc}; "
        f"active segments: {', '.join(s for s, _ in active_segs)}."
    )
    wrapped_insights = [textwrap.fill(f"• {ins}", width=102) for ins in insight_lines]
    ins_text_h = sum((w.count("\n") + 1) * 0.016 + 0.008 for w in wrapped_insights)
    ins_box_h = 0.020 + ins_text_h

    flow.section_heading("6. OPTIMIZATION INSIGHTS & CONTEXT SUMMARY", needed_body_h=ins_box_h, cont_title=opt_title)
    ins_bottom = flow.y - ins_box_h
    flow.fig.add_artist(FancyBboxPatch(
        (0.05, ins_bottom), 0.90, ins_box_h, boxstyle="round,pad=0.004,rounding_size=0.008",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.8, transform=flow.fig.transFigure,
    ))
    y_ins = ins_bottom + ins_box_h - 0.013
    for w_ins in wrapped_insights:
        flow.fig.text(0.065, y_ins, w_ins, color="#0F172A", fontsize=8.0, va="top", linespacing=1.26)
        y_ins -= (w_ins.count("\n") + 1) * 0.016 + 0.008

    with PdfPages(out_path) as pdf:
        flow.finalize(pdf)

    return out_path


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


def _select_history_run(session_history: List[Dict[str, Any]], prompt: str) -> Optional[Dict[str, Any]]:
    """Prompts the user to pick a run from session_history (default: latest run)."""
    if not session_history:
        print("\nNo runs available.\n")
        return None
    show_session_history(session_history)
    try:
        default_num = str(len(session_history))
        choice = input(f"{prompt} (default: #{default_num}, Enter to cancel if none): ").strip().lstrip("#")
        if not choice:
            choice = default_num
        run_idx = int(choice) - 1
        if 0 <= run_idx < len(session_history):
            return session_history[run_idx]
        print(f"Run #{choice} not found.")
    except (ValueError, EOFError, KeyboardInterrupt):
        return None
    return None


def view_detailed_run(session_history: List[Dict[str, Any]]) -> None:
    """Allows user to inspect the full summary report of a previous run from session history."""
    item = _select_history_run(session_history, "Enter Run # to view full report")
    if item:
        print(item["full_report"])


def download_pdf_report(
    filename: str,
    run_number: int,
    query: str,
    report: CostReport,
    assessment: Dict[str, Any],
    guidance: Dict[str, Any],
    volume: int,
    timestamp: str,
) -> Path:
    """Saves the PDF report directly into the user's Downloads folder (falling back locally if restricted)."""
    downloads_dir = Path.home() / "Downloads"
    try:
        return generate_pdf_report(
            out_path=downloads_dir / filename,
            run_number=run_number,
            query=query,
            report=report,
            assessment=assessment,
            guidance=guidance,
            volume=volume,
            timestamp=timestamp,
        )
    except OSError:
        fallback_dir = Path(__file__).resolve().parent / "reports"
        saved = generate_pdf_report(
            out_path=fallback_dir / filename,
            run_number=run_number,
            query=query,
            report=report,
            assessment=assessment,
            guidance=guidance,
            volume=volume,
            timestamp=timestamp,
        )
        print(f"   (Note: '{downloads_dir}' is not writable here; saved to '{saved}' instead.)")
        return saved


def export_report(session_history: List[Dict[str, Any]]) -> None:
    """Downloads the PDF (and optional Markdown) report for a run in session history."""
    item = _select_history_run(session_history, "Enter Run # to download PDF & Markdown report")
    if not item:
        return
    saved_pdf = item.get("pdf_path")
    if not saved_pdf or not Path(saved_pdf).exists():
        saved_pdf = download_pdf_report(
            filename=item["pdf_filename"],
            run_number=item["run"],
            query=item["full_query"],
            report=item["report"],
            assessment=item["assessment"],
            guidance=item["guidance"],
            volume=item["monthly_volume"],
            timestamp=item["timestamp"],
        )
        item["pdf_path"] = saved_pdf
    reports_dir = Path(__file__).resolve().parent / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    md_path = reports_dir / f"prompt_cost_report_run_{item['run']}.md"
    md_path.write_text(item["markdown_report"], encoding="utf-8")
    print(f"\n[PDF Report     : {saved_pdf}]")
    print(f"[Markdown Report: {md_path}]\n")


def _select_kestrel_task(tasks: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Displays Kestrel Robotics benchmark tasks and prompts the user to select one."""
    if not tasks:
        print(f"\nNo Kestrel Robotics benchmark tasks found under '{BENCHMARK_DIR}'.\n")
        return None

    print(f"\nLoaded Kestrel Robotics Benchmark v1.0 ({len(tasks)} tasks):")
    for idx, task in enumerate(tasks, 1):
        q_preview = textwrap.shorten(task["query"], width=58, placeholder="...")
        print(f"  [{idx}] {task['id']:<8} ({task['workload']:<10}) - {q_preview}")

    while True:
        try:
            raw = input(f"Select a Kestrel task (1-{len(tasks)} or task id, default: 1 / {tasks[0]['id']}): ").strip()
        except (EOFError, KeyboardInterrupt):
            return None
        if not raw:
            return tasks[0]
        if raw.isdigit():
            pos = int(raw) - 1
            if 0 <= pos < len(tasks):
                return tasks[pos]
        for task in tasks:
            if task["id"].lower() == raw.lower():
                return task
        print(f"Task '{raw}' not found. Enter 1-{len(tasks)} or a valid task id.")


def main():
    verifier = PromptCostVerifier()
    session_history: List[Dict[str, Any]] = []

    print("=" * 70)
    print("              INTERACTIVE PROMPT COST VERIFIER")
    print("=" * 70)
    print("Attributes tokens and exact costs across all prompt segments:")
    print("System, Instructions, Tools, Examples, Retrieved Context, History, and Query.")
    print(f"\nAvailable catalog models: {', '.join(PRICING_CATALOG.keys())}")

    while True:
        print("\n" + "-" * 70)
        print("OPTIONS: [R] Run Example | [h] History | [d] Detail | [e] Export (.pdf/.md) | [q] Quit")
        for key, eg in PRELOADED_EXAMPLES.items():
            print(f"  [{key}] {eg['name']} - {eg['description']}")
        print("-" * 70)

        try:
            choice = input("Select an option (default: 1): ").strip().lower() or "1"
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
        elif choice in ("e", "export"):
            export_report(session_history)
            continue
        elif choice in ("r", "run"):
            choice = "1"
        elif choice in ("k", "kestrel", "benchmark"):
            choice = "2"

        preloaded = PRELOADED_EXAMPLES.get(choice)
        if not preloaded:
            print("Invalid option. Please select [R], [1], [2], [h], [d], [e], or [q].")
            continue

        print(f"\n[Loaded Example: {preloaded['name']}]")
        model_input = preloaded["model"]
        volume = preloaded["monthly_requests"]

        if preloaded.get("kind") == "kestrel":
            task = _select_kestrel_task(_load_kestrel_tasks())
            if not task:
                continue

            seg = task["segments"]
            retrieved_docs = seg.get("retrieved") or []
            tools_list = seg.get("tools") or []
            history_data = seg.get("history") or []
            gold_idx = task.get("gold_doc")
            gold_title = (
                retrieved_docs[gold_idx]["title"]
                if isinstance(gold_idx, int) and 0 <= gold_idx < len(retrieved_docs)
                else "N/A"
            )
            print(
                f"\nSelected Task '{task['id']}' ({task['workload']}): "
                f"{len(retrieved_docs)} retrieved docs (gold_doc: {gold_title}), "
                f"{len(tools_list)} tools, {len(history_data) // 2} history turns."
            )

            try:
                print(f"\nDefault benchmark query: {task['query']}")
                query_in = input("Enter query to test (press Enter for default): ").strip()
                query = query_in if query_in else task["query"]
            except (EOFError, KeyboardInterrupt):
                print("\nAborted prompt input.")
                continue

            base_output_tokens = _KESTREL_DEFAULT_OUTPUT_TOKENS.get(task["workload"], 40)
            assessment = assess_kestrel_task(task, query, base_output_tokens)
            output_tokens = assessment["adjusted_output_tokens"]

            print("\nCalculating token attribution and costs...")
            report = verifier.calculate_cost(
                segments=seg,
                query=query,
                model=model_input,
                expected_output_tokens=output_tokens,
                monthly_requests=volume,
            )

            guidance = build_kestrel_guidance(
                verifier=verifier,
                model_input=model_input,
                task=task,
                query=query,
                base_output_tokens=base_output_tokens,
                volume=volume,
                current_report=report,
            )
        else:
            system = preloaded["system"]
            instructions = preloaded["instructions"]
            examples = preloaded["examples"]
            retrieved = preloaded["retrieved"]
            history_data = preloaded["history"]
            base_output_tokens = preloaded["expected_output_tokens"]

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
            scoped_retrieved, is_scoped = select_retrieved_kb(assessment["matched_products"], retrieved)
            segments = {
                "system": system,
                "instructions": instructions,
                "examples": examples,
                "retrieved": scoped_retrieved,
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
                full_kb=retrieved,
                is_scoped=is_scoped,
                query=query,
                base_output_tokens=base_output_tokens,
                volume=volume,
                current_report=report,
                assessment=assessment,
            )
        run_number = len(session_history) + 1
        now = datetime.now()
        timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
        file_ts = now.strftime("%Y%m%d_%H%M%S")
        pdf_filename = f"prompt_cost_report_run_{run_number}_{file_ts}.pdf"

        full_report = format_full_report(
            run_number=run_number,
            query=query,
            report=report,
            assessment=assessment,
            guidance=guidance,
            volume=volume,
            timestamp=timestamp,
        )
        markdown_report = format_markdown_report(
            run_number=run_number,
            query=query,
            report=report,
            assessment=assessment,
            guidance=guidance,
            volume=volume,
            timestamp=timestamp,
        )

        print(full_report)

        pdf_path: Optional[Path] = None
        try:
            dl_choice = input("\nDo you want to download the report? (y/n): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            dl_choice = "n"

        if dl_choice in ("y", "yes"):
            pdf_path = download_pdf_report(
                filename=pdf_filename,
                run_number=run_number,
                query=query,
                report=report,
                assessment=assessment,
                guidance=guidance,
                volume=volume,
                timestamp=timestamp,
            )
            print(f"[Downloaded PDF Report to: {pdf_path}]")

        # Save to session history
        run_record = {
            "run": run_number,
            "model": report.model,
            "total_tokens": report.total_prompt_tokens,
            "output_tokens": output_tokens,
            "cost_per_request": report.total_cost_per_request,
            "monthly_cost": report.monthly_projections.get("custom", report.monthly_projections.get("50k", 0.0)),
            "monthly_volume": volume,
            "query": (query[:40] + "...") if len(query) > 40 else query,
            "full_query": query,
            "segments_tokens": {k: v for k, v in report.tokens_by_segment.items() if v > 0},
            "report": report,
            "assessment": assessment,
            "guidance": guidance,
            "timestamp": timestamp,
            "full_report": full_report,
            "markdown_report": markdown_report,
            "pdf_filename": pdf_filename,
            "pdf_path": pdf_path,
        }
        session_history.append(run_record)

        print(f"\n[Saved to session history as Run #{run_record['run']}]")


if __name__ == "__main__":
    main()
