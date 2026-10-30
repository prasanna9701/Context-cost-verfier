"""Prompt Cost Verifier Extension API: exact token attribution, pricing models, and context cost calculation."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
import json

from .attribution import MODELS, Prompter
from .tasks import SEGMENTS, layout


@dataclass
class ModelPricing:
    """Pricing and latency characteristics for a model."""
    name: str
    input_cost_per_million: float    # USD per 1M input prompt tokens
    output_cost_per_million: float   # USD per 1M generated output tokens
    tokenizer_preset: str = "qwen2.5-7b"  # preset tokenizer to use for exact attribution
    prefill_ms_per_k_tokens: float = 12.0  # approximate prefill latency (ms / 1k tokens)
    decode_ms_per_token: float = 20.0      # approximate decode latency (ms / token)


# Predefined pricing for common models (as of standard 2025/2026 API & self-hosted rates)
PRICING_CATALOG: Dict[str, ModelPricing] = {
    # Open / Self-hosted (or API equivalent)
    "qwen2.5-7b": ModelPricing("qwen2.5-7b", input_cost_per_million=0.20, output_cost_per_million=0.20, tokenizer_preset="qwen2.5-7b", prefill_ms_per_k_tokens=10.0),
    "qwen2.5-0.5b": ModelPricing("qwen2.5-0.5b", input_cost_per_million=0.05, output_cost_per_million=0.05, tokenizer_preset="qwen2.5-0.5b", prefill_ms_per_k_tokens=3.0),
    "llama3.1-8b": ModelPricing("llama3.1-8b", input_cost_per_million=0.20, output_cost_per_million=0.20, tokenizer_preset="llama3.1-8b", prefill_ms_per_k_tokens=11.0),
    "qwen2.5-7b-selfhosted-t4": ModelPricing("qwen2.5-7b-selfhosted-t4", input_cost_per_million=0.05, output_cost_per_million=0.05, tokenizer_preset="qwen2.5-7b", prefill_ms_per_k_tokens=16.0),
    
    # Commercial APIs
    "gpt-4o": ModelPricing("gpt-4o", input_cost_per_million=2.50, output_cost_per_million=10.00, tokenizer_preset="qwen2.5-7b", prefill_ms_per_k_tokens=8.0),
    "gpt-4o-mini": ModelPricing("gpt-4o-mini", input_cost_per_million=0.15, output_cost_per_million=0.60, tokenizer_preset="qwen2.5-7b", prefill_ms_per_k_tokens=5.0),
    "claude-3-5-sonnet": ModelPricing("claude-3-5-sonnet", input_cost_per_million=3.00, output_cost_per_million=15.00, tokenizer_preset="llama3.1-8b", prefill_ms_per_k_tokens=9.0),
    "claude-3-5-haiku": ModelPricing("claude-3-5-haiku", input_cost_per_million=0.80, output_cost_per_million=4.00, tokenizer_preset="llama3.1-8b", prefill_ms_per_k_tokens=5.0),
    "deepseek-chat": ModelPricing("deepseek-chat", input_cost_per_million=0.14, output_cost_per_million=0.28, tokenizer_preset="qwen2.5-7b", prefill_ms_per_k_tokens=7.0),
}


@dataclass
class CostReport:
    """Comprehensive cost and token breakdown report for a prompt."""
    model: str
    tokens_by_segment: Dict[str, int]
    percentages_by_segment: Dict[str, float]
    total_prompt_tokens: int
    expected_output_tokens: int
    input_cost_per_request: float
    output_cost_per_request: float
    total_cost_per_request: float
    cost_by_segment: Dict[str, float]
    monthly_projections: Dict[str, float]
    estimated_prefill_ms: float
    savings_insights: List[str]
    reduction_simulations: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "total_prompt_tokens": self.total_prompt_tokens,
            "expected_output_tokens": self.expected_output_tokens,
            "input_cost_per_request_usd": round(self.input_cost_per_request, 6),
            "output_cost_per_request_usd": round(self.output_cost_per_request, 6),
            "total_cost_per_request_usd": round(self.total_cost_per_request, 6),
            "tokens_by_segment": self.tokens_by_segment,
            "percentages_by_segment": {k: round(v, 2) for k, v in self.percentages_by_segment.items()},
            "cost_by_segment_usd": {k: round(v, 6) for k, v in self.cost_by_segment.items()},
            "monthly_projections_usd": {k: round(v, 2) for k, v in self.monthly_projections.items()},
            "estimated_prefill_ms": round(self.estimated_prefill_ms, 2),
            "savings_insights": self.savings_insights,
            "reduction_simulations": self.reduction_simulations,
        }

    def summary(self) -> str:
        lines = [
            f"=== Context Cost Report: {self.model} ===",
            f"Total Prompt Tokens : {self.total_prompt_tokens:,}",
            f"Expected Output     : {self.expected_output_tokens:,} tokens",
            f"Cost per Single Call: ${self.total_cost_per_request:.6f} USD (Input: ${self.input_cost_per_request:.6f}, Output: ${self.output_cost_per_request:.6f})",
            f"Est. Prefill Latency: {self.estimated_prefill_ms:.1f} ms",
            "",
            "Segment Breakdown:",
            f"  {'Segment':<15} {'Tokens':>8} {'Share %':>10} {'Cost / Req':>14}",
            "  " + "-" * 50,
        ]
        for seg, count in self.tokens_by_segment.items():
            if count > 0:
                pct = self.percentages_by_segment.get(seg, 0.0)
                cost = self.cost_by_segment.get(seg, 0.0)
                lines.append(f"  {seg:<15} {count:>8} {pct:>9.1f}% ${cost:>13.6f}")

        if self.reduction_simulations:
            lines.extend([
                "",
                "Cost Reduction Scenarios (Potential Savings):",
                f"  {'Action':<42} {'Tokens Saved':>14} {'New Cost / Call':>18} {'Monthly Savings (50k calls)':>28}",
                "  " + "-" * 105,
            ])
            for sim in self.reduction_simulations:
                lines.append(
                    f"  {sim['action']:<42} "
                    f"{sim['tokens_saved']:>10,} tok "
                    f"${sim['new_cost_per_request']:>16.6f} "
                    f"${sim['monthly_savings']:>13.2f} / mo (-{sim['percent_saved']:.1f}%)"
                )

        lines.extend([
            "",
            "Monthly Volume Projections:",
            f"  10k requests / mo  : ${self.monthly_projections.get('10k', 0):>10.2f} USD",
            f"  50k requests / mo  : ${self.monthly_projections.get('50k', 0):>10.2f} USD",
            f"  100k requests / mo : ${self.monthly_projections.get('100k', 0):>10.2f} USD",
            f"  1M requests / mo   : ${self.monthly_projections.get('1M', 0):>10.2f} USD",
            "",
            "Optimization Insights:",
        ])
        for insight in self.savings_insights:
            lines.append(f"  * {insight}")
        return "\n".join(lines)


class PromptCostVerifier:
    """Extension client to calculate exact prompt token costs, segment attribution, and savings."""

    def __init__(self, default_model: str = "qwen2.5-7b"):
        self.default_model = default_model
        self._prompters: Dict[str, Prompter] = {}

    def _get_prompter(self, preset_or_hf: str) -> Prompter:
        if preset_or_hf not in self._prompters:
            p = Prompter.for_model(preset_or_hf)
            if p is None:
                p = Prompter.for_model("qwen2.5-0.5b")
            self._prompters[preset_or_hf] = p
        return self._prompters[preset_or_hf]

    def _normalize_segments(self, seg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Ensures all standard segment keys exist and have proper types."""
        raw = seg or {}
        normalized = {}
        for k in ("system", "instructions", "examples"):
            val = raw.get(k) or ""
            normalized[k] = str(val) if val else ""

        # Normalize retrieved context (accepts string, list of strings, or list of dicts)
        retrieved = raw.get("retrieved")
        if isinstance(retrieved, str) and retrieved.strip():
            normalized["retrieved"] = [{"title": "Context", "text": retrieved.strip()}]
        elif isinstance(retrieved, list):
            docs = []
            for item in retrieved:
                if isinstance(item, str) and item.strip():
                    docs.append({"title": f"Doc {len(docs)+1}", "text": item.strip()})
                elif isinstance(item, dict) and item.get("text"):
                    docs.append({"title": str(item.get("title", f"Doc {len(docs)+1}")), "text": str(item["text"])})
            normalized["retrieved"] = docs
        else:
            normalized["retrieved"] = []

        # Normalize history
        history = raw.get("history")
        if isinstance(history, list):
            hist = []
            for m in history:
                if isinstance(m, dict) and "role" in m and "content" in m:
                    hist.append({"role": m["role"], "content": str(m["content"])})
            normalized["history"] = hist
        elif isinstance(history, str) and history.strip():
            stripped = history.strip()
            # Try parsing as JSON array or object
            parsed_json = None
            if (stripped.startswith("[") and stripped.endswith("]")) or (stripped.startswith("{") and stripped.endswith("}")):
                try:
                    parsed_json = json.loads(stripped)
                except Exception:
                    pass
            if isinstance(parsed_json, list):
                normalized["history"] = [
                    {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
                    for m in parsed_json if isinstance(m, dict) and "content" in m
                ]
            elif isinstance(parsed_json, dict) and "role" in parsed_json and "content" in parsed_json:
                normalized["history"] = [{"role": str(parsed_json["role"]), "content": str(parsed_json["content"])}]
            else:
                # Parse delimited lines or dialogue turns
                lines = [l.strip() for l in stripped.replace("\\n", "\n").split("\n") if l.strip()]
                if len(lines) == 1 and "|" in lines[0]:
                    lines = [p.strip() for p in lines[0].split("|") if p.strip()]
                hist = []
                for line in lines:
                    lower = line.lower()
                    if lower.startswith(("user:", "human:", "u:")):
                        hist.append({"role": "user", "content": line.split(":", 1)[1].strip()})
                    elif lower.startswith(("assistant:", "ai:", "bot:", "a:")):
                        hist.append({"role": "assistant", "content": line.split(":", 1)[1].strip()})
                    else:
                        role = "assistant" if hist and hist[-1]["role"] == "user" else "user"
                        hist.append({"role": role, "content": line})
                normalized["history"] = hist
        else:
            normalized["history"] = []

        # Normalize tools
        tools = raw.get("tools")
        if isinstance(tools, list):
            normalized["tools"] = tools
        else:
            normalized["tools"] = []

        return normalized

    def calculate_cost(
        self,
        segments: Optional[Dict[str, Any]] = None,
        query: str = "",
        model: Optional[str] = None,
        expected_output_tokens: int = 150,
        monthly_requests: int = 50_000,
        custom_pricing: Optional[ModelPricing] = None,
    ) -> CostReport:
        """
        Calculates exact per-segment token attribution, latency, request cost, and volume projections.
        """
        model_name = model or self.default_model
        pricing = custom_pricing or PRICING_CATALOG.get(model_name)
        if pricing is None:
            pricing = ModelPricing(model_name, input_cost_per_million=0.20, output_cost_per_million=0.20)

        # 1. Attribute tokens
        norm_seg = self._normalize_segments(segments)
        msgs, tools = layout(norm_seg, query)
        prompter = self._get_prompter(pricing.tokenizer_preset)
        raw_attribution = prompter.attribute(msgs, tools)

        total_prompt_tokens = raw_attribution.get("total", 0)
        tokens_by_seg = {k: raw_attribution.get(k, 0) for k in (*SEGMENTS, "query", "template")}

        # 2. Segment percentages
        percentages = {}
        for k, count in tokens_by_seg.items():
            percentages[k] = (count / total_prompt_tokens * 100.0) if total_prompt_tokens > 0 else 0.0

        # 3. Cost calculation
        input_cost_rate = pricing.input_cost_per_million / 1_000_000.0
        output_cost_rate = pricing.output_cost_per_million / 1_000_000.0

        input_cost_per_request = total_prompt_tokens * input_cost_rate
        output_cost_per_request = expected_output_tokens * output_cost_rate
        total_cost_per_request = input_cost_per_request + output_cost_per_request

        cost_by_segment = {k: count * input_cost_rate for k, count in tokens_by_seg.items()}

        # 4. Monthly projections
        monthly_projections = {
            "10k": (total_cost_per_request * 10_000),
            "50k": (total_cost_per_request * 50_000),
            "100k": (total_cost_per_request * 100_000),
            "1M": (total_cost_per_request * 1_000_000),
            "custom": (total_cost_per_request * monthly_requests),
        }

        # 5. Latency estimation
        prefill_ms = (total_prompt_tokens / 1000.0) * pricing.prefill_ms_per_k_tokens

        # 6. Optimization insights
        insights = []
        retrieved_tokens = tokens_by_seg.get("retrieved", 0)
        retrieved_share = percentages.get("retrieved", 0.0)
        if retrieved_share >= 40.0:
            half_savings_mo = (retrieved_tokens * 0.5 * input_cost_rate) * monthly_requests
            insights.append(
                f"Retrieved context accounts for {retrieved_share:.1f}% of prompt tokens ({retrieved_tokens:,} tokens). "
                f"Compressing or pruning retrieved docs by 50% would save ~${half_savings_mo:.2f}/mo at {monthly_requests:,} calls."
            )

        history_tokens = tokens_by_seg.get("history", 0)
        history_share = percentages.get("history", 0.0)
        if history_share >= 25.0:
            hist_savings_mo = (history_tokens * 0.5 * input_cost_rate) * monthly_requests
            insights.append(
                f"Chat history is consuming {history_share:.1f}% ({history_tokens:,} tokens). "
                f"Implementing a sliding window or summarizer could save ~${hist_savings_mo:.2f}/mo."
            )

        instructions_tokens = tokens_by_seg.get("instructions", 0)
        if instructions_tokens > 500:
            insights.append(
                f"System instructions are large ({instructions_tokens:,} tokens). Consider moving static examples to prompt caching if available."
            )

        if not insights:
            insights.append("Prompt is well-balanced across segments. No single context source dominates disproportionately.")

        # 7. Reduction simulations: exact savings if retrieved, examples, history, or output are cut
        reduction_sims: List[Dict[str, Any]] = []
        vol = monthly_requests

        ret_tok = tokens_by_seg.get("retrieved", 0)
        if ret_tok > 0:
            saved_50 = max(1, int(ret_tok * 0.5))
            saved_cost_50 = saved_50 * input_cost_rate
            new_cost_50 = max(0.0, total_cost_per_request - saved_cost_50)
            pct_50 = (saved_cost_50 / total_cost_per_request * 100.0) if total_cost_per_request > 0 else 0.0
            reduction_sims.append({
                "action": "Cut retrieved context by 50%",
                "tokens_saved": saved_50,
                "new_cost_per_request": new_cost_50,
                "monthly_savings": saved_cost_50 * vol,
                "percent_saved": pct_50,
            })

            saved_cost_100 = ret_tok * input_cost_rate
            new_cost_100 = max(0.0, total_cost_per_request - saved_cost_100)
            pct_100 = (saved_cost_100 / total_cost_per_request * 100.0) if total_cost_per_request > 0 else 0.0
            reduction_sims.append({
                "action": "Drop all retrieved context",
                "tokens_saved": ret_tok,
                "new_cost_per_request": new_cost_100,
                "monthly_savings": saved_cost_100 * vol,
                "percent_saved": pct_100,
            })

        ex_tok = tokens_by_seg.get("examples", 0)
        if ex_tok > 0:
            saved_ex = max(1, int(ex_tok * 0.5))
            saved_cost_ex = saved_ex * input_cost_rate
            new_cost_ex = max(0.0, total_cost_per_request - saved_cost_ex)
            pct_ex = (saved_cost_ex / total_cost_per_request * 100.0) if total_cost_per_request > 0 else 0.0
            reduction_sims.append({
                "action": "Cut few-shot examples by 50%",
                "tokens_saved": saved_ex,
                "new_cost_per_request": new_cost_ex,
                "monthly_savings": saved_cost_ex * vol,
                "percent_saved": pct_ex,
            })

        hist_tok = tokens_by_seg.get("history", 0)
        if hist_tok > 0:
            saved_hist = max(1, int(hist_tok * 0.5))
            saved_cost_hist = saved_hist * input_cost_rate
            new_cost_hist = max(0.0, total_cost_per_request - saved_cost_hist)
            pct_hist = (saved_cost_hist / total_cost_per_request * 100.0) if total_cost_per_request > 0 else 0.0
            reduction_sims.append({
                "action": "Cut chat history by 50% (sliding window)",
                "tokens_saved": saved_hist,
                "new_cost_per_request": new_cost_hist,
                "monthly_savings": saved_cost_hist * vol,
                "percent_saved": pct_hist,
            })

        if expected_output_tokens >= 20:
            saved_out = max(1, int(expected_output_tokens * 0.5))
            saved_cost_out = saved_out * output_cost_rate
            new_cost_out = max(0.0, total_cost_per_request - saved_cost_out)
            pct_out = (saved_cost_out / total_cost_per_request * 100.0) if total_cost_per_request > 0 else 0.0
            reduction_sims.append({
                "action": f"Cut output length by 50% (to {expected_output_tokens - saved_out} tok)",
                "tokens_saved": saved_out,
                "new_cost_per_request": new_cost_out,
                "monthly_savings": saved_cost_out * vol,
                "percent_saved": pct_out,
            })

        if ret_tok > 0 and expected_output_tokens >= 20:
            comb_saved_tok = int(ret_tok * 0.5) + int(expected_output_tokens * 0.5)
            comb_saved_cost = (int(ret_tok * 0.5) * input_cost_rate) + (int(expected_output_tokens * 0.5) * output_cost_rate)
            comb_new_cost = max(0.0, total_cost_per_request - comb_saved_cost)
            comb_pct = (comb_saved_cost / total_cost_per_request * 100.0) if total_cost_per_request > 0 else 0.0
            reduction_sims.append({
                "action": "Combined: 50% retrieved + 50% output",
                "tokens_saved": comb_saved_tok,
                "new_cost_per_request": comb_new_cost,
                "monthly_savings": comb_saved_cost * vol,
                "percent_saved": comb_pct,
            })

        return CostReport(
            model=model_name,
            tokens_by_segment=tokens_by_seg,
            percentages_by_segment=percentages,
            total_prompt_tokens=total_prompt_tokens,
            expected_output_tokens=expected_output_tokens,
            input_cost_per_request=input_cost_per_request,
            output_cost_per_request=output_cost_per_request,
            total_cost_per_request=total_cost_per_request,
            cost_by_segment=cost_by_segment,
            monthly_projections=monthly_projections,
            estimated_prefill_ms=prefill_ms,
            savings_insights=insights,
            reduction_simulations=reduction_sims,
        )

    def calculate_cost_from_messages(
        self,
        messages: List[Dict[str, str]],
        query: Optional[str] = None,
        model: Optional[str] = None,
        expected_output_tokens: int = 150,
        monthly_requests: int = 50_000,
    ) -> CostReport:
        """Helper to calculate cost when given standard chat completion messages."""
        system_text = ""
        history = []
        last_user_query = query

        for i, m in enumerate(messages):
            role = m.get("role", "")
            content = m.get("content", "")
            if role == "system":
                system_text += ("\n\n" + content if system_text else content)
            elif role in ("user", "assistant"):
                if i == len(messages) - 1 and role == "user" and not last_user_query:
                    last_user_query = content
                else:
                    history.append({"role": role, "content": content})

        segments = {
            "system": system_text,
            "instructions": "",
            "retrieved": [],
            "history": history,
            "examples": "",
            "tools": [],
        }
        return self.calculate_cost(
            segments=segments,
            query=last_user_query or "",
            model=model,
            expected_output_tokens=expected_output_tokens,
            monthly_requests=monthly_requests,
        )

    def compare_models(
        self,
        segments: Optional[Dict[str, Any]] = None,
        query: str = "",
        models: Optional[List[str]] = None,
        expected_output_tokens: int = 150,
        monthly_requests: int = 50_000,
    ) -> List[CostReport]:
        """Compares prompt cost across multiple models side-by-side."""
        model_list = models or ["qwen2.5-7b", "gpt-4o-mini", "gpt-4o", "claude-3-5-sonnet", "deepseek-chat"]
        return [
            self.calculate_cost(
                segments=segments,
                query=query,
                model=m,
                expected_output_tokens=expected_output_tokens,
                monthly_requests=monthly_requests,
            )
            for m in model_list
        ]


def calculate_prompt_cost(
    segments: Optional[Dict[str, Any]] = None,
    query: str = "",
    model: str = "qwen2.5-7b",
    expected_output_tokens: int = 150,
    monthly_requests: int = 50_000,
) -> CostReport:
    """Convenience functional interface to verify and calculate prompt cost."""
    verifier = PromptCostVerifier(default_model=model)
    return verifier.calculate_cost(
        segments=segments,
        query=query,
        model=model,
        expected_output_tokens=expected_output_tokens,
        monthly_requests=monthly_requests,
    )
