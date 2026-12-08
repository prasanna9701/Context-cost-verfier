from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
import json

from .attribution import MODELS, Prompter
from .tasks import SEGMENTS, layout, to_messages


def normalize_endpoint(endpoint: str) -> str:
    """Normalizes a base URL so it always ends with '/v1'."""
    clean = endpoint.strip().rstrip("/")
    if not clean.endswith("/v1"):
        clean = f"{clean}/v1"
    return clean


def probe_live_endpoint(endpoint: str, api_key: Optional[str] = None, timeout: float = 10.0) -> Dict[str, Any]:
    """Checks an OpenAI-compatible / vLLM endpoint and returns served model IDs and version."""
    import httpx
    from .runner import _server_version

    base = normalize_endpoint(endpoint)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        with httpx.Client(timeout=httpx.Timeout(timeout, connect=min(timeout, 10.0))) as client:
            resp = client.get(f"{base}/models", headers=headers)
            resp.raise_for_status()
            payload = resp.json()
            models = [m["id"] for m in payload.get("data", []) if isinstance(m, dict) and "id" in m]
            version = _server_version(client, base)
        return {"ok": True, "endpoint": base, "models": models, "version": version}
    except Exception as exc:
        return {"ok": False, "endpoint": base, "models": [], "version": None, "error": f"{type(exc).__name__}: {exc}"}


def _gpu_key_from_nvml_name(gpu_name: Optional[str]) -> Optional[str]:
    """Maps a hardware GPU name reported by NVML to a GPU_CATALOG key."""
    if not gpu_name:
        return None
    low = gpu_name.lower()
    for key in ("h100", "a100", "a10g", "l4", "t4"):
        if key in low:
            return key
    return None


@dataclass
class GpuProfile:
    """Hardware and hourly pricing characteristics for GPU compute cost estimation."""
    key: str
    name: str
    hourly_cost_usd: float          # On-demand cloud GPU rate (USD / GPU-hour)
    avg_power_watts: float          # Typical inference power draw (W) for energy estimation
    speed_multiplier: float = 1.0   # Latency multiplier relative to baseline T4 timing


GPU_CATALOG: Dict[str, GpuProfile] = {
    "t4": GpuProfile("t4", "NVIDIA T4 16GB", hourly_cost_usd=0.35, avg_power_watts=55.0, speed_multiplier=1.0),
    "l4": GpuProfile("l4", "NVIDIA L4 24GB", hourly_cost_usd=0.80, avg_power_watts=60.0, speed_multiplier=0.55),
    "a10g": GpuProfile("a10g", "NVIDIA A10G 24GB", hourly_cost_usd=1.00, avg_power_watts=120.0, speed_multiplier=0.50),
    "a100": GpuProfile("a100", "NVIDIA A100 80GB", hourly_cost_usd=2.50, avg_power_watts=250.0, speed_multiplier=0.25),
    "h100": GpuProfile("h100", "NVIDIA H100 80GB", hourly_cost_usd=3.50, avg_power_watts=450.0, speed_multiplier=0.15),
}


@dataclass
class ModelPricing:
    """Pricing and latency characteristics for a model."""
    name: str
    input_cost_per_million: float    # USD per 1M input prompt tokens
    output_cost_per_million: float   # USD per 1M generated output tokens
    tokenizer_preset: str = "qwen2.5-7b"  # preset tokenizer to use for exact attribution
    prefill_ms_per_k_tokens: float = 12.0  # approximate prefill latency (ms / 1k tokens)
    decode_ms_per_token: float = 20.0      # approximate decode latency (ms / token)
    default_gpu: str = "t4"                # default GPU profile key from GPU_CATALOG


# Predefined pricing for common models (as of standard 2025/2026 API & self-hosted rates)
PRICING_CATALOG: Dict[str, ModelPricing] = {
    # Open / Self-hosted (or API equivalent)
    "qwen2.5-7b": ModelPricing("qwen2.5-7b", input_cost_per_million=0.20, output_cost_per_million=0.20, tokenizer_preset="qwen2.5-7b", prefill_ms_per_k_tokens=10.0, decode_ms_per_token=20.0, default_gpu="t4"),
    "qwen2.5-0.5b": ModelPricing("qwen2.5-0.5b", input_cost_per_million=0.05, output_cost_per_million=0.05, tokenizer_preset="qwen2.5-0.5b", prefill_ms_per_k_tokens=3.0, decode_ms_per_token=8.0, default_gpu="t4"),
    "llama3.1-8b": ModelPricing("llama3.1-8b", input_cost_per_million=0.20, output_cost_per_million=0.20, tokenizer_preset="llama3.1-8b", prefill_ms_per_k_tokens=11.0, decode_ms_per_token=22.0, default_gpu="t4"),
    "qwen2.5-7b-selfhosted-t4": ModelPricing("qwen2.5-7b-selfhosted-t4", input_cost_per_million=0.05, output_cost_per_million=0.05, tokenizer_preset="qwen2.5-7b", prefill_ms_per_k_tokens=16.0, decode_ms_per_token=20.0, default_gpu="t4"),
    
    # Commercial APIs
    "gpt-4o": ModelPricing("gpt-4o", input_cost_per_million=2.50, output_cost_per_million=10.00, tokenizer_preset="qwen2.5-7b", prefill_ms_per_k_tokens=8.0, decode_ms_per_token=14.0, default_gpu="h100"),
    "gpt-4o-mini": ModelPricing("gpt-4o-mini", input_cost_per_million=0.15, output_cost_per_million=0.60, tokenizer_preset="qwen2.5-7b", prefill_ms_per_k_tokens=5.0, decode_ms_per_token=9.0, default_gpu="h100"),
    "claude-3-5-sonnet": ModelPricing("claude-3-5-sonnet", input_cost_per_million=3.00, output_cost_per_million=15.00, tokenizer_preset="llama3.1-8b", prefill_ms_per_k_tokens=9.0, decode_ms_per_token=15.0, default_gpu="h100"),
    "claude-3-5-haiku": ModelPricing("claude-3-5-haiku", input_cost_per_million=0.80, output_cost_per_million=4.00, tokenizer_preset="llama3.1-8b", prefill_ms_per_k_tokens=5.0, decode_ms_per_token=8.0, default_gpu="h100"),
    "deepseek-chat": ModelPricing("deepseek-chat", input_cost_per_million=0.14, output_cost_per_million=0.28, tokenizer_preset="qwen2.5-7b", prefill_ms_per_k_tokens=7.0, decode_ms_per_token=14.0, default_gpu="h100"),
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
    gpu_key: str = "t4"
    gpu_type: str = "NVIDIA T4 16GB"
    gpu_hourly_cost_usd: float = 0.35
    estimated_decode_ms: float = 0.0
    estimated_gpu_seconds: float = 0.0
    estimated_energy_j: float = 0.0
    gpu_input_cost_per_request: float = 0.0
    gpu_output_cost_per_request: float = 0.0
    gpu_cost_per_request: float = 0.0
    gpu_ms_by_segment: Dict[str, float] = field(default_factory=dict)
    gpu_cost_by_segment: Dict[str, float] = field(default_factory=dict)
    monthly_gpu_hours: Dict[str, float] = field(default_factory=dict)
    monthly_gpu_cost_projections: Dict[str, float] = field(default_factory=dict)
    gpu_cost_comparison: List[Dict[str, Any]] = field(default_factory=list)
    measurement_mode: str = "estimated"
    live_metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "measurement_mode": self.measurement_mode,
            "gpu_key": self.gpu_key,
            "gpu_type": self.gpu_type,
            "gpu_hourly_cost_usd": round(self.gpu_hourly_cost_usd, 4),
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
            "estimated_decode_ms": round(self.estimated_decode_ms, 2),
            "estimated_gpu_seconds": round(self.estimated_gpu_seconds, 4),
            "estimated_energy_j": round(self.estimated_energy_j, 2),
            "gpu_input_cost_per_request_usd": round(self.gpu_input_cost_per_request, 8),
            "gpu_output_cost_per_request_usd": round(self.gpu_output_cost_per_request, 6),
            "gpu_cost_per_request_usd": round(self.gpu_cost_per_request, 6),
            "gpu_ms_by_segment": {k: round(v, 3) for k, v in self.gpu_ms_by_segment.items()},
            "gpu_cost_by_segment_usd": {k: round(v, 8) for k, v in self.gpu_cost_by_segment.items()},
            "monthly_gpu_hours": {k: round(v, 3) for k, v in self.monthly_gpu_hours.items()},
            "monthly_gpu_cost_projections_usd": {k: round(v, 2) for k, v in self.monthly_gpu_cost_projections.items()},
            "gpu_cost_comparison": self.gpu_cost_comparison,
            "live_metrics": self.live_metrics,
            "savings_insights": self.savings_insights,
            "reduction_simulations": self.reduction_simulations,
        }

    def summary(self, include_simulations: bool = True) -> str:
        mode_tag = "LIVE GPU" if self.measurement_mode == "live" else "ESTIMATED"
        time_lbl = "Meas. GPU Time" if self.measurement_mode == "live" else "Est. GPU Time"
        cost_lbl = "Meas. GPU Cost" if self.measurement_mode == "live" else "Est. GPU Cost / Call"
        lines = [
            f"=== Context Cost Report: {self.model} [{mode_tag}] ===",
            f"GPU Hardware        : {self.gpu_type} (${self.gpu_hourly_cost_usd:.2f}/hr)",
            f"Total Prompt Tokens : {self.total_prompt_tokens:,}",
            f"Expected Output     : {self.expected_output_tokens:,} tokens",
            f"API Cost / Call     : ${self.total_cost_per_request:.6f} USD (Input: ${self.input_cost_per_request:.6f}, Output: ${self.output_cost_per_request:.6f})",
            f"{time_lbl:<20}: {self.estimated_gpu_seconds:.4f} s (Prefill: {self.estimated_prefill_ms:.1f} ms + Decode: {self.estimated_decode_ms:.1f} ms) | Energy: {self.estimated_energy_j:.1f} J",
            f"{cost_lbl:<20}: ${self.gpu_cost_per_request:.6f} USD (Prefill: ${self.gpu_input_cost_per_request:.7f}, Decode: ${self.gpu_output_cost_per_request:.6f})",
            "",
            "Segment Breakdown:",
            f"  {'Segment':<15} {'Tokens':>8} {'Share %':>10} {'API $/Req':>14} {'GPU ms':>10} {'GPU $/Req':>14}",
            "  " + "-" * 76,
        ]
        for seg, count in self.tokens_by_segment.items():
            if count > 0:
                pct = self.percentages_by_segment.get(seg, 0.0)
                cost = self.cost_by_segment.get(seg, 0.0)
                gms = self.gpu_ms_by_segment.get(seg, 0.0)
                gcost = self.gpu_cost_by_segment.get(seg, 0.0)
                lines.append(f"  {seg:<15} {count:>8} {pct:>9.1f}% ${cost:>13.6f} {gms:>9.2f} ${gcost:>13.7f}")

        if include_simulations and self.reduction_simulations:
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
            f"  10k requests / mo  : API ${self.monthly_projections.get('10k', 0):>9.2f} | GPU ${self.monthly_gpu_cost_projections.get('10k', 0):>9.2f} ({self.monthly_gpu_hours.get('10k', 0):>7.2f} GPU-hrs)",
            f"  50k requests / mo  : API ${self.monthly_projections.get('50k', 0):>9.2f} | GPU ${self.monthly_gpu_cost_projections.get('50k', 0):>9.2f} ({self.monthly_gpu_hours.get('50k', 0):>7.2f} GPU-hrs)",
            f"  100k requests / mo : API ${self.monthly_projections.get('100k', 0):>9.2f} | GPU ${self.monthly_gpu_cost_projections.get('100k', 0):>9.2f} ({self.monthly_gpu_hours.get('100k', 0):>7.2f} GPU-hrs)",
            f"  1M requests / mo   : API ${self.monthly_projections.get('1M', 0):>9.2f} | GPU ${self.monthly_gpu_cost_projections.get('1M', 0):>9.2f} ({self.monthly_gpu_hours.get('1M', 0):>7.2f} GPU-hrs)",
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

    def _resolve_gpu_profile(self, pricing: ModelPricing, gpu: Optional[str], custom_gpu: Optional[GpuProfile]) -> Tuple[GpuProfile, float]:
        """Resolves GPU hardware profile and relative latency scaling factor."""
        base_gpu = GPU_CATALOG.get(pricing.default_gpu, GPU_CATALOG["t4"])
        if custom_gpu is not None:
            profile = custom_gpu
        elif gpu and gpu.lower() in GPU_CATALOG:
            profile = GPU_CATALOG[gpu.lower()]
        else:
            profile = base_gpu
        scale = profile.speed_multiplier / base_gpu.speed_multiplier if base_gpu.speed_multiplier > 0 else 1.0
        return profile, scale

    def _compute_gpu_metrics(
        self,
        pricing: ModelPricing,
        gpu_profile: GpuProfile,
        scale: float,
        total_prompt_tokens: int,
        expected_output_tokens: int,
        tokens_by_seg: Dict[str, int],
        monthly_requests: int,
        prefill_ms_override: Optional[float] = None,
        decode_ms_override: Optional[float] = None,
        energy_j_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Computes GPU prefill/decode latency, gpu_seconds, energy, and dollar costs."""
        prefill_ms = (
            float(prefill_ms_override)
            if prefill_ms_override is not None
            else (total_prompt_tokens / 1000.0) * pricing.prefill_ms_per_k_tokens * scale
        )
        decode_ms = (
            float(decode_ms_override)
            if decode_ms_override is not None
            else expected_output_tokens * pricing.decode_ms_per_token * scale
        )
        gpu_seconds = (prefill_ms + decode_ms) / 1000.0
        energy_j = float(energy_j_override) if energy_j_override is not None else gpu_seconds * gpu_profile.avg_power_watts

        gpu_rate_per_sec = gpu_profile.hourly_cost_usd / 3600.0
        gpu_input_cost = (prefill_ms / 1000.0) * gpu_rate_per_sec
        gpu_output_cost = (decode_ms / 1000.0) * gpu_rate_per_sec
        gpu_cost = gpu_input_cost + gpu_output_cost

        if prefill_ms_override is not None and total_prompt_tokens > 0:
            seg_ms = {k: (count / total_prompt_tokens) * prefill_ms for k, count in tokens_by_seg.items()}
        else:
            seg_ms = {
                k: (count / 1000.0) * pricing.prefill_ms_per_k_tokens * scale
                for k, count in tokens_by_seg.items()
            }
        seg_cost = {k: (ms / 1000.0) * gpu_rate_per_sec for k, ms in seg_ms.items()}

        volumes = {
            "10k": 10_000,
            "50k": 50_000,
            "100k": 100_000,
            "1M": 1_000_000,
            "custom": monthly_requests,
        }
        monthly_gpu_hours = {k: (gpu_seconds * vol) / 3600.0 for k, vol in volumes.items()}
        monthly_gpu_cost = {k: gpu_cost * vol for k, vol in volumes.items()}

        return {
            "prefill_ms": prefill_ms,
            "decode_ms": decode_ms,
            "gpu_seconds": gpu_seconds,
            "energy_j": energy_j,
            "gpu_input_cost": gpu_input_cost,
            "gpu_output_cost": gpu_output_cost,
            "gpu_cost": gpu_cost,
            "gpu_ms_by_segment": seg_ms,
            "gpu_cost_by_segment": seg_cost,
            "monthly_gpu_hours": monthly_gpu_hours,
            "monthly_gpu_cost": monthly_gpu_cost,
        }

    def _build_cost_report(
        self,
        model_name: str,
        pricing: ModelPricing,
        gpu_profile: GpuProfile,
        gpu_scale: float,
        total_prompt_tokens: int,
        tokens_by_seg: Dict[str, int],
        expected_output_tokens: int,
        monthly_requests: int,
        prefill_ms_override: Optional[float] = None,
        decode_ms_override: Optional[float] = None,
        energy_j_override: Optional[float] = None,
        measurement_mode: str = "estimated",
        live_metrics: Optional[Dict[str, Any]] = None,
    ) -> CostReport:
        """Builds a CostReport from attributed segment tokens and either estimated or live GPU timings."""
        percentages = {
            k: (count / total_prompt_tokens * 100.0) if total_prompt_tokens > 0 else 0.0
            for k, count in tokens_by_seg.items()
        }

        input_cost_rate = pricing.input_cost_per_million / 1_000_000.0
        output_cost_rate = pricing.output_cost_per_million / 1_000_000.0

        input_cost_per_request = total_prompt_tokens * input_cost_rate
        output_cost_per_request = expected_output_tokens * output_cost_rate
        total_cost_per_request = input_cost_per_request + output_cost_per_request
        cost_by_segment = {k: count * input_cost_rate for k, count in tokens_by_seg.items()}

        monthly_projections = {
            "10k": (total_cost_per_request * 10_000),
            "50k": (total_cost_per_request * 50_000),
            "100k": (total_cost_per_request * 100_000),
            "1M": (total_cost_per_request * 1_000_000),
            "custom": (total_cost_per_request * monthly_requests),
        }

        gpu_metrics = self._compute_gpu_metrics(
            pricing=pricing,
            gpu_profile=gpu_profile,
            scale=gpu_scale,
            total_prompt_tokens=total_prompt_tokens,
            expected_output_tokens=expected_output_tokens,
            tokens_by_seg=tokens_by_seg,
            monthly_requests=monthly_requests,
            prefill_ms_override=prefill_ms_override,
            decode_ms_override=decode_ms_override,
            energy_j_override=energy_j_override,
        )
        prefill_ms = gpu_metrics["prefill_ms"]

        gpu_comparison = []
        base_gpu = GPU_CATALOG.get(pricing.default_gpu, GPU_CATALOG["t4"])
        for g_key, g_prof in GPU_CATALOG.items():
            if measurement_mode == "live" and g_key == gpu_profile.key:
                gm = gpu_metrics
            elif measurement_mode == "live" and gpu_profile.speed_multiplier > 0:
                rel = g_prof.speed_multiplier / gpu_profile.speed_multiplier
                gm = self._compute_gpu_metrics(
                    pricing=pricing,
                    gpu_profile=g_prof,
                    scale=1.0,
                    total_prompt_tokens=total_prompt_tokens,
                    expected_output_tokens=expected_output_tokens,
                    tokens_by_seg=tokens_by_seg,
                    monthly_requests=monthly_requests,
                    prefill_ms_override=prefill_ms * rel,
                    decode_ms_override=gpu_metrics["decode_ms"] * rel,
                )
            else:
                g_scale = g_prof.speed_multiplier / base_gpu.speed_multiplier if base_gpu.speed_multiplier > 0 else 1.0
                gm = self._compute_gpu_metrics(
                    pricing=pricing,
                    gpu_profile=g_prof,
                    scale=g_scale,
                    total_prompt_tokens=total_prompt_tokens,
                    expected_output_tokens=expected_output_tokens,
                    tokens_by_seg=tokens_by_seg,
                    monthly_requests=monthly_requests,
                )
            gpu_comparison.append({
                "gpu_key": g_key,
                "gpu_type": g_prof.name,
                "hourly_cost_usd": g_prof.hourly_cost_usd,
                "prefill_ms": round(gm["prefill_ms"], 2),
                "decode_ms": round(gm["decode_ms"], 2),
                "gpu_seconds": round(gm["gpu_seconds"], 4),
                "energy_j": round(gm["energy_j"], 2),
                "gpu_cost_per_request_usd": round(gm["gpu_cost"], 6),
                "monthly_gpu_hours": round(gm["monthly_gpu_hours"]["custom"], 2),
                "monthly_gpu_cost_usd": round(gm["monthly_gpu_cost"]["custom"], 2),
                "is_measured": measurement_mode == "live" and g_key == gpu_profile.key,
            })

        insights = []
        if measurement_mode == "live" and live_metrics:
            src = "vLLM per-request metrics" if live_metrics.get("server_metrics") else "client stream timings"
            nvml_note = (
                f", NVML util={live_metrics['gpu_util_mean']}%, VRAM={live_metrics['gpu_mem_max_mb']} MB, energy={live_metrics['energy_j']} J"
                if live_metrics.get("energy_j") is not None
                else ""
            )
            insights.append(
                f"Live GPU run ({src}) on {gpu_profile.name}: {total_prompt_tokens} prompt tok -> "
                f"{expected_output_tokens} generated tok in {gpu_metrics['gpu_seconds']:.3f}s "
                f"(prefill {prefill_ms:.1f}ms, decode {gpu_metrics['decode_ms']:.1f}ms{nvml_note})."
            )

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

        decode_share = (gpu_metrics["decode_ms"] / (gpu_metrics["prefill_ms"] + gpu_metrics["decode_ms"]) * 100.0) if gpu_metrics["gpu_seconds"] > 0 else 0.0
        if decode_share >= 80.0 and expected_output_tokens > 0:
            insights.append(
                f"Decode dominates GPU compute ({decode_share:.1f}% of {gpu_metrics['gpu_seconds']:.3f}s on {gpu_profile.name}): "
                f"cutting output tokens or clarification turns saves far more GPU cost (${gpu_metrics['monthly_gpu_cost']['custom']:.2f}/mo per turn) than shrinking prefill alone."
            )

        if not insights:
            insights.append("Prompt is well-balanced across segments. No single context source dominates disproportionately.")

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
            gpu_key=gpu_profile.key,
            gpu_type=gpu_profile.name,
            gpu_hourly_cost_usd=gpu_profile.hourly_cost_usd,
            estimated_decode_ms=gpu_metrics["decode_ms"],
            estimated_gpu_seconds=gpu_metrics["gpu_seconds"],
            estimated_energy_j=gpu_metrics["energy_j"],
            gpu_input_cost_per_request=gpu_metrics["gpu_input_cost"],
            gpu_output_cost_per_request=gpu_metrics["gpu_output_cost"],
            gpu_cost_per_request=gpu_metrics["gpu_cost"],
            gpu_ms_by_segment=gpu_metrics["gpu_ms_by_segment"],
            gpu_cost_by_segment=gpu_metrics["gpu_cost_by_segment"],
            monthly_gpu_hours=gpu_metrics["monthly_gpu_hours"],
            monthly_gpu_cost_projections=gpu_metrics["monthly_gpu_cost"],
            gpu_cost_comparison=gpu_comparison,
            measurement_mode=measurement_mode,
            live_metrics=live_metrics or {},
        )

    def calculate_cost(
        self,
        segments: Optional[Dict[str, Any]] = None,
        query: str = "",
        model: Optional[str] = None,
        expected_output_tokens: int = 150,
        monthly_requests: int = 50_000,
        custom_pricing: Optional[ModelPricing] = None,
        gpu: Optional[str] = None,
        custom_gpu: Optional[GpuProfile] = None,
    ) -> CostReport:
        """
        Calculates exact per-segment token attribution, latency, API & GPU compute cost, and volume projections.
        """
        model_name = model or self.default_model
        pricing = custom_pricing or PRICING_CATALOG.get(model_name)
        if pricing is None:
            pricing = ModelPricing(model_name, input_cost_per_million=0.20, output_cost_per_million=0.20)

        gpu_profile, gpu_scale = self._resolve_gpu_profile(pricing, gpu, custom_gpu)

        norm_seg = self._normalize_segments(segments)
        msgs, tools = layout(norm_seg, query)
        prompter = self._get_prompter(pricing.tokenizer_preset)
        raw_attribution = prompter.attribute(msgs, tools)

        total_prompt_tokens = raw_attribution.get("total", 0)
        tokens_by_seg = {k: raw_attribution.get(k, 0) for k in (*SEGMENTS, "query", "template")}

        return self._build_cost_report(
            model_name=model_name,
            pricing=pricing,
            gpu_profile=gpu_profile,
            gpu_scale=gpu_scale,
            total_prompt_tokens=total_prompt_tokens,
            tokens_by_seg=tokens_by_seg,
            expected_output_tokens=expected_output_tokens,
            monthly_requests=monthly_requests,
            measurement_mode="estimated",
        )

    def calculate_live_cost(
        self,
        segments: Optional[Dict[str, Any]] = None,
        query: str = "",
        endpoint: str = "http://localhost:8000/v1",
        model: Optional[str] = None,
        served_model: Optional[str] = None,
        api_key: Optional[str] = None,
        max_tokens: int = 512,
        monthly_requests: int = 50_000,
        custom_pricing: Optional[ModelPricing] = None,
        gpu: Optional[str] = None,
        custom_gpu: Optional[GpuProfile] = None,
        gpu_index: int = 0,
        timeout: float = 180.0,
    ) -> CostReport:
        """
        Streams a real request against a live vLLM / OpenAI-compatible GPU endpoint (e.g. Kaggle T4)
        and builds a CostReport from the measured prefill/decode latency, tokens, and NVML telemetry.
        """
        import httpx
        from .runner import Gpu, NoGpu, _server_version, measure, stream_chat

        base_url = normalize_endpoint(endpoint)
        model_name = model or self.default_model
        pricing = custom_pricing or PRICING_CATALOG.get(model_name)
        if pricing is None:
            pricing = ModelPricing(model_name, input_cost_per_million=0.20, output_cost_per_million=0.20)

        norm_seg = self._normalize_segments(segments)
        msgs, tools = layout(norm_seg, query)
        prompter = self._get_prompter(pricing.tokenizer_preset)
        raw_attribution = prompter.attribute(msgs, tools)
        attributed_total = raw_attribution.get("total", 0)
        tokens_by_seg = {k: raw_attribution.get(k, 0) for k in (*SEGMENTS, "query", "template")}

        target_model = served_model or model_name
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        preset = MODELS.get(model_name, {})

        body: Dict[str, Any] = {
            "model": target_model,
            "messages": to_messages(msgs),
            "temperature": 0,
            "seed": 0,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            body["tools"] = tools
        if preset.get("template_kwargs"):
            body["chat_template_kwargs"] = preset["template_kwargs"]

        gpu_sampler: Any = NoGpu()
        if gpu_index >= 0 and httpx.URL(base_url).host in ("localhost", "127.0.0.1", "0.0.0.0"):
            try:
                gpu_sampler = Gpu(gpu_index)
            except Exception:
                gpu_sampler = NoGpu()

        with httpx.Client(timeout=httpx.Timeout(timeout, connect=15.0)) as client:
            if not served_model:
                try:
                    served = [m["id"] for m in client.get(f"{base_url}/models", headers=headers).json().get("data", [])]
                    if served and target_model not in served:
                        body["model"] = served[0]
                        target_model = served[0]
                except Exception:
                    pass
            server_ver = _server_version(client, base_url)
            with gpu_sampler:
                res = stream_chat(client, f"{base_url}/chat/completions", body, headers)

        measured = measure(res, gpu_sampler.stats)
        detected_gpu_key = _gpu_key_from_nvml_name(gpu_sampler.name) if gpu is None else gpu
        gpu_profile, gpu_scale = self._resolve_gpu_profile(pricing, detected_gpu_key, custom_gpu)

        prompt_tok = measured.get("prefill_tokens") or attributed_total
        decode_tok = measured.get("decode_tokens") or 0
        prefill_ms = measured.get("prefill_ms")
        decode_ms = measured.get("decode_ms")
        if prefill_ms is None:
            prefill_ms = (prompt_tok / 1000.0) * pricing.prefill_ms_per_k_tokens * gpu_scale
        if decode_ms is None:
            decode_ms = max(0.0, (measured.get("client_e2e_ms") or 0.0) - prefill_ms)

        live_info = {
            "endpoint": base_url,
            "served_model": target_model,
            "server_version": server_ver,
            "nvml_gpu_name": gpu_sampler.name,
            "server_metrics": measured.get("server_metrics"),
            "attribution_ok": (measured.get("prefill_tokens") == attributed_total) if measured.get("prefill_tokens") else None,
            "finish_reason": measured.get("finish_reason"),
            "decode_tok_s": measured.get("decode_tok_s"),
            "queue_ms": measured.get("queue_ms"),
            "client_ttft_ms": measured.get("client_ttft_ms"),
            "client_e2e_ms": measured.get("client_e2e_ms"),
            "gpu_util_mean": measured.get("gpu_util_mean"),
            "gpu_mem_max_mb": measured.get("gpu_mem_max_mb"),
            "energy_j": measured.get("energy_j"),
            "output_preview": (measured.get("output") or "")[:400],
            "tool_calls": measured.get("tool_calls"),
        }

        return self._build_cost_report(
            model_name=model_name,
            pricing=pricing,
            gpu_profile=gpu_profile,
            gpu_scale=gpu_scale,
            total_prompt_tokens=prompt_tok,
            tokens_by_seg=tokens_by_seg,
            expected_output_tokens=decode_tok,
            monthly_requests=monthly_requests,
            prefill_ms_override=prefill_ms,
            decode_ms_override=decode_ms,
            energy_j_override=measured.get("energy_j"),
            measurement_mode="live",
            live_metrics=live_info,
        )

    def calculate_cost_from_messages(
        self,
        messages: List[Dict[str, str]],
        query: Optional[str] = None,
        model: Optional[str] = None,
        expected_output_tokens: int = 150,
        monthly_requests: int = 50_000,
        gpu: Optional[str] = None,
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
            gpu=gpu,
        )

    def compare_models(
        self,
        segments: Optional[Dict[str, Any]] = None,
        query: str = "",
        models: Optional[List[str]] = None,
        expected_output_tokens: int = 150,
        monthly_requests: int = 50_000,
        gpu: Optional[str] = None,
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
                gpu=gpu,
            )
            for m in model_list
        ]

    def compare_gpus(
        self,
        segments: Optional[Dict[str, Any]] = None,
        query: str = "",
        model: Optional[str] = None,
        gpus: Optional[List[str]] = None,
        expected_output_tokens: int = 150,
        monthly_requests: int = 50_000,
    ) -> List[CostReport]:
        """Compares GPU compute time and cost across GPU hardware profiles."""
        gpu_list = gpus or list(GPU_CATALOG.keys())
        return [
            self.calculate_cost(
                segments=segments,
                query=query,
                model=model,
                expected_output_tokens=expected_output_tokens,
                monthly_requests=monthly_requests,
                gpu=g,
            )
            for g in gpu_list
        ]


def calculate_prompt_cost(
    segments: Optional[Dict[str, Any]] = None,
    query: str = "",
    model: str = "qwen2.5-7b",
    expected_output_tokens: int = 150,
    monthly_requests: int = 50_000,
    gpu: Optional[str] = None,
) -> CostReport:
    """Convenience functional interface to verify and calculate prompt cost."""
    verifier = PromptCostVerifier(default_model=model)
    return verifier.calculate_cost(
        segments=segments,
        query=query,
        model=model,
        expected_output_tokens=expected_output_tokens,
        monthly_requests=monthly_requests,
        gpu=gpu,
    )
