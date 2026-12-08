"""Context Cost Verifier: does shrinking LLM context really save cost?"""

__version__ = "0.1.0"

from .verifier import (
    PromptCostVerifier,
    CostReport,
    ModelPricing,
    GpuProfile,
    PRICING_CATALOG,
    GPU_CATALOG,
    calculate_prompt_cost,
    normalize_endpoint,
    probe_live_endpoint,
)

__all__ = [
    "PromptCostVerifier",
    "CostReport",
    "ModelPricing",
    "GpuProfile",
    "PRICING_CATALOG",
    "GPU_CATALOG",
    "calculate_prompt_cost",
    "normalize_endpoint",
    "probe_live_endpoint",
    "__version__",
]
