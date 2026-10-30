"""Context Cost Verifier: does shrinking LLM context really save cost?"""

from .verifier import (
    PromptCostVerifier,
    CostReport,
    ModelPricing,
    PRICING_CATALOG,
    calculate_prompt_cost,
)

__version__ = "0.1.0"

__all__ = [
    "PromptCostVerifier",
    "CostReport",
    "ModelPricing",
    "PRICING_CATALOG",
    "calculate_prompt_cost",
    "__version__",
]
