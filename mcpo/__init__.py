"""MCPO: Multi-domain Contrastive Policy Optimization for Large Reasoning Models."""

from mcpo.core import (
    BoundedFIFOSourceBank,
    EMACenteredHypersphere,
    MCPOConfig,
    SegmentRecord,
    compute_semantic_gradient_sketch,
    extract_interior_think_mask,
    mcpo_contrastive_loss,
    segment_by_entropy,
)
from mcpo.verifiers import DOMAIN_SYSTEM_PROMPTS, DOMAIN_VERIFIER_SPECS

__all__ = [
    "MCPOConfig",
    "SegmentRecord",
    "BoundedFIFOSourceBank",
    "EMACenteredHypersphere",
    "extract_interior_think_mask",
    "segment_by_entropy",
    "compute_semantic_gradient_sketch",
    "mcpo_contrastive_loss",
    "DOMAIN_SYSTEM_PROMPTS",
    "DOMAIN_VERIFIER_SPECS",
]
