"""Unit tests for MCPO core primitives and mathematical guarantees (Propositions 2 & 6)."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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


def test_interior_think_mask_and_empty_filter():
    think_open, think_close = 1001, 1002
    # Case 1: Normal trace with wrapper + 12 interior tokens + answer
    tokens = torch.tensor([10, think_open] + list(range(20, 32)) + [think_close, 50, 51])
    resp_mask = torch.ones_like(tokens)
    mask, ok = extract_interior_think_mask(tokens, resp_mask, think_open, think_close, min_segment_tokens=8)
    assert ok is True
    assert int(mask.sum().item()) == 12
    assert not bool(mask[0]) and not bool(mask[1]) and not bool(mask[14])

    # Case 2: Empty <think>\n</think> non-thinking trace -> strictly filtered out!
    empty_tokens = torch.tensor([think_open, 99, think_close, 50, 51, 52])
    mask_e, ok_e = extract_interior_think_mask(
        empty_tokens, torch.ones_like(empty_tokens), think_open, think_close, min_segment_tokens=8
    )
    assert ok_e is False
    assert int(mask_e.sum().item()) == 0


def test_exact_entropy_segment_decomposition():
    torch.manual_seed(42)
    T = 96
    ent = torch.rand(T)
    # Plant distinct high-entropy decision forks
    ent[20] = 2.5
    ent[50] = 2.8
    ent[75] = 2.6
    mask = torch.ones(T, dtype=torch.bool)

    spans = segment_by_entropy(ent, mask, quantile=0.80, min_segment_tokens=8, max_segments=16)
    assert 1 <= len(spans) <= 16
    # Verify exact disjoint coverage (Proposition 2)
    covered = []
    for s, e in spans:
        assert (e - s) >= 8
        covered.extend(range(s, e))
    assert covered == list(range(T))


def test_topk_semantic_gradient_exact_match_and_mass():
    torch.manual_seed(0)
    L, V, H = 12, 64, 16
    logits = torch.randn(L, V) * 2.5
    targets = torch.randint(0, V, (L,))
    h_hat = torch.randn(L, H)
    w_head = torch.randn(V, H)
    alpha = torch.rand(L)

    # Full-vocab reference vs top-k=V must match to floating-point precision
    sketch_full, mass_full = compute_semantic_gradient_sketch(
        logits, targets, h_hat, w_head, alpha, topk=V, temperature=1.0
    )
    assert abs(mass_full - 1.0) < 1e-5

    # Exact autograd check against final-RMSNorm scale gamma = ones(H)
    gamma = torch.ones(H, requires_grad=True)
    h_out = gamma.unsqueeze(0) * h_hat
    # Match log-loss gradient weighted by alpha
    probs = torch.softmax(logits, dim=-1).detach()
    one_hot = torch.zeros_like(probs).scatter_(1, targets.unsqueeze(1), 1.0)
    grad_h_ref = (probs - one_hot) @ w_head
    loss_proxy = (alpha.unsqueeze(-1) * grad_h_ref * h_out).sum()
    loss_proxy.backward()
    assert torch.allclose(sketch_full, gamma.grad, atol=1e-4)

    # Top-32 truncation preserves majority mass
    _, mass_32 = compute_semantic_gradient_sketch(logits, targets, h_hat, w_head, alpha, topk=32)
    assert mass_32 > 0.90


def test_hypersphere_zero_radial_gradient_and_source_bank():
    torch.manual_seed(7)
    H = 32
    cfg = MCPOConfig(temperature=0.25, relation_keep_ratio=0.5, max_policy_age=4, lambda_cross=1.0, lambda_in=0.25)
    sphere = EMACenteredHypersphere(hidden_dim=H, decay=0.99)
    bank = BoundedFIFOSourceBank(capacity_per_domain=16, max_policy_age=4)

    # Populate bank across 2 domains and multiple prompts
    init_h = torch.randn(12, H) + 2.0  # Shifted cone to verify EMA centering
    sphere.update(init_h)
    records = []
    for idx in range(12):
        records.append(
            SegmentRecord(
                prompt_id=idx,
                domain_id=idx % 2,
                step_id=10 if idx < 10 else 2,  # Last 2 are stale at step 10 (age=8 > 4)
                semantic_grad=torch.randn(H),
                pooled_hidden=init_h[idx],
            )
        )
    bank.add(records)
    evicted = bank.evict_stale(current_step=10)
    assert evicted == 2

    # Ensure strict p(v) != p(u) isolation
    cands_in = bank.query(target_prompt_id=0, target_domain_id=0, scope="in", current_step=10)
    assert all(c.prompt_id != 0 and c.domain_id == 0 for c in cands_in)
    cands_cross = bank.query(target_prompt_id=0, target_domain_id=0, scope="cross", current_step=10)
    assert all(c.prompt_id != 0 and c.domain_id != 0 for c in cands_cross)

    # Differentiate MCPO contrastive loss w.r.t. raw target pooled vectors z_u
    z_targets = (torch.randn(4, H) + 2.0).requires_grad_(True)
    sem_targets = torch.randn(4, H)
    loss, metrics = mcpo_contrastive_loss(
        target_hiddens=z_targets,
        target_sem_grads=sem_targets,
        target_prompt_ids=[100, 101, 102, 103],
        target_domain_ids=[0, 1, 0, 1],
        source_bank=bank,
        hypersphere=sphere,
        current_step=10,
        cfg=cfg,
    )
    assert metrics["mcpo/active_cross_anchors"] > 0
    assert 0.0 < metrics["mcpo/p_neg_mean"] < 1.0
    loss.backward()

    # Proposition 6: radial gradient (z_u - z_bar)^T grad_{z_u} = 0 identically!
    centered = (z_targets.detach() - sphere.centroid.unsqueeze(0))
    radial_dots = (centered * z_targets.grad).sum(dim=-1)
    assert torch.allclose(radial_dots, torch.zeros_like(radial_dots), atol=1e-5)


if __name__ == "__main__":
    test_interior_think_mask_and_empty_filter()
    test_exact_entropy_segment_decomposition()
    test_topk_semantic_gradient_exact_match_and_mass()
    test_hypersphere_zero_radial_gradient_and_source_bank()
    print("ALL MCPO CORE UNIT TESTS PASSED!")
