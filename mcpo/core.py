"""Standalone PyTorch reference implementation of MCPO (Section 3 & Algorithm 1).

Implements the complete algorithmic pipeline of:
  "Harmony in Diversity: Multi-domain Contrastive Policy Optimization for Large Reasoning Models"

Core components:
  1. Interior <think>...</think> masking & empty-trace exclusion (Section 3.1).
  2. Entropy-guided reasoning segmentation (Eq. 6, Proposition 2).
  3. Top-k pre-readout semantic-gradient contraction (Appendix B.4, Eq. 24).
  4. Bounded age-filtered FIFO source bank enforcing p(v) != p(u) (Appendix D.9).
  5. EMA-centered unit-hypersphere contrastive objectives L_c + L_i (Eqs. 9-13, Proposition 6).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


@dataclass
class MCPOConfig:
    """Hyperparameters for native semantic-gradient, unit-hypersphere MCPO."""

    entropy_quantile: float = 0.80
    min_segment_tokens: int = 8
    max_segments: int = 16
    residual_topk: int = 32
    relation_keep_ratio: float = 0.20
    temperature: float = 0.25
    ema_decay: float = 0.99
    lambda_cross: float = 0.035
    lambda_in: float = 0.00875
    bank_capacity_per_domain: int = 32
    max_policy_age: int = 12
    candidates_per_scope: int = 16
    eps: float = 1e-8


@dataclass
class SegmentRecord:
    """Compact dense representation stored per verified reasoning segment."""

    prompt_id: int
    domain_id: int
    step_id: int
    semantic_grad: torch.Tensor  # Detached FP16/FP32 vector in R^H (delta_s)
    pooled_hidden: torch.Tensor  # Detached vector in R^H (z_s)


def extract_interior_think_mask(
    token_ids: torch.Tensor,
    response_mask: torch.Tensor,
    think_open_id: Optional[int],
    think_close_id: Optional[int],
    min_segment_tokens: int = 8,
) -> Tuple[torch.Tensor, bool]:
    """Restrict segmentation strictly to tokens inside <think>...</think>.

    Strips leading/trailing template headers and answer wrappers, and discards
    empty non-thinking traces with fewer than `min_segment_tokens` interior tokens.

    Args:
        token_ids: 1D tensor of response token IDs [T].
        response_mask: 1D boolean/float mask of valid response tokens [T].
        think_open_id: Tokenizer ID for `<think>`, or None if unavailable.
        think_close_id: Tokenizer ID for `</think>`, or None if unavailable.
        min_segment_tokens: Minimum number of interior reasoning tokens required.

    Returns:
        (interior_mask, is_valid): boolean mask [T] and flag indicating whether
        the trace qualifies for MCPO anchor/source participation.
    """
    valid = response_mask.bool()
    if think_open_id is None or think_close_id is None:
        return valid, int(valid.sum().item()) >= min_segment_tokens

    valid_idx = torch.nonzero(valid, as_tuple=False).flatten()
    if valid_idx.numel() == 0:
        return torch.zeros_like(valid), False

    seq = token_ids[valid_idx]
    open_pos = torch.nonzero(seq == think_open_id, as_tuple=False).flatten()
    close_pos = torch.nonzero(seq == think_close_id, as_tuple=False).flatten()

    if open_pos.numel() == 0:
        # No <think> delimiter: fall back only if not an empty close wrapper
        if close_pos.numel() > 0:
            end_rel = int(close_pos[0].item())
            start_rel = 0
        else:
            start_rel, end_rel = 0, seq.numel()
    else:
        start_rel = int(open_pos[0].item()) + 1
        after_open = close_pos[close_pos >= start_rel]
        end_rel = int(after_open[0].item()) if after_open.numel() > 0 else seq.numel()

    interior_mask = torch.zeros_like(valid)
    if end_rel > start_rel:
        interior_idx = valid_idx[start_rel:end_rel]
        interior_mask[interior_idx] = True

    is_valid = int(interior_mask.sum().item()) >= min_segment_tokens
    if not is_valid:
        interior_mask.zero_()
    return interior_mask, is_valid


def segment_by_entropy(
    entropies: torch.Tensor,
    valid_mask: torch.Tensor,
    quantile: float = 0.80,
    min_segment_tokens: int = 8,
    max_segments: int = 16,
) -> List[Tuple[int, int]]:
    """Partition a reasoning trace into disjoint contiguous segments at entropy forks.

    Implements Eq. (6) and Appendix B.2:
      - Threshold tau_y = Q_{q_H}({H_t}) over interior positions.
      - Downsample candidate cutpoints when > K_max - 1.
      - Resolve span conflicts (< m_min) by retaining the higher-entropy cutpoint.

    Args:
        entropies: 1D tensor of old-policy token predictive entropies [T].
        valid_mask: 1D boolean mask selecting interior reasoning tokens [T].
        quantile: Response-relative quantile q_H (default 0.80).
        min_segment_tokens: Minimum segment length m_min (default 8).
        max_segments: Maximum number of segments K_max (default 16).

    Returns:
        List of half-open (start, end) index spans in the original sequence coordinates,
        covering all contiguous valid tokens disjointly.
    """
    idx = torch.nonzero(valid_mask.bool(), as_tuple=False).flatten()
    n = int(idx.numel())
    if n == 0:
        return []
    if n < 2 * min_segment_tokens or max_segments <= 1:
        return [(int(idx[0].item()), int(idx[-1].item()) + 1)]

    h = entropies[idx].float()
    if n < 2:
        return [(int(idx[0].item()), int(idx[-1].item()) + 1)]

    # Candidate interior boundaries t in {1, ..., n-1} (1-based split point before token t)
    h_cand = h[:-1]
    tau = float(torch.quantile(h_cand, quantile).item())
    cuts = [int(t) + 1 for t in range(n - 1) if float(h_cand[t].item()) >= tau]

    # Downsample uniformly if candidate count exceeds max_segments - 1
    if len(cuts) > max_segments - 1:
        m = len(cuts)
        cuts = [cuts[int((j * m) // max_segments)] for j in range(1, max_segments)]

    # Enforce minimum span m_min by keeping higher-entropy cut on conflict
    accepted: List[int] = []
    for c in cuts:
        if c < min_segment_tokens or (n - c) < min_segment_tokens:
            continue
        if not accepted:
            accepted.append(c)
        elif (c - accepted[-1]) >= min_segment_tokens:
            accepted.append(c)
        else:
            prev_h = float(h_cand[accepted[-1] - 1].item())
            curr_h = float(h_cand[c - 1].item())
            if curr_h > prev_h:
                accepted[-1] = c

    boundaries = [0] + accepted + [n]
    spans: List[Tuple[int, int]] = []
    for b0, b1 in zip(boundaries[:-1], boundaries[1:]):
        s_abs = int(idx[b0].item())
        e_abs = int(idx[b1 - 1].item()) + 1
        spans.append((s_abs, e_abs))
    return spans


@torch.no_grad()
def compute_semantic_gradient_sketch(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    norm_activations: torch.Tensor,
    lm_head_weight: torch.Tensor,
    token_weights: torch.Tensor,
    topk: int = 32,
    temperature: float = 1.0,
) -> Tuple[torch.Tensor, float]:
    """Compute top-k pre-readout semantic-gradient sketch delta_s in R^H (Eq. 24).

    Contracts the top-k softmax residual (plus target token y_t) through W_head
    and modulates elementwise by normalized pre-scale activation h_hat_t, matching
    the exact final-RMSNorm parameter gradient without materializing V x H tensors.

    Args:
        logits: [L, V] raw token logits for the segment.
        target_ids: [L] ground-truth sampled response token IDs.
        norm_activations: [L, H] pre-scale RMSNorm activations h_hat_t.
        lm_head_weight: [V, H] language-model output head W_head.
        token_weights: [L] active clipped-GRPO/DAPO token coefficients alpha_t.
        topk: Number of top vocabulary probabilities to retain (default 32).
        temperature: Sampling temperature T_temp.

    Returns:
        (delta_s, retained_prob_mass): detached dense vector in R^H and mean
        retained probability mass m_t in [0, 1].
    """
    probs = F.softmax(logits.float() / max(temperature, 1e-6), dim=-1)
    k = min(topk, probs.shape[-1])
    top_probs, top_idx = torch.topk(probs, k=k, dim=-1)  # [L, k]

    # Ensure target token y_t is accounted for cleanly
    in_topk = top_idx == target_ids.unsqueeze(-1)  # [L, k]
    has_target = in_topk.any(dim=-1)  # [L]
    target_probs = probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)  # [L]

    retained_mass = top_probs.sum(dim=-1) + (~has_target).float() * target_probs

    # Residual r_tilde_t(a) = p_t(a) - 1{a == y_t}
    res_topk = top_probs - in_topk.float()  # [L, k]
    w_topk = lm_head_weight[top_idx].float()  # [L, k, H]
    grad_h = torch.einsum("lk,lkh->lh", res_topk, w_topk)  # [L, H]

    if not bool(has_target.all().item()):
        miss_mask = (~has_target).float().unsqueeze(-1)
        w_tgt = lm_head_weight[target_ids].float()  # [L, H]
        grad_h = grad_h + miss_mask * (target_probs - 1.0).unsqueeze(-1) * w_tgt

    grad_h = grad_h / max(temperature, 1e-6)
    delta_t = token_weights.float().unsqueeze(-1) * grad_h * norm_activations.float()
    delta_s = delta_t.sum(dim=0)
    return delta_s.detach(), float(retained_mass.mean().item())


class EMACenteredHypersphere:
    """EMA centroid tracking and projection onto the unit hypersphere S^{H-1}."""

    def __init__(self, hidden_dim: int, decay: float = 0.99, eps: float = 1e-8) -> None:
        self.hidden_dim = hidden_dim
        self.decay = decay
        self.eps = eps
        self.centroid: Optional[torch.Tensor] = None

    @torch.no_grad()
    def update(self, pooled_hiddens: torch.Tensor) -> None:
        """Update detached EMA centroid z_bar from current batch pooled vectors [N, H]."""
        if pooled_hiddens.numel() == 0:
            return
        batch_mean = pooled_hiddens.detach().float().mean(dim=0)
        if self.centroid is None:
            self.centroid = batch_mean.clone()
        else:
            self.centroid = self.centroid.to(batch_mean.device)
            self.centroid.mul_(self.decay).add_(batch_mean, alpha=1.0 - self.decay)

    def project(self, pooled_hiddens: torch.Tensor) -> torch.Tensor:
        """Project pooled vectors onto S^{H-1} with detached centroid subtraction (Eq. 25)."""
        if self.centroid is None:
            centered = pooled_hiddens
        else:
            centered = pooled_hiddens - self.centroid.to(pooled_hiddens.device, dtype=pooled_hiddens.dtype).detach()
        return F.normalize(centered, p=2, dim=-1, eps=self.eps)


class BoundedFIFOSourceBank:
    """Per-domain bounded FIFO source bank with policy-age eviction (Appendix D.9)."""

    def __init__(self, capacity_per_domain: int = 32, max_policy_age: int = 12) -> None:
        self.capacity_per_domain = capacity_per_domain
        self.max_policy_age = max_policy_age
        self._by_domain: Dict[int, deque[SegmentRecord]] = {}

    def add(self, records: Sequence[SegmentRecord]) -> None:
        for rec in records:
            buf = self._by_domain.setdefault(rec.domain_id, deque(maxlen=self.capacity_per_domain))
            buf.append(
                SegmentRecord(
                    prompt_id=rec.prompt_id,
                    domain_id=rec.domain_id,
                    step_id=rec.step_id,
                    semantic_grad=rec.semantic_grad.detach(),
                    pooled_hidden=rec.pooled_hidden.detach(),
                )
            )

    def evict_stale(self, current_step: int) -> int:
        evicted = 0
        for dom_id, buf in list(self._by_domain.items()):
            fresh = deque(
                (r for r in buf if (current_step - r.step_id) <= self.max_policy_age),
                maxlen=self.capacity_per_domain,
            )
            evicted += len(buf) - len(fresh)
            self._by_domain[dom_id] = fresh
        return evicted

    def query(
        self,
        target_prompt_id: int,
        target_domain_id: int,
        scope: str,
        current_step: int,
    ) -> List[SegmentRecord]:
        """Retrieve fresh candidates satisfying strict cross-prompt rule p(v) != p(u)."""
        out: List[SegmentRecord] = []
        for dom_id, buf in self._by_domain.items():
            if scope == "cross" and dom_id == target_domain_id:
                continue
            if scope == "in" and dom_id != target_domain_id:
                continue
            for r in buf:
                if r.prompt_id != target_prompt_id and (current_step - r.step_id) <= self.max_policy_age:
                    out.append(r)
        return out


def _zscore(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if x.numel() <= 1:
        return torch.zeros_like(x)
    return (x - x.mean()) / (x.std(unbiased=False) + eps)


def mcpo_contrastive_loss(
    target_hiddens: torch.Tensor,
    target_sem_grads: torch.Tensor,
    target_prompt_ids: Sequence[int],
    target_domain_ids: Sequence[int],
    source_bank: BoundedFIFOSourceBank,
    hypersphere: EMACenteredHypersphere,
    current_step: int,
    cfg: MCPOConfig,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute dual-scope MCPO loss lambda_c * L_c + lambda_i * L_i (Eqs. 9-13).

    - Polarity sign is strictly determined by detached semantic-gradient cosine
      kappa^{sem}_{u<-v} = cos(delta_u, delta_v).
    - Within each polarity, candidates are ranked by standardized joint score
      r_{u<-v} = z(kappa^{sem}) + z(sg(kappa_hat)) and filtered to Top-q_R.
    - Contrastive gradients flow exclusively through target centered unit vectors
      z_tilde_u(theta), with source vectors stop-gradient detached.
    """
    device = target_hiddens.device
    n_targets = target_hiddens.shape[0]
    z_tilde_targets = hypersphere.project(target_hiddens)

    scope_losses: Dict[str, List[torch.Tensor]] = {"cross": [], "in": []}
    p_neg_vals: List[float] = []
    margins: List[float] = []

    for i in range(n_targets):
        pid = int(target_prompt_ids[i])
        did = int(target_domain_ids[i])
        du = F.normalize(target_sem_grads[i].detach().float(), p=2, dim=-1, eps=cfg.eps)
        zu = z_tilde_targets[i]

        for scope in ("cross", "in"):
            cands = source_bank.query(pid, did, scope=scope, current_step=current_step)
            if len(cands) < 2:
                continue
            if len(cands) > cfg.candidates_per_scope:
                cands = cands[-cfg.candidates_per_scope :]

            src_grads = torch.stack([c.semantic_grad.to(device).float() for c in cands], dim=0)
            src_hids = torch.stack([c.pooled_hidden.to(device, dtype=target_hiddens.dtype) for c in cands], dim=0)

            dv = F.normalize(src_grads, p=2, dim=-1, eps=cfg.eps)
            zv = hypersphere.project(src_hids).detach()

            # 1. Detached polarity discovery + standardized joint rank
            kappa_sem = torch.mv(dv, du)  # [M]
            kappa_hat = torch.mv(zv, zu)  # [M], differentiable w.r.t. zu
            with torch.no_grad():
                joint_rank = _zscore(kappa_sem, cfg.eps) + _zscore(kappa_hat.detach().float(), cfg.eps)
                pos_idx = torch.nonzero(kappa_sem > 0, as_tuple=False).flatten()
                neg_idx = torch.nonzero(kappa_sem < 0, as_tuple=False).flatten()
                if pos_idx.numel() == 0 or neg_idx.numel() == 0:
                    continue

                k_pos = max(1, int(round(cfg.relation_keep_ratio * pos_idx.numel())))
                k_neg = max(1, int(round(cfg.relation_keep_ratio * neg_idx.numel())))

                top_pos = pos_idx[torch.topk(joint_rank[pos_idx], k=k_pos, largest=True).indices]
                top_neg = neg_idx[torch.topk(joint_rank[neg_idx], k=k_neg, largest=False).indices]

            # 2. InfoNCE contrastive objective on S^{H-1} (Eq. 26)
            logits_pos = kappa_hat[top_pos] / cfg.temperature
            logits_neg = kappa_hat[top_neg] / cfg.temperature
            log_z_pos = torch.logsumexp(logits_pos, dim=0)
            log_z_all = torch.logsumexp(torch.cat([logits_pos, logits_neg], dim=0), dim=0)
            loss_u = log_z_all - log_z_pos
            scope_losses[scope].append(loss_u)

            with torch.no_grad():
                log_z_neg = torch.logsumexp(logits_neg, dim=0)
                p_neg = float(torch.exp(log_z_neg - log_z_all).item())
                p_neg_vals.append(p_neg)
                margins.append(float((kappa_hat[top_pos].mean() - kappa_hat[top_neg].mean()).item()))

    loss_c = torch.stack(scope_losses["cross"]).mean() if scope_losses["cross"] else target_hiddens.sum() * 0.0
    loss_i = torch.stack(scope_losses["in"]).mean() if scope_losses["in"] else target_hiddens.sum() * 0.0
    total_loss = cfg.lambda_cross * loss_c + cfg.lambda_in * loss_i

    metrics = {
        "mcpo/loss_total": float(total_loss.detach().item()),
        "mcpo/loss_cross": float(loss_c.detach().item()),
        "mcpo/loss_in": float(loss_i.detach().item()),
        "mcpo/active_cross_anchors": float(len(scope_losses["cross"])),
        "mcpo/active_in_anchors": float(len(scope_losses["in"])),
        "mcpo/p_neg_mean": float(sum(p_neg_vals) / len(p_neg_vals)) if p_neg_vals else 0.0,
        "mcpo/centered_margin": float(sum(margins) / len(margins)) if margins else 0.0,
    }
    return total_loss, metrics
