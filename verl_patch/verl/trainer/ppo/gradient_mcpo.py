"""Segment-gradient utilities for Multi-domain Contrastive Policy Optimization.

The implementation follows the final paper mechanism:

entropy cutpoints -> contiguous segments -> signed output-gradient proxy ->
separate in-domain/cross-domain multi-positive contrastive losses.

Segment scores can use legacy TensorSketch or exact products of sparse
language-model-head gradients. Gate mode uses scores to modulate the policy
loss. Contrastive mode uses selected scores as logits.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
from typing import NamedTuple

import torch
import torch.nn.functional as F


class SparseReadoutTokens(NamedTuple):
    hidden: torch.Tensor
    ids: torch.Tensor
    residuals: torch.Tensor


class SparseReadoutRows(NamedTuple):
    ids: torch.Tensor
    values: torch.Tensor


class SemanticGradientTokens(NamedTuple):
    """Per-token differentiable final hidden states and detached RMSNorm gradient units."""

    hidden: torch.Tensor
    token_norm_grad_unit: torch.Tensor


@dataclass
class SegmentPartition:
    """A padded batch of ordered, contiguous response partitions."""

    segment_ids: torch.Tensor
    boundaries: torch.Tensor
    segment_valid: torch.Tensor
    segment_lengths: torch.Tensor
    candidate_counts: torch.Tensor
    selected_cutpoint_counts: torch.Tensor
    thresholds: torch.Tensor
    boundary_score_sum: torch.Tensor


@dataclass
class GradientMCPORecord:
    """Detached segment gradient representations for one rollout response."""

    uid: int
    prompt_uid: int | str
    source_id: int
    step: int
    segment_sketches: torch.Tensor | None
    segment_valid: torch.Tensor
    segment_lengths: torch.Tensor
    boundaries: torch.Tensor
    retained_probability_mass: float
    prompt_token_ids: torch.Tensor | None = None
    response_token_ids: torch.Tensor | None = None
    response_advantage: float = 0.0
    # Optional, bounded CPU-only diagnostic data; never used by the optimizer.
    probe_token_factors: dict[int, torch.Tensor] | None = None
    readout_rows: list[SparseReadoutRows] | None = None
    readout_norms: torch.Tensor | None = None
    segment_reprs: torch.Tensor | None = None

    @property
    def payload_bytes(self) -> int:
        if self.readout_rows is None:
            total = self.segment_sketches.numel() * self.segment_sketches.element_size()
            if self.segment_reprs is not None:
                total += self.segment_reprs.numel() * self.segment_reprs.element_size()
            return total
        return sum(x.numel() * x.element_size() for rows in self.readout_rows for x in rows) + (
            self.readout_norms.numel() * self.readout_norms.element_size()
        )


def _response_threshold(values: torch.Tensor, mode: str, threshold: float) -> torch.Tensor:
    if values.numel() == 0:
        return values.new_tensor(float("inf"))
    if mode == "quantile":
        return torch.quantile(values.float(), min(1.0, max(0.0, float(threshold))))
    if mode == "absolute":
        return values.new_tensor(float(threshold), dtype=torch.float32)
    raise ValueError(f"unknown cutpoint threshold mode: {mode}")


def _resolve_minimum_span(
    selected: list[int], scores: torch.Tensor, response_length: int, minimum_span: int
) -> list[int]:
    """Resolve nearby selected cuts by retaining the higher-score candidate."""

    kept: list[int] = []
    for cut in selected:
        if cut < minimum_span or response_length - cut < minimum_span:
            continue
        if not kept or cut - kept[-1] >= minimum_span:
            kept.append(cut)
            continue
        previous = kept[-1]
        previous_left = 0 if len(kept) == 1 else kept[-2]
        if cut - previous_left >= minimum_span and scores[cut - 1] > scores[previous - 1]:
            kept[-1] = cut
    while kept and response_length - kept[-1] < minimum_span:
        kept.pop()
    return kept


@torch.no_grad()
def build_reasoning_segments(
    boundary_scores: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    max_segments: int,
    threshold_mode: str,
    threshold: float,
    minimum_span: int,
    partition_mode: str = "entropy",
    random_seed: int = 0,
) -> SegmentPartition:
    """Partition responses using ordered high-score candidate cutpoints.

    entropy is the final MCPO rule. nll, fixed, random, and response are
    controlled ablations. For nll the caller supplies token NLL as
    boundary_scores.
    """

    if boundary_scores.ndim != 2 or response_mask.shape != boundary_scores.shape:
        raise ValueError("boundary_scores and response_mask must have matching [batch, response] shapes")
    max_segments = max(1, int(max_segments))
    minimum_span = max(1, int(minimum_span))
    batch, response_width = response_mask.shape
    device = response_mask.device
    segment_ids = torch.full((batch, response_width), -1, device=device, dtype=torch.long)
    boundaries = torch.full((batch, max_segments + 1), -1, device=device, dtype=torch.long)
    segment_valid = torch.zeros((batch, max_segments), device=device, dtype=torch.bool)
    segment_lengths = torch.zeros((batch, max_segments), device=device, dtype=torch.long)
    candidate_counts = torch.zeros(batch, device=device, dtype=torch.long)
    selected_counts = torch.zeros(batch, device=device, dtype=torch.long)
    thresholds = torch.zeros(batch, device=device, dtype=torch.float32)
    boundary_score_sum = torch.zeros(batch, device=device, dtype=torch.float32)

    for row in range(batch):
        length = int(response_mask[row].to(torch.long).sum().item())
        if length <= 0:
            continue
        row_scores = boundary_scores[row, :length].float()
        possible = max(length - 1, 0)
        selected: list[int] = []
        if partition_mode in {"entropy", "nll"} and possible > 0:
            cutoff = _response_threshold(row_scores[:possible], threshold_mode, threshold)
            thresholds[row] = cutoff
            candidates = torch.nonzero(row_scores[:possible] >= cutoff, as_tuple=False).squeeze(-1) + 1
            candidate_counts[row] = candidates.numel()
            candidate_list = [int(value) for value in candidates.tolist()]
            if len(candidate_list) <= max_segments - 1:
                selected = candidate_list
            else:
                count = len(candidate_list)
                for index in range(1, max_segments):
                    candidate_index = max(1, math.ceil(index * count / max_segments)) - 1
                    selected.append(candidate_list[candidate_index])
        elif partition_mode == "fixed" and possible > 0:
            requested = min(max_segments, max(1, length // minimum_span))
            selected = [round(index * length / requested) for index in range(1, requested)]
            candidate_counts[row] = possible
            thresholds[row] = float("nan")
        elif partition_mode == "random" and possible > 0:
            positions = torch.arange(1, length, device=device, dtype=torch.long)
            hashed = (positions * 1103515245 + (random_seed + row) * 12345) & 0x7FFFFFFF
            count = min(max_segments - 1, int(positions.numel()))
            if count > 0:
                selected = sorted(int(value) for value in positions[torch.topk(hashed, count).indices].tolist())
            candidate_counts[row] = possible
            thresholds[row] = float("nan")
        elif partition_mode == "response":
            thresholds[row] = float("nan")
        elif partition_mode not in {"entropy", "nll", "fixed", "random", "response"}:
            raise ValueError(f"unknown partition mode: {partition_mode}")

        selected = _resolve_minimum_span(selected, row_scores, length, minimum_span)
        selected = selected[: max_segments - 1]
        cuts = [0, *selected, length]
        count = len(cuts) - 1
        boundaries[row, : count + 1] = torch.as_tensor(cuts, device=device)
        selected_counts[row] = len(selected)
        if selected:
            cut_tensor = torch.as_tensor(selected, device=device, dtype=torch.long)
            boundary_score_sum[row] = row_scores.index_select(0, cut_tensor - 1).sum()
        for segment in range(count):
            start, end = cuts[segment], cuts[segment + 1]
            segment_ids[row, start:end] = segment
            segment_valid[row, segment] = True
            segment_lengths[row, segment] = end - start

    return SegmentPartition(
        segment_ids=segment_ids,
        boundaries=boundaries,
        segment_valid=segment_valid,
        segment_lengths=segment_lengths,
        candidate_counts=candidate_counts,
        selected_cutpoint_counts=selected_counts,
        thresholds=thresholds,
        boundary_score_sum=boundary_score_sum,
    )


_HASH_PRIME = 2_147_483_647


def _prime_hash(indices: torch.Tensor, seed: int, stream: int) -> torch.Tensor:
    """A fixed draw from an affine prime-field hash family."""

    seed = int(seed)
    stream = int(stream)
    multiplier = 1 + ((1_103_515_245 + 97_409 * seed + 65_537 * stream) % (_HASH_PRIME - 1))
    offset = (12_345 + 2_654_435_761 * seed + 104_729 * stream) % _HASH_PRIME
    return torch.remainder(indices.to(torch.long) * multiplier + offset, _HASH_PRIME)


def _hash_bucket(indices: torch.Tensor, seed: int, width: int) -> torch.Tensor:
    return torch.remainder(_prime_hash(indices, seed, stream=0), int(width))


def _hash_sign(indices: torch.Tensor, seed: int) -> torch.Tensor:
    hashed = _prime_hash(indices, seed, stream=1)
    return torch.where(hashed.le(_HASH_PRIME // 2), 1.0, -1.0)


@torch.no_grad()
def sparse_output_residuals(
    logits: torch.Tensor,
    labels: torch.Tensor,
    label_log_probs: torch.Tensor | None = None,
    *,
    residual_topk: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep a fixed-width vocabulary support containing the sampled token."""
    logits = logits.float()
    labels = labels.long().unsqueeze(-1)
    width = min(max(1, int(residual_topk)), logits.size(-1))
    top_values, top_ids = logits.topk(width, dim=-1)
    label_logits = logits.gather(-1, labels).squeeze(-1)
    if label_log_probs is None:
        log_normalizer = torch.logsumexp(logits, dim=-1)
        label_log_probability = label_logits - log_normalizer
    else:
        label_log_probability = label_log_probs.float()
        if label_log_probability.shape != label_logits.shape:
            raise ValueError("label_log_probs must match the leading token dimensions")
        log_normalizer = label_logits - label_log_probability
    probabilities = torch.exp(top_values - log_normalizer.unsqueeze(-1))
    is_label = top_ids.eq(labels)
    replace = ~is_label.any(dim=-1)
    top_ids[..., -1] = torch.where(replace, labels.squeeze(-1), top_ids[..., -1])
    probabilities[..., -1] = torch.where(replace, label_log_probability.exp(), probabilities[..., -1])
    residual_values = probabilities - top_ids.eq(labels).to(probabilities.dtype)
    return top_ids, residual_values, probabilities.sum(dim=-1)


def tensor_sketch_output_gradient_tokens(
    logits: torch.Tensor,
    hidden: torch.Tensor,
    labels: torch.Tensor,
    label_log_probs: torch.Tensor | None = None,
    *,
    residual_topk: int,
    sketch_dim: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a TensorSketch of each token's sparse readout gradient."""
    if logits.shape[:-1] != hidden.shape[:-1] or logits.shape[:-1] != labels.shape:
        raise ValueError("logits, hidden, and labels must share leading token dimensions")
    if label_log_probs is not None:
        label_log_probs = label_log_probs.reshape(labels.shape)
    top_ids, residual_values, retained_mass = sparse_output_residuals(
        logits, labels, label_log_probs, residual_topk=residual_topk
    )
    hidden_2d = hidden.reshape(-1, hidden.size(-1)).float()
    top_ids = top_ids.reshape(-1, top_ids.size(-1))
    residual_values = residual_values.reshape_as(top_ids)
    sketch_dim = max(8, int(sketch_dim))

    residual_bucket = _hash_bucket(top_ids, seed + 11, sketch_dim)
    residual_sign = _hash_sign(top_ids, seed + 23).to(device=logits.device, dtype=torch.float32)
    residual_sketch = torch.zeros(
        (hidden_2d.size(0), sketch_dim), device=logits.device, dtype=torch.float32
    ).scatter_add(1, residual_bucket, residual_values * residual_sign)

    hidden_indices = torch.arange(hidden_2d.size(-1), device=hidden.device, dtype=torch.long)
    hidden_bucket = _hash_bucket(hidden_indices, seed + 37, sketch_dim)
    hidden_sign = _hash_sign(hidden_indices, seed + 53).to(device=hidden.device, dtype=torch.float32)
    hidden_sketch = torch.zeros(
        (hidden_2d.size(0), sketch_dim), device=hidden.device, dtype=torch.float32
    ).scatter_add(
        1,
        hidden_bucket[None, :].expand(hidden_2d.size(0), -1),
        hidden_2d * hidden_sign[None, :] / math.sqrt(max(int(hidden_2d.size(-1)), 1)),
    )

    token_sketch = torch.fft.irfft(
        torch.fft.rfft(residual_sketch, n=sketch_dim, dim=-1)
        * torch.fft.rfft(hidden_sketch, n=sketch_dim, dim=-1),
        n=sketch_dim,
        dim=-1,
    )
    return token_sketch.reshape(*labels.shape, sketch_dim), retained_mass


def aggregate_sparse_readout(
    tokens: SparseReadoutTokens,
    coefficients: torch.Tensor,
    segment_ids: torch.Tensor,
    max_segments: int,
) -> tuple[list[list[SparseReadoutRows]], torch.Tensor]:
    """Form only occupied rows of each segment's sparse readout gradient."""
    rows_by_response = []
    norms_by_response = []
    for hidden, ids, residuals, alpha, segments in zip(
        tokens.hidden, tokens.ids, tokens.residuals, coefficients.detach(), segment_ids
    ):
        empty_rows = SparseReadoutRows(ids.new_empty(0), hidden.new_empty((0, hidden.size(-1)), dtype=torch.float32))
        active = segments.ge(0) & alpha.ne(0)
        response_rows = [empty_rows] * max_segments
        for segment in segments[active].unique().tolist():
            selected = active & segments.eq(segment)
            weights = (residuals[selected] * alpha[selected, None]).float()
            vocab_ids = ids[selected]
            token_rows = torch.arange(weights.size(0), device=weights.device)[:, None].expand_as(vocab_ids)
            nonzero = weights.ne(0)
            vocab, row_index = vocab_ids[nonzero].unique(sorted=True, return_inverse=True)
            if vocab.numel() == 0:
                continue
            residual_matrix = torch.sparse_coo_tensor(
                torch.stack((row_index, token_rows[nonzero])), weights[nonzero],
                size=(vocab.numel(), weights.size(0)),
            )
            values = torch.sparse.mm(residual_matrix, hidden[selected].float()) / math.sqrt(hidden.size(-1))
            response_rows[segment] = SparseReadoutRows(vocab, values)
        rows_by_response.append(response_rows)
        norms_by_response.append(torch.stack([rows.values.detach().norm() for rows in response_rows]))
    if not norms_by_response:
        return rows_by_response, coefficients.new_zeros((0, max_segments), dtype=torch.float32)
    return rows_by_response, torch.stack(norms_by_response)


def sparse_readout_dot(target: SparseReadoutRows, source: SparseReadoutRows) -> torch.Tensor:
    """Contract matching vocabulary rows, with no hashing or vocabulary-sized matrix."""
    if target.ids.numel() == 0 or source.ids.numel() == 0:
        return target.values.new_zeros(())
    indices = torch.searchsorted(source.ids, target.ids).clamp_max(source.ids.numel() - 1)
    common = source.ids[indices].eq(target.ids)
    return torch.dot(target.values[common].flatten(), source.values.detach()[indices[common]].flatten())


@torch.no_grad()
def compute_normed_hidden(
    norm_module: torch.nn.Module | None,
    pre_norm: torch.Tensor | None,
    post_norm: torch.Tensor,
) -> torch.Tensor:
    """Compute the detached unit-scale RMSNorm/LayerNorm input h_hat before gamma."""
    if pre_norm is not None and norm_module is not None:
        pre_f = pre_norm.detach().float()
        eps = float(getattr(norm_module, "variance_epsilon", getattr(norm_module, "eps", 1e-6)))
        if isinstance(norm_module, torch.nn.LayerNorm):
            mean = pre_f.mean(dim=-1, keepdim=True)
            var = (pre_f - mean).pow(2).mean(dim=-1, keepdim=True)
            return (pre_f - mean) * torch.rsqrt(var + eps)
        if hasattr(norm_module, "variance_epsilon") or "rms" in type(norm_module).__name__.lower():
            return pre_f * torch.rsqrt(pre_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    post_f = post_norm.detach().float()
    return post_f * torch.rsqrt(post_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)


@torch.no_grad()
def semantic_pre_readout_gradient_unit(
    logits: torch.Tensor,
    labels: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    temperature: float = 1.0,
    residual_topk: int = 32,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute detached semantic pre-readout gradient W_head^T(p_t - e_{y_t})/T.

    Operates in token chunks so peak memory stays small even for 8K+ responses.
    """
    if logits.ndim < 2 or logits.shape[:-1] != labels.shape:
        raise ValueError("logits and labels must share leading token dimensions")
    lead_shape = labels.shape
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_labels = labels.reshape(-1)
    num_tokens = flat_labels.numel()
    hidden_dim = lm_head_weight.size(-1)
    out_dtype = lm_head_weight.dtype if lm_head_weight.dtype in (torch.float16, torch.bfloat16) else torch.float32
    if num_tokens == 0:
        return (
            lm_head_weight.new_empty((*lead_shape, hidden_dim), dtype=out_dtype),
            lm_head_weight.new_empty(lead_shape, dtype=torch.float32),
        )
    inv_temp = 1.0 / max(float(temperature), 1e-6)
    delta_chunks: list[torch.Tensor] = []
    mass_chunks: list[torch.Tensor] = []
    step = max(1, int(chunk_size))
    for start in range(0, num_tokens, step):
        end = min(start + step, num_tokens)
        chunk_logits = flat_logits[start:end].float()
        if inv_temp != 1.0:
            chunk_logits = chunk_logits * inv_temp
        top_ids, top_residuals, retained_mass = sparse_output_residuals(
            chunk_logits,
            flat_labels[start:end],
            residual_topk=residual_topk,
        )
        # Contract top-k vocabulary residuals with output embeddings into H-dim semantic space.
        emb = F.embedding(top_ids, lm_head_weight).float()
        delta = (top_residuals.unsqueeze(-1) * emb).sum(dim=1) * inv_temp
        delta_chunks.append(delta.to(dtype=out_dtype))
        mass_chunks.append(retained_mass)
    delta_out = torch.cat(delta_chunks, dim=0).reshape(*lead_shape, hidden_dim)
    mass_out = torch.cat(mass_chunks, dim=0).reshape(lead_shape)
    return delta_out, mass_out


def aggregate_semantic_segments(
    tokens: SemanticGradientTokens,
    coefficients: torch.Tensor,
    segment_ids: torch.Tensor,
    *,
    max_segments: int,
    positive_only: bool = True,
    advantages: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Aggregate detached RMSNorm segment gradients and differentiable segment reprs.

    Returns:
        seg_grads: [B, K_max, H] float32 detached parameter gradients on final RMSNorm.
        seg_reprs: [B, K_max, H] float32 differentiable mean-pooled hidden representations.
        seg_valid: [B, K_max] bool mask for active segments with nonzero norm.
        active_tokens: [B, K_max] long token count per segment.
    """
    hidden = tokens.hidden
    grad_unit = tokens.token_norm_grad_unit
    if hidden.shape[:-1] != coefficients.shape or coefficients.shape != segment_ids.shape:
        raise ValueError("hidden, coefficients, and segment_ids must share [batch, response]")
    batch, _, hidden_dim = hidden.shape
    max_segments = max(1, int(max_segments))
    valid_token = segment_ids.ge(0) & coefficients.ne(0)
    if positive_only:
        if advantages is None:
            raise ValueError("positive_only=True requires advantages")
        valid_token = valid_token & advantages.gt(0)

    flat_segment = (
        torch.arange(batch, device=segment_ids.device)[:, None] * max_segments
        + segment_ids.clamp_min(0)
    )
    active_tokens = torch.zeros(batch * max_segments, device=segment_ids.device, dtype=torch.long)
    seg_grads = grad_unit.new_zeros((batch * max_segments, hidden_dim), dtype=torch.float32)
    seg_reprs = hidden.new_zeros((batch * max_segments, hidden_dim), dtype=torch.float32)

    if bool(valid_token.any()):
        sel_flat = flat_segment[valid_token]
        active_tokens = active_tokens.index_add(0, sel_flat, torch.ones_like(sel_flat))
        weighted_grad = (
            grad_unit[valid_token].detach().float()
            * coefficients[valid_token].detach().float().unsqueeze(-1)
        )
        seg_grads = seg_grads.index_add(0, sel_flat, weighted_grad)
        seg_reprs = seg_reprs.index_add(0, sel_flat, hidden[valid_token].float())

    active_tokens = active_tokens.view(batch, max_segments)
    seg_grads = seg_grads.view(batch, max_segments, hidden_dim)
    denom = active_tokens.clamp_min(1).to(torch.float32).unsqueeze(-1)
    seg_reprs = seg_reprs.view(batch, max_segments, hidden_dim) / denom

    grad_norms = seg_grads.detach().norm(dim=-1)
    repr_norms = seg_reprs.detach().norm(dim=-1)
    seg_valid = active_tokens.gt(0) & grad_norms.gt(1e-12) & repr_norms.gt(1e-12)
    return seg_grads, seg_reprs, seg_valid, active_tokens


def semantic_transfer_and_similarity(
    target_grads: torch.Tensor,
    target_reprs: torch.Tensor,
    source: GradientMCPORecord,
    *,
    repr_center: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute detached gradient-transfer cosine kappa and differentiable repr cosine.

    When repr_center is provided (detached running EMA mean), both target and
    source segment representations are centered before projecting onto S^{H-1},
    removing LLM final-layer anisotropy while preserving zero radial gradient.
    """
    source_grads = source.segment_sketches.to(device=target_grads.device, dtype=torch.float32)
    with torch.no_grad():
        g_u = F.normalize(target_grads.detach().float(), p=2, dim=-1, eps=eps)
        g_v = F.normalize(source_grads.detach(), p=2, dim=-1, eps=eps)
        kappa = (g_u @ g_v.transpose(0, 1)).clamp(-1.0, 1.0)
    if source.segment_reprs is None:
        raise ValueError("semantic_transfer_and_similarity requires source.segment_reprs")
    source_reprs = source.segment_reprs.to(device=target_reprs.device, dtype=torch.float32)
    t_repr = target_reprs.float()
    s_repr = source_reprs.detach()
    if repr_center is not None:
        center = repr_center.detach().to(device=t_repr.device, dtype=torch.float32)
        t_repr = t_repr - center
        s_repr = s_repr - center
    z_u = F.normalize(t_repr, p=2, dim=-1, eps=eps)
    z_v = F.normalize(s_repr, p=2, dim=-1, eps=eps)
    repr_sim = (z_u @ z_v.transpose(0, 1)).clamp(-1.0, 1.0)
    return kappa, repr_sim


def joint_gradient_hypersphere_rank(
    grad_scores: torch.Tensor,
    repr_scores: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Standardized joint rank combining gradient alignment and centered hypersphere affinity."""
    g = grad_scores.detach().float()
    r = repr_scores.detach().float()
    if g.shape != r.shape:
        raise ValueError("grad_scores and repr_scores must have identical shapes")
    if g.numel() <= 1:
        return g + r
    g_std = g.std(unbiased=False).clamp_min(eps)
    r_std = r.std(unbiased=False).clamp_min(eps)
    return (g - g.mean()) / g_std + (r - r.mean()) / r_std


def grpo_active_coefficients(
    current_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    clip_low: float,
    clip_high: float,
    dual_clip: float,
    group_size: int,
    rollout_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the active clipped-GRPO coefficient used in segment factors."""

    log_ratio = (current_log_probs - old_log_probs).clamp(min=-20.0, max=20.0)
    ratio = log_ratio.exp()
    positive_active = advantages.ge(0) & ratio.le(1.0 + float(clip_high))
    negative_active = advantages.lt(0) & ratio.ge(1.0 - float(clip_low)) & ratio.le(float(dual_clip))
    active = (positive_active | negative_active) & response_mask.bool()
    response_length = response_mask.sum(dim=-1, keepdim=True).clamp_min(1).to(torch.float32)
    denominator = response_length * float(max(1, int(group_size)))
    coefficient = ratio * advantages.float() / denominator
    if rollout_weights is not None:
        detached_weights = rollout_weights.detach().float()
        if detached_weights.ndim == 1:
            detached_weights = detached_weights[:, None]
        coefficient = coefficient * detached_weights
    coefficient = coefficient * active.to(coefficient.dtype)
    return coefficient, active


def aggregate_segment_sketches(
    token_sketches: torch.Tensor,
    coefficients: torch.Tensor,
    segment_ids: torch.Tensor,
    *,
    max_segments: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sum weighted token-gradient sketches into disjoint segment factors."""

    if token_sketches.shape[:-1] != coefficients.shape or coefficients.shape != segment_ids.shape:
        raise ValueError("token sketches, coefficients, and segment ids must share [batch, response]")
    batch, _, sketch_dim = token_sketches.shape
    max_segments = max(1, int(max_segments))
    valid_token = segment_ids.ge(0) & coefficients.ne(0)
    flat_segment = (
        torch.arange(batch, device=segment_ids.device)[:, None] * max_segments
        + segment_ids.clamp_min(0)
    )
    output = token_sketches.new_zeros((batch * max_segments, sketch_dim))
    if bool(valid_token.any()):
        output = output.index_add(
            0,
            flat_segment[valid_token],
            token_sketches[valid_token] * coefficients[valid_token].unsqueeze(-1),
        )
    output = output.view(batch, max_segments, sketch_dim)
    active_tokens = torch.zeros(batch * max_segments, device=segment_ids.device, dtype=torch.long)
    if bool(valid_token.any()):
        active_tokens = active_tokens.index_add(
            0,
            flat_segment[valid_token],
            torch.ones_like(flat_segment[valid_token]),
        )
    active_tokens = active_tokens.view(batch, max_segments)
    segment_valid = active_tokens.gt(0) & output.detach().norm(dim=-1).gt(0)
    return output, segment_valid, active_tokens


def segment_interactions(target: torch.Tensor, source: GradientMCPORecord) -> torch.Tensor:
    """Return differentiable raw target-by-source gradient interactions."""

    source_sketch = source.segment_sketches.to(device=target.device, dtype=torch.float32)
    return target.float() @ source_sketch.transpose(0, 1)


def token_pair_attributions(
    target_tokens: torch.Tensor,
    source_tokens: torch.Tensor,
    *,
    score_mode: str = "cosine",
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decompose one signed segment-pair proxy into token contributions.

    Inputs are the GRPO-weighted output-gradient TensorSketch factors. The
    stopped segment-norm denominator matches ``segment_interaction_scores``.
    The two returned token arrays each sum to the same pair score, up to the
    float16 storage error of the optional logging cache.
    """
    if target_tokens.ndim != 2 or source_tokens.ndim != 2:
        raise ValueError("token factors must be rank-2 [tokens, sketch_dim]")
    if target_tokens.size(1) != source_tokens.size(1):
        raise ValueError("target and source sketch dimensions must match")
    if score_mode not in {"cosine", "raw"}:
        raise ValueError(f"unsupported score_mode={score_mode}")
    target = target_tokens.float()
    source = source_tokens.float()
    target_sum = target.sum(dim=0)
    source_sum = source.sum(dim=0)
    denominator = (
        (target_sum.norm() * source_sum.norm()).clamp_min(float(eps))
        if score_mode == "cosine" else target_sum.new_tensor(1.0)
    )
    target_contributions = target @ source_sum / denominator
    source_contributions = source @ target_sum / denominator
    return target_contributions, source_contributions, target_contributions.sum()


def segment_interaction_scores(
    target: torch.Tensor,
    source: GradientMCPORecord,
    *,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return raw transfer interactions and detached-norm cosine training scores.

    The raw score retains the first-order transfer interpretation. Dividing by
    a stopped positive norm product preserves its sign while placing the
    contrastive logit on a stable, dimensionless scale. Stopping the norm
    prevents the auxiliary loss from changing relation scores merely by
    shrinking or inflating target-sketch norms.
    """

    source_sketch = source.segment_sketches.to(device=target.device, dtype=torch.float32)
    target_float = target.float()
    raw = target_float @ source_sketch.transpose(0, 1)
    target_norm = target_float.detach().norm(dim=-1, keepdim=True)
    source_norm = source_sketch.detach().norm(dim=-1).unsqueeze(0)
    denominator = (target_norm * source_norm).clamp_min(float(eps))
    normalized = (raw / denominator).clamp(min=-1.0, max=1.0)
    return raw, normalized


def signed_top_fraction_masks(
    scores: torch.Tensor,
    keep_ratio: float,
    *,
    rank_scores: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select the strongest positive and negative scores independently.

    Sign filtering is performed first using ``scores``. When ``rank_scores`` is
    omitted, the positive side keeps the largest ``scores`` and the negative
    side keeps the largest negative magnitudes. When ``rank_scores`` is supplied,
    sign polarity still comes strictly from ``scores`` while within-polarity
    ranking uses ``rank_scores`` (descending on positives, ascending on negatives).
    """

    if scores.ndim != 1:
        raise ValueError("signed top-fraction selection expects a 1-D score tensor")
    keep_ratio = float(keep_ratio)
    if not 0.0 < keep_ratio <= 1.0:
        raise ValueError(f"keep_ratio must lie in (0, 1], got {keep_ratio}")
    detached = scores.detach()
    if rank_scores is not None:
        if rank_scores.shape != scores.shape:
            raise ValueError("rank_scores must match scores shape")
        rank_detached = rank_scores.detach()
    else:
        rank_detached = detached
    positive_ids = torch.nonzero(detached.gt(0), as_tuple=False).squeeze(-1)
    negative_ids = torch.nonzero(detached.lt(0), as_tuple=False).squeeze(-1)
    positive_mask = torch.zeros_like(detached, dtype=torch.bool)
    negative_mask = torch.zeros_like(detached, dtype=torch.bool)

    if positive_ids.numel():
        count = max(1, math.ceil(keep_ratio * int(positive_ids.numel())))
        ranked = torch.topk(rank_detached.index_select(0, positive_ids), k=count).indices
        positive_mask[positive_ids.index_select(0, ranked)] = True
    if negative_ids.numel():
        count = max(1, math.ceil(keep_ratio * int(negative_ids.numel())))
        ranked = torch.topk(-rank_detached.index_select(0, negative_ids), k=count).indices
        negative_mask[negative_ids.index_select(0, ranked)] = True
    return positive_mask, negative_mask


def split_readout_masks(
    reference_scores: torch.Tensor,
    training_scores: torch.Tensor,
    source_prompts: list[int | str],
    min_reference_score: float,
    pairs_per_polarity: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Choose hard, nonzero training pairs using signs from held-out anchor tokens."""
    train = training_scores.detach()
    reference = reference_scores.detach()
    usable = train.isfinite() & train.ne(0) & reference.isfinite()

    def select(eligible: torch.Tensor, descending: bool) -> list[int]:
        indices = torch.argsort(train.masked_fill(~eligible, -torch.inf if descending else torch.inf),
                                descending=descending, stable=True)
        selected = []
        seen_prompts = set()
        for index in indices[eligible[indices]].tolist():
            prompt = source_prompts[index]
            if prompt in seen_prompts:
                continue
            seen_prompts.add(prompt)
            selected.append(index)
            if len(selected) == pairs_per_polarity:
                break
        return selected

    positives = select(usable & reference.gt(min_reference_score), descending=False)
    negatives = select(usable & reference.lt(-min_reference_score), descending=True)
    positive_mask = torch.zeros_like(train, dtype=torch.bool)
    negative_mask = torch.zeros_like(train, dtype=torch.bool)
    positive_mask[positives] = True
    negative_mask[negatives] = True
    return positive_mask, negative_mask


def shuffle_selected_polarities(
    positives: torch.Tensor, negatives: torch.Tensor, offset: int, *, generator: torch.Generator | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reassign labels while preserving the chosen candidates and both label counts."""
    selected = positives | negatives
    labels = positives[selected]
    if labels.numel() < 2:
        return positives, negatives
    if generator is None:
        shuffled = labels.roll(1 + offset % (labels.numel() - 1))
        if torch.equal(labels, shuffled):
            shuffled = labels.roll(1)
    else:
        permutation = torch.randperm(labels.numel(), generator=generator).to(labels.device)
        shuffled = labels[permutation]
    shuffled_positives = torch.zeros_like(positives)
    shuffled_positives[selected] = shuffled
    return shuffled_positives, selected & ~shuffled_positives


def multi_positive_contrastive_loss(
    positive_logits: list[torch.Tensor],
    negative_logits: list[torch.Tensor],
    temperature: float,
    logit_scale: torch.Tensor | None = None,
    *,
    polarity_terms: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> torch.Tensor | None:
    """Compute InfoNCE and optionally expose each polarity's gradient path."""

    if not positive_logits or not negative_logits:
        return None
    denominator = max(float(temperature), 1e-6)
    if logit_scale is not None:
        denominator = denominator * logit_scale.detach().clamp_min(1e-12)
    positive = torch.stack(positive_logits) / denominator
    negative = torch.stack(negative_logits) / denominator
    log_positive = torch.logsumexp(positive, dim=0)
    log_all = torch.logsumexp(torch.cat([positive, negative]), dim=0)
    if polarity_terms is not None:
        # Keep both sets in the same softmax while isolating each gradient path.
        positive_term = torch.logsumexp(torch.cat([positive, negative.detach()]), dim=0) - log_positive
        negative_term = torch.logsumexp(torch.cat([positive.detach(), negative]), dim=0)
        polarity_terms.append((positive_term, negative_term))
    return log_all - log_positive


def polarity_gradient_metrics(positive: torch.Tensor, negative: torch.Tensor) -> dict[str, float]:
    """Measure the two last-hidden gradients and sum them directly in FP32."""
    moments = []
    for pos, neg in zip(
        positive.detach().reshape(-1).split(1_048_576),
        negative.detach().reshape(-1).split(1_048_576),
        strict=True,
    ):
        pos, neg = pos.float(), neg.float()
        combined = pos + neg
        moments.append(torch.stack((pos.dot(pos), neg.dot(neg), combined.dot(combined), pos.dot(neg))))
    pos_sq, neg_sq, combined_sq, dot = torch.stack(moments).sum(dim=0).tolist()
    pos_norm, neg_norm, combined_norm = math.sqrt(pos_sq), math.sqrt(neg_sq), math.sqrt(combined_sq)
    metrics = {
        "actor/mcpo_hidden_positive_grad_norm": pos_norm,
        "actor/mcpo_hidden_negative_grad_norm": neg_norm,
        "actor/mcpo_hidden_polarity_sum_norm": combined_norm,
    }
    sum_of_norms = pos_norm + neg_norm
    if sum_of_norms > 0 and math.isfinite(sum_of_norms) and math.isfinite(combined_norm):
        metrics["actor/mcpo_hidden_polarity_sum_to_sum_of_norms"] = min(1.0, combined_norm / sum_of_norms)
    norm_product = pos_norm * neg_norm
    if norm_product > 0 and math.isfinite(norm_product) and math.isfinite(dot):
        cosine = max(-1.0, min(1.0, dot / norm_product))
        metrics["actor/mcpo_hidden_positive_negative_cosine"] = cosine
        metrics["actor/mcpo_hidden_positive_negative_angle_deg"] = math.degrees(math.acos(cosine))
    return metrics


def prefill_response_indices(
    prompt_uids: list[str], source_ids: list[int], eligible: list[bool], limit: int,
) -> list[int]:
    """Prefer distinct active prompts across domains, with a fixed forward count on every rank."""
    buckets: dict[int, list[int]] = {}
    seen: set[str] = set()
    for index, (prompt, domain, active) in enumerate(zip(prompt_uids, source_ids, eligible, strict=True)):
        if active and prompt not in seen:
            buckets.setdefault(domain, []).append(index)
            seen.add(prompt)
    selected = []
    for depth in range(max(map(len, buckets.values()), default=0)):
        for domain in sorted(buckets):
            if depth < len(buckets[domain]):
                selected.append(buckets[domain][depth])
    selected = selected[:limit]
    # Repeating a rollout for padding does not add another bank record.
    padding_index = selected[0] if selected else 0
    return selected + [padding_index] * (limit - len(selected))


def select_balanced_records(
    records: list[GradientMCPORecord],
    *,
    target_uid: int,
    target_source_id: int,
    cross_domain: bool,
    limit: int,
    exclude_prompt_uid: int | str | None = None,
) -> list[GradientMCPORecord]:
    """Select recent records with round-robin domain balance."""

    eligible = [
        record
        for record in records
        if record.uid != int(target_uid)
        and (exclude_prompt_uid is None or record.prompt_uid != exclude_prompt_uid)
        and (
            (record.source_id != int(target_source_id))
            if cross_domain
            else (record.source_id == int(target_source_id))
        )
    ]
    buckets: dict[int, list[GradientMCPORecord]] = {}
    for record in sorted(eligible, key=lambda item: (item.step, item.uid), reverse=True):
        buckets.setdefault(int(record.source_id), []).append(record)
    chosen: list[GradientMCPORecord] = []
    depth = 0
    source_ids = sorted(buckets)
    while len(chosen) < max(1, int(limit)):
        added = False
        for source_id in source_ids:
            if depth < len(buckets[source_id]):
                chosen.append(buckets[source_id][depth])
                added = True
                if len(chosen) >= int(limit):
                    break
        if not added:
            break
        depth += 1
    return chosen


class GradientMCPOBank:
    """Per-domain FIFO bank of detached segment-gradient sketches."""

    def __init__(
        self, capacity_per_domain: int, max_age: int, candidates_per_scope: int, max_payload_bytes: int | None = None
    ):
        self.capacity_per_domain = max(1, int(capacity_per_domain))
        self.max_age = max(0, int(max_age))
        self.candidates_per_scope = max(1, int(candidates_per_scope))
        self.max_payload_bytes = max_payload_bytes
        self._records: dict[int, OrderedDict[int, GradientMCPORecord]] = {}

    def clear(self) -> None:
        self._records.clear()

    def _prune(self, step: int) -> None:
        for source_id in list(self._records):
            bucket = self._records[source_id]
            stale = [uid for uid, record in bucket.items() if step - record.step > self.max_age]
            for uid in stale:
                bucket.pop(uid, None)
            if not bucket:
                self._records.pop(source_id, None)

    def add(self, record: GradientMCPORecord) -> None:
        if self.max_payload_bytes is not None and record.payload_bytes > self.max_payload_bytes:
            return
        bucket = self._records.setdefault(int(record.source_id), OrderedDict())
        bucket.pop(int(record.uid), None)
        bucket[int(record.uid)] = record
        while len(bucket) > self.capacity_per_domain:
            bucket.popitem(last=False)
        if self.max_payload_bytes is not None:
            retained = sorted(
                (r for entries in self._records.values() for r in entries.values()),
                key=lambda r: (r.step, r.uid),
            )
            total = sum(r.payload_bytes for r in retained)
            for old in retained:
                if total <= self.max_payload_bytes:
                    break
                del self._records[old.source_id][old.uid]
                if not self._records[old.source_id]:
                    del self._records[old.source_id]
                total -= old.payload_bytes

    def records(self, step: int) -> list[GradientMCPORecord]:
        self._prune(step)
        return [record for bucket in self._records.values() for record in bucket.values()]

    def candidates(
        self,
        *,
        source_id: int,
        uid: int,
        step: int,
        cross_domain: bool,
        extra_records: list[GradientMCPORecord] | None = None,
        exclude_prompt_uid: int | str | None = None,
    ) -> list[GradientMCPORecord]:
        extras = list(extra_records or [])
        extra_uids = {record.uid for record in extras}
        records = extras + [record for record in self.records(step) if record.uid not in extra_uids]
        return select_balanced_records(
            records,
            target_uid=uid,
            target_source_id=source_id,
            cross_domain=cross_domain,
            limit=self.candidates_per_scope,
            exclude_prompt_uid=exclude_prompt_uid,
        )

    @property
    def size(self) -> int:
        return sum(len(bucket) for bucket in self._records.values())

    @property
    def segment_count(self) -> int:
        return sum(
            int(record.segment_valid.sum().item())
            for bucket in self._records.values()
            for record in bucket.values()
        )

    @property
    def domain_count(self) -> int:
        return len(self._records)
