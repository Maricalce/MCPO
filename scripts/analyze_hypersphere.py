#!/usr/bin/env python3
"""Analyze unit-hypersphere unfolding (cone R1, contrast margin, 5-fold domain separability).

Expects `.npz` representation snapshots containing:
  - `repr_raw`: float32 array [N, H] of pooled reasoning-segment hidden vectors
  - `domain_ids`: int64 array [N] in {0..4} (Math, Code, ToolUse, Science, Safety)

Usage:
    python scripts/analyze_hypersphere.py --snapshots step0.npz step300.npz --ref step300.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score


def balanced_centroid_whitened_frame(repr_raw: np.ndarray, domain_ids: np.ndarray):
    """Build a domain-balanced centroid and 2D whitened projection frame on S^1."""
    doms = np.unique(domain_ids)
    centroids = np.stack([repr_raw[domain_ids == d].mean(axis=0) for d in doms], axis=0)
    mu = centroids.mean(axis=0)
    xc = repr_raw - mu
    norms = np.linalg.norm(xc, axis=1, keepdims=True).clip(min=1e-8)
    z = xc / norms

    dom_means = np.stack([z[domain_ids == d].mean(axis=0) for d in doms], axis=0)
    _, s_vals, vt = np.linalg.svd(dom_means - dom_means.mean(axis=0, keepdims=True), full_matrices=False)
    basis = vt[:2].T  # [H, 2]
    scales = s_vals[:2].clip(min=1e-6)
    return mu, basis, scales


def evaluate_snapshot(npz_path: Path, frame) -> dict[str, float]:
    data = np.load(npz_path)
    x = data["repr_raw"].astype(np.float64)
    y = data["domain_ids"].astype(np.int64)
    mu, basis, scales = frame

    xc = x - mu
    z = xc / np.linalg.norm(xc, axis=1, keepdims=True).clip(min=1e-8)

    # 2D angular resultant length R1 (lower = more uniform 360-deg coverage)
    proj = (z @ basis) / scales
    proj = proj / np.linalg.norm(proj, axis=1, keepdims=True).clip(min=1e-8)
    r1_global = float(np.linalg.norm(proj.mean(axis=0)))

    # 5-fold linear domain separability in full S^{H-1}
    clf = LogisticRegression(max_iter=500, C=1.0)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    dom_acc = float(cross_val_score(clf, z, y, cv=cv).mean())

    # Pairwise l2 separation between same-domain vs cross-domain pairs (sampled)
    rng = np.random.default_rng(42)
    idx = rng.choice(len(z), size=min(1000, len(z)), replace=False)
    zs, ys = z[idx], y[idx]
    sq = np.maximum(0.0, 2.0 - 2.0 * (zs @ zs.T))
    dist = np.sqrt(sq)
    triu = np.triu_indices(len(zs), k=1)
    same = ys[triu[0]] == ys[triu[1]]
    pos_l2 = float(dist[triu][same].mean())
    neg_l2 = float(dist[triu][~same].mean())

    return {
        "n_segments": float(len(z)),
        "cone_R1": r1_global,
        "domain_acc_5fold": dom_acc * 100.0,
        "same_domain_l2": pos_l2,
        "cross_domain_l2": neg_l2,
        "l2_gap": neg_l2 - pos_l2,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze MCPO unit-hypersphere geometry snapshots.")
    parser.add_argument("--snapshots", type=Path, nargs="+", required=True)
    parser.add_argument("--ref", type=Path, required=True, help="Reference snapshot defining the shared whitened frame.")
    args = parser.parse_args()

    ref_data = np.load(args.ref)
    frame = balanced_centroid_whitened_frame(
        ref_data["repr_raw"].astype(np.float64),
        ref_data["domain_ids"].astype(np.int64),
    )

    print(f"{'Snapshot':24s} | {'N':>5s} | {'Cone R1':>7s} | {'DomAcc%':>7s} | {'Same l2':>7s} | {'Cross l2':>8s}")
    print("-" * 74)
    for sp in args.snapshots:
        m = evaluate_snapshot(sp, frame)
        print(
            f"{sp.name:24s} | {int(m['n_segments']):5d} | {m['cone_R1']:7.3f} | "
            f"{m['domain_acc_5fold']:6.2f}% | {m['same_domain_l2']:7.3f} | {m['cross_domain_l2']:8.3f}"
        )


if __name__ == "__main__":
    main()
