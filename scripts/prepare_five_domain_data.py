#!/usr/bin/env python3
"""Validate and normalize five-domain VERL parquet datasets to the unified <think> envelope.

Expected directory layout:
    <data_root>/
      ├── Math/{train,test}.parquet
      ├── Code/{train,test}.parquet
      ├── Science/{train,test}.parquet
      ├── ToolUse/{train,test}.parquet
      └── Safety/{train,test}.parquet

Usage:
    python scripts/prepare_five_domain_data.py --data-root data/five_domain --normalize-science-think
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

DOMAINS = ["Math", "Code", "Science", "ToolUse", "Safety"]
SCIENCE_OLD_TAG = "<reasoning>...</reasoning>"
SCIENCE_NEW_TAG = "<think>...</think>"


def normalize_science_prompts(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Unify legacy `<reasoning>...</reasoning>` Science prompts to `<think>...</think>`."""
    updated = 0
    new_prompts = []
    for msgs in df["prompt"]:
        patched = []
        changed = False
        for m in msgs:
            item = dict(m)
            content = str(item.get("content", ""))
            if "<reasoning>" in content or "</reasoning>" in content:
                content = (
                    content.replace("<reasoning>", "<think>")
                    .replace("</reasoning>", "</think>")
                    .replace(SCIENCE_OLD_TAG, SCIENCE_NEW_TAG)
                )
                item["content"] = content
                changed = True
            patched.append(item)
        if changed:
            updated += 1
        new_prompts.append(patched)
    out = df.copy()
    out["prompt"] = new_prompts
    return out, updated


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit and normalize five-domain MCPO parquet datasets.")
    parser.add_argument("--data-root", type=Path, required=True, help="Root directory of five-domain parquets.")
    parser.add_argument(
        "--normalize-science-think",
        action="store_true",
        help="Rewrite any legacy <reasoning> delimiters in Science parquet prompts to <think>.",
    )
    args = parser.parse_args()

    for dom in DOMAINS:
        for split in ("train", "test"):
            pq = args.data_root / dom / f"{split}.parquet"
            if not pq.exists():
                print(f"[MISSING] {pq}")
                continue
            df = pd.read_parquet(pq)
            req_cols = {"prompt", "data_source", "reward_model"}
            missing = req_cols - set(df.columns)
            if missing:
                raise ValueError(f"{pq} missing required columns: {missing}")

            if args.normalize_science_think and dom == "Science":
                df, n_upd = normalize_science_prompts(df)
                if n_upd > 0:
                    df.to_parquet(pq, index=False)
                    print(f"[NORMALIZED] {pq}: updated {n_upd}/{len(df)} prompts to <think>...")
            sources = df["data_source"].value_counts().to_dict()
            print(f"[OK] {dom:7s} {split:5s}: {len(df):5d} rows | sources={sources}")


if __name__ == "__main__":
    main()
