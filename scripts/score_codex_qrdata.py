"""Score the codex QRData run using the OFFICIAL repo scorer.

This:
  1. Reshapes our per-query JSON outputs into the exact format that
     causci_bench.compile_results.analyze_results() expects.
  2. Calls analyze_results() unmodified — same standardize_method_name(),
     same canonical buckets (ps/ols/iv/did/rdd/fd/glm/other) where
     matching and IPW both collapse to 'ps' as in the paper.
  3. Saves the resulting DataFrame as a CSV in the run directory.
  4. Prints accuracy + effect-error tables computed from that DataFrame.

Optional --rescue: text-extract method/effect for queries where the model
forgot the fenced ```json``` block, before scoring.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/workspace/CauSciBench")
from causci_bench.compile_results import analyze_results, standardize_method_name


def rescue_from_text(text):
    """When the model omitted the JSON block, try to recover method + effect."""
    out = {"method": None, "causal_effect": None}
    m = re.search(r"(?im)^\s*(?:method|methodology|approach)\s*[:\-]\s*(.+?)$", text)
    if m:
        out["method"] = m.group(1).strip(" .*`")
    # Bold-wrapped or labelled number
    pats = [
        r"(?i)\*\*causal effect\*\*[^\d\-]*?(-?\d+\.?\d*)",
        r"(?i)causal effect[^\d\-]{0,30}(-?\d+\.?\d*)",
        r"(?i)treatment effect[^\d\-]{0,30}(-?\d+\.?\d*)",
        r"(?i)\*\*(-?\d+\.?\d+)\*\*\s*(?:points|deaths|dollars|\$)",
    ]
    for p in pats:
        m = re.search(p, text)
        if m:
            try:
                out["causal_effect"] = float(m.group(1))
                break
            except (ValueError, IndexError):
                pass
    return out


def build_records(run_dir, rescue=True):
    """Reshape per-query JSONs into the list-of-dicts that analyze_results expects."""
    records = []
    rescued = []
    meta = json.load(open("/workspace/CauSciBench/data/metadata_json/qrdata.json"))
    by_idx = {i: q for i, q in enumerate(meta)}

    for p in sorted(Path(run_dir).glob("queries/q*.json")):
        r = json.load(open(p))
        idx = r["idx"]
        q = by_idx[idx]
        fr = (r.get("final_result") or {}).copy()

        if rescue and (fr.get("method") is None or fr.get("causal_effect") is None):
            recov = rescue_from_text(r.get("stdout", ""))
            if fr.get("method") is None:
                fr["method"] = recov.get("method")
            if fr.get("causal_effect") is None:
                fr["causal_effect"] = recov.get("causal_effect")
            rescued.append(idx)

        records.append({
            "query": q["query"],
            "paper_name": q.get("name", "QRData"),
            "method": q["method"],                   # ground truth
            "effect": q["effect"],                   # ground truth
            "dataset_path": q["dataset_path"],
            "result": {"final_result": {
                "method": fr.get("method"),
                "causal_effect": fr.get("causal_effect"),
            }},
        })
    return records, rescued


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/workspace/CauSciBench/runs/codex_qrdata_27b")
    ap.add_argument("--rescue", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    records, rescued_idx = build_records(args.dir, rescue=args.rescue)
    print(f"Loaded {len(records)} records "
          f"({len(rescued_idx)} rescued from text: {rescued_idx})\n")

    # === OFFICIAL SCORER ===
    df, errors = analyze_results(records)
    csv_path = Path(args.dir) / "scored_by_compile_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved scored DataFrame to {csv_path}\n")

    # === Accuracy table (computed from the official-scored DataFrame) ===
    print("## Method-selection accuracy")
    print("   (using compile_results.standardize_method_name; "
          "matching & IPW both map to 'ps')\n")
    fmt = "{:<10s} {:>3s}  {:>6s}  {:>10s}  {:>12s}  {:>12s}"
    print(fmt.format("truth", "n", "match", "rate", "median |err|", "median |rel|"))
    summary_rows = []
    overall_n = 0
    overall_match = 0
    for tb in sorted(df["method"].unique()):
        sub = df[df["method"] == tb]
        n = len(sub)
        match = int((sub["pred_method"] == tb).sum())
        abs_err = (sub["pred_effect"] - sub["effect"]).abs()
        rel_err = abs_err / sub["effect"].abs().replace(0, np.nan)
        med_abs = float(abs_err.median()) if abs_err.notna().any() else float("nan")
        med_rel = float(rel_err.median()) if rel_err.notna().any() else float("nan")
        print(fmt.format(tb, str(n), str(match),
                         f"{match/n:.1%}",
                         f"{med_abs:.4f}", f"{med_rel:.1%}"))
        summary_rows.append({"truth_bucket": tb, "n": n, "method_match": match,
                             "match_rate": match/n, "median_abs_err": med_abs,
                             "median_rel_err": med_rel})
        overall_n += n
        overall_match += match
    print(fmt.format("TOTAL", str(overall_n), str(overall_match),
                     f"{overall_match/overall_n:.1%}", "", ""))
    print()

    # === Confusion ===
    print("## Confusion (rows = ground-truth bucket, cols = predicted bucket)\n")
    confusion = pd.crosstab(df["method"], df["pred_method"],
                            dropna=False, margins=True)
    print(confusion.to_string())
    print()

    # === Predicted-method distribution ===
    print("## Predicted method distribution (canonicalized)\n")
    for m, c in df["pred_method"].fillna("nan").value_counts().items():
        print(f"   {m:<10s}  {c:>3d}")
    print()

    # === Effect-extraction failures ===
    n_no_effect = df["pred_effect"].isna().sum()
    print(f"Queries where pred_effect couldn't be parsed as float: {n_no_effect}/{len(df)}")
    if errors["query number"]:
        print("  errored queries:", errors["query number"])


if __name__ == "__main__":
    main()
