"""Summarize a codex QRData run produced by run_codex_qrdata.py."""
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


METHOD_GROUPS = {
    "ols": ["linear regression", "ols", "ordinary least squares",
            "difference-in-means", "linear regression with control",
            "linear regression / difference-in-means", "glm",
            "generalized linear model"],
    "matching": ["matching", "propensity score", "psm",
                 "propensity score matching", "ipw",
                 "inverse probability weighting", "nearest neighbor"],
    "did": ["difference-in-differences", "diff-in-diff", "did", "did/two-way"],
    "rdd": ["regression discontinuity", "rdd"],
    "iv": ["instrumental variable", "instrumental variables", "iv",
           "two-stage least squares", "2sls", "tsls"],
    "frontdoor": ["frontdoor", "front-door"],
}


def canonical(method_text):
    if not method_text:
        return "?"
    t = method_text.lower()
    for k, kws in METHOD_GROUPS.items():
        for kw in kws:
            if kw in t:
                return k
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/workspace/CauSciBench/runs/codex_qrdata_27b")
    args = ap.parse_args()

    d = Path(args.dir)
    rows = [json.load(open(p)) for p in sorted(d.glob("queries/q*.json"))]
    n = len(rows)
    print(f"# Loaded {n} results from {d}/queries/\n")

    # Per-method accuracy
    by_truth = defaultdict(lambda: {"total":0, "method_match":0, "errors":[], "rel_errors":[]})
    by_pred  = Counter()
    failures = 0

    for r in rows:
        if "error" in r:
            failures += 1
            continue
        exp_method = r["expected"]["method"]
        pred_method = canonical(r.get("predicted_method"))
        by_pred[pred_method] += 1
        by_truth[exp_method]["total"] += 1
        # Method match: predicted family equals ground-truth family
        if pred_method == exp_method or (
            exp_method == "ols" and pred_method in ("ols", "matching")  # ols is the default; partial credit
        ):
            pass  # not awarded as match for partial
        if pred_method == exp_method:
            by_truth[exp_method]["method_match"] += 1
        # Error
        try:
            exp_eff = float(r["expected"]["effect"])
            pred_eff = float(r.get("predicted_effect"))
            err = abs(pred_eff - exp_eff)
            by_truth[exp_method]["errors"].append(err)
            if abs(exp_eff) > 1e-9:
                by_truth[exp_method]["rel_errors"].append(err / abs(exp_eff))
        except (TypeError, ValueError):
            pass

    # Print method confusion / accuracy
    print("## Method selection — predicted vs expected (per ground-truth method)")
    print(f"{'truth':<10s} {'n':>3s}  {'match':>5s}  {'match_rate':>10s}  {'median_abs_err':>15s}  {'median_rel_err':>15s}")
    total_match = 0
    total = 0
    for m in sorted(by_truth.keys()):
        b = by_truth[m]
        med = (sorted(b["errors"])[len(b["errors"])//2]
               if b["errors"] else float("nan"))
        rmed = (sorted(b["rel_errors"])[len(b["rel_errors"])//2]
                if b["rel_errors"] else float("nan"))
        print(f"{m:<10s} {b['total']:>3d}  {b['method_match']:>5d}  "
              f"{b['method_match']/b['total']:>10.1%}  {med:>15.4f}  {rmed:>15.2%}")
        total_match += b["method_match"]
        total += b["total"]
    print(f"{'TOTAL':<10s} {total:>3d}  {total_match:>5d}  {total_match/total:>10.1%}")
    print(f"\nfailures: {failures}/{n}")

    print(f"\n## Predicted method distribution")
    for m, c in by_pred.most_common():
        print(f"  {m:<10s} {c}")

    # Wallclock
    elapsed = [r.get("elapsed_s",0) for r in rows]
    print(f"\n## Timing")
    print(f"  total wallclock:  {sum(elapsed)/60:.1f} min ({sum(elapsed):.0f} s)")
    print(f"  mean per query:   {sum(elapsed)/max(len(elapsed),1):.1f} s")
    print(f"  median per query: {sorted(elapsed)[len(elapsed)//2]:.1f} s")


if __name__ == "__main__":
    main()
