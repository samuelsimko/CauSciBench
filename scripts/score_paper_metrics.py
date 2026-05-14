"""Compute the EXACT CauSciBench paper metrics on a codex run:

  - MSA  : Method Selection Accuracy   (1[m̂ = m], using compile_results.standardize_method_name)
  - EA   : Effect Accuracy at 5%       (1[|τ̂-τ|/|τ| ≤ 0.05])
  - VSA  : Variable Selection Accuracy (|V̂ ∩ V| / |V|, separately for treatment, outcome, controls)
  - MRE  : Mean Relative Error         (mean |τ̂-τ|/|τ|, overall + split by correct/incorrect method)
  - CGA  : Code Generation Attempts    (approximated from codex stderr exec_command count)

Matches the definitions in §"Evaluation Metrics" of the paper.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/workspace/CauSciBench")
from causci_bench.compile_results import standardize_method_name


# ----------------------- helpers -----------------------

def norm_token(s):
    """Normalize a variable name for set membership."""
    if s is None:
        return None
    s = str(s).strip().lower()
    s = re.sub(r"\(.*?\)", "", s)         # drop parentheticals e.g. "treatment (age>=21)"
    s = re.sub(r"[^a-z0-9_]+", "_", s)    # punctuation -> underscore
    s = s.strip("_")
    return s or None


def parse_truth_set(s):
    """Parse a ground-truth variable string (single or comma-sep) into a set of canonical tokens."""
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return set()
    if isinstance(s, str):
        toks = [t for t in (norm_token(t) for t in s.split(",")) if t]
        return set(toks)
    if isinstance(s, (list, tuple, set)):
        return {t for t in (norm_token(x) for x in s) if t}
    return set()


def parse_pred_set(v):
    """Same as parse_truth_set but for a model-emitted field (which may be a list, a string, or None)."""
    if v is None:
        return set()
    if isinstance(v, (list, tuple, set)):
        return {t for t in (norm_token(x) for x in v) if t}
    if isinstance(v, str):
        toks = [t for t in (norm_token(t) for t in v.split(",")) if t]
        return set(toks)
    return set()


def rescue_from_text(text):
    """Rescue method/effect/treatment/outcome from free text when no JSON block was emitted."""
    out = {}
    m = re.search(r"(?im)^\s*(?:method|methodology|approach)\s*[:\-]\s*(.+?)$", text)
    if m: out["method"] = m.group(1).strip(" .*`")
    for p in [
        r"(?i)\*\*causal effect\*\*[^\d\-]*?(-?\d+\.?\d*)",
        r"(?i)causal effect[^\d\-]{0,30}(-?\d+\.?\d*)",
        r"(?i)treatment effect[^\d\-]{0,30}(-?\d+\.?\d*)",
    ]:
        m = re.search(p, text)
        if m:
            try:
                out["causal_effect"] = float(m.group(1))
                break
            except ValueError:
                pass
    return out


def count_exec_calls(stderr):
    """Approximate codex's 'code generation attempts' by counting bash exec invocations."""
    return len(re.findall(r"^exec\b", stderr, re.MULTILINE))


# ----------------------- per-query scoring -----------------------

def score_row(meta, run_row):
    fr = (run_row.get("final_result") or {}).copy()
    if fr.get("method") is None or fr.get("causal_effect") is None:
        fr.update({k: v for k, v in rescue_from_text(run_row.get("stdout","")).items()
                   if fr.get(k) is None})

    # --- ground truth ---
    truth_method = standardize_method_name(meta["method"])
    truth_effect = meta["effect"]
    truth_T = parse_truth_set(meta.get("treatment_var"))
    truth_O = parse_truth_set(meta.get("outcome_var"))
    truth_C = parse_truth_set(meta.get("control_variables"))

    # --- prediction ---
    pred_method = standardize_method_name(fr.get("method"))
    try:
        pred_effect = float(fr.get("causal_effect"))
    except (TypeError, ValueError):
        pred_effect = None
    pred_T = parse_pred_set(fr.get("treatment_variable"))
    pred_O = parse_pred_set(fr.get("outcome_variable"))
    pred_C = parse_pred_set(fr.get("covariates"))

    msa  = int(pred_method == truth_method) if isinstance(pred_method, str) else 0

    if pred_effect is None or truth_effect in (None, 0):
        rel_err = math.nan
        ea = 0
    else:
        rel_err = abs(pred_effect - truth_effect) / abs(truth_effect)
        ea = int(rel_err <= 0.05)

    def overlap(truth, pred):
        if not truth:           # nothing required (or NaN) — paper formula divides by |V|;
            return math.nan     #     report NaN to exclude from the per-class mean
        return len(truth & pred) / len(truth)

    vsa_T = overlap(truth_T, pred_T)
    vsa_O = overlap(truth_O, pred_O)
    vsa_C = overlap(truth_C, pred_C)

    cga = count_exec_calls(run_row.get("stderr",""))

    return {
        "idx": run_row["idx"],
        "truth_method": truth_method,
        "pred_method":  pred_method,
        "method_match": msa,
        "truth_effect": truth_effect,
        "pred_effect":  pred_effect,
        "rel_err":      rel_err,
        "ea_5pct":      ea,
        "vsa_treatment": vsa_T,
        "vsa_outcome":   vsa_O,
        "vsa_control":   vsa_C,
        "code_gen_attempts": cga,
        "elapsed_s": run_row.get("elapsed_s"),
    }


# ----------------------- run -----------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/workspace/CauSciBench/runs/codex_qrdata_27b")
    ap.add_argument("--metadata", default="/workspace/CauSciBench/data/metadata_json/qrdata.json")
    args = ap.parse_args()

    meta = json.load(open(args.metadata))
    runs = {}
    for p in sorted(Path(args.dir).glob("queries/q*.json")):
        r = json.load(open(p))
        runs[r["idx"]] = r

    rows = [score_row(meta[i], runs[i]) for i in sorted(runs)]
    df = pd.DataFrame(rows)
    out = Path(args.dir) / "paper_metrics.csv"
    df.to_csv(out, index=False)

    n = len(df)
    msa = df["method_match"].mean() * 100
    ea  = df["ea_5pct"].mean() * 100
    vsa_T = df["vsa_treatment"].mean(skipna=True) * 100
    vsa_O = df["vsa_outcome"].mean(skipna=True) * 100
    vsa_C = df["vsa_control"].mean(skipna=True) * 100
    cga = df["code_gen_attempts"].mean()
    mre_overall = df["rel_err"].mean(skipna=True) * 100
    mre_correct = df.loc[df["method_match"]==1, "rel_err"].mean(skipna=True) * 100
    mre_incor   = df.loc[df["method_match"]==0, "rel_err"].mean(skipna=True) * 100

    print(f"# Run: {args.dir}")
    print(f"# n = {n} queries (QRData)\n")
    print(f"## Paper metrics — Qwen3.5-27B + codex (single prompting strategy, isolated)\n")
    print(f"  Method Selection Accuracy  (MSA)         : {msa:6.2f}")
    print(f"  Effect Accuracy at 5%      (EA)          : {ea:6.2f}")
    print(f"  Treatment Var Sel. Acc.    (VSA-T)       : {vsa_T:6.2f}")
    print(f"  Outcome   Var Sel. Acc.    (VSA-O)       : {vsa_O:6.2f}")
    print(f"  Control   Var Sel. Acc.    (VSA-C)       : {vsa_C:6.2f}")
    print(f"  Code Generation Attempts   (avg)         : {cga:6.2f}")
    print(f"  Mean Relative Error        (MRE all)     : {mre_overall:6.2f}")
    print(f"  MRE (Correct method)                     : {mre_correct:6.2f}")
    print(f"  MRE (Incorrect method)                   : {mre_incor:6.2f}")
    print(f"  Δ MRE  (Incorrect − Correct)             : {mre_incor - mre_correct:+6.2f}")
    print(f"\nWrote per-query metrics to {out}")


if __name__ == "__main__":
    main()
