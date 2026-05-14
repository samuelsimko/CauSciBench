"""Run the full QRData split through CodexBaseline (codex CLI + local LM Studio).

Network isolation is on by default (LD_PRELOAD shim blocking non-loopback).
Per-query traces are saved to <out-dir>/q{idx}.json so a crash never loses work.
A summary JSON + a CSV with one row per query are written at the end.
"""
import argparse
import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, "/workspace/CauSciBench")
from causci_bench.baselines import CodexBaseline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen-3.5-27b")
    ap.add_argument("--provider", default="lmstudio")
    ap.add_argument("--out-dir", default="/workspace/CauSciBench/runs/codex_qrdata_27b")
    ap.add_argument("--per-query-timeout", type=int, default=900)
    ap.add_argument("--isolate-network", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--method-explanation", action=argparse.BooleanOptionalAction, default=False,
                    help="Inject method_explanations.txt (CAIS decision-tree + library map) into the prompt")
    ap.add_argument("--ids", type=int, nargs="*", default=None,
                    help="Subset of query indices (default: all 39)")
    ap.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir / "queries").mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    csv_path = out_dir / "summary.csv"

    meta = json.load(open("/workspace/CauSciBench/data/metadata_json/qrdata.json"))
    ids = args.ids if args.ids is not None else list(range(len(meta)))

    baseline = CodexBaseline(
        model=args.model,
        provider=args.provider,
        timeout=args.per_query_timeout,
        isolate_network=args.isolate_network,
        include_method_explanation=args.method_explanation,
    )

    summary = []
    t_total = time.time()
    for idx in ids:
        q = meta[idx]
        out_path = out_dir / "queries" / f"q{idx:02d}.json"
        if args.skip_existing and out_path.exists():
            print(f"[{idx:02d}] skip (already done)")
            summary.append(json.load(open(out_path)))
            continue

        ds = os.path.join(
            "/workspace/CauSciBench/data/qrdata",
            os.path.basename(q["dataset_path"]),
        )
        print(f"[{idx:02d}] {q['method']:<8s} | {q['query'][:90]}")

        t0 = time.time()
        try:
            r = baseline.answer(q["query"], ds, q["dataset_description"])
            fr = r.get("final_result") or {}
            elapsed = time.time() - t0
            row = {
                "idx": idx,
                "model": args.model,
                "isolated": args.isolate_network,
                "elapsed_s": round(elapsed, 1),
                "expected": {
                    "method": q.get("method"),
                    "effect": q.get("effect"),
                    "std_error": q.get("std_error"),
                    "treatment_var": q.get("treatment_var"),
                    "outcome_var": q.get("outcome_var"),
                    "is_significant": q.get("is_significant"),
                },
                "predicted_method": fr.get("method"),
                "predicted_effect": fr.get("causal_effect"),
                "predicted_sd": fr.get("standard_deviation"),
                "final_result": fr,
                "returncode": r.get("returncode"),
                "stdout": r.get("chat_history", [{}, {}])[-1].get("content", ""),
                "stderr": r.get("stderr", ""),
            }
            print(f"     -> ran in {elapsed:.1f}s | method={fr.get('method')!r} "
                  f"effect={fr.get('causal_effect')}")
        except Exception as e:
            elapsed = time.time() - t0
            print(f"     -> FAILED after {elapsed:.1f}s: {e}")
            row = {
                "idx": idx, "model": args.model,
                "elapsed_s": round(elapsed, 1),
                "error": str(e),
                "traceback": traceback.format_exc(),
                "expected": {"method": q.get("method"),
                             "effect": q.get("effect")},
            }

        with open(out_path, "w") as f:
            json.dump(row, f, indent=2)
        summary.append(row)

        # Update summary incrementally so we never lose progress
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

    # Final CSV
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "elapsed_s",
                    "expected_method", "expected_effect", "expected_se",
                    "predicted_method", "predicted_effect", "predicted_sd",
                    "abs_err", "rel_err"])
        for r in summary:
            if "error" in r:
                w.writerow([r["idx"], r.get("elapsed_s"),
                            r["expected"].get("method"), r["expected"].get("effect"),
                            "", "ERROR", "", "", "", ""])
                continue
            exp = r["expected"]["effect"]
            pred = r.get("predicted_effect")
            abs_err = ""
            rel_err = ""
            try:
                if exp is not None and pred is not None:
                    abs_err = abs(float(pred) - float(exp))
                    if abs(float(exp)) > 1e-9:
                        rel_err = abs_err / abs(float(exp))
            except (TypeError, ValueError):
                pass
            w.writerow([r["idx"], r.get("elapsed_s"),
                        r["expected"]["method"], exp, r["expected"].get("std_error"),
                        r.get("predicted_method"), pred, r.get("predicted_sd"),
                        abs_err, rel_err])

    print(f"\nDONE. Total wallclock: {(time.time()-t_total)/60:.1f} min")
    print(f"Per-query traces: {out_dir / 'queries'}/")
    print(f"Summary JSON:     {summary_path}")
    print(f"Summary CSV:      {csv_path}")


if __name__ == "__main__":
    main()
