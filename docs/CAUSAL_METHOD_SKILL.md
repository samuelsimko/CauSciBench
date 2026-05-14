# Causal-method skill — distilling CAIS for codex+qwen

A reference for adding a causal-inference "skill" on top of the codex baseline in
this repo, so a smaller local model (e.g. Qwen3.5-27B on LM Studio) can match
the method-selection accuracy of the API frontier models without internet
access.

The content here is **distilled from the Causal AI Scientist (CAIS) repo**
(`/workspace/CauSciBench/causal-agent`), which is the framework the
CauSciBench authors built. CAIS uses an explicit rule-based decision tree
plus per-method validators and estimator wrappers — exactly the pieces a
free-form ReACT agent struggles to reproduce on its own.

The Han et al. "Causal Agent" paper (arXiv:2408.06849) takes a similar
"LLM + tools" approach but with fewer methods (mostly causal-discovery /
LinearDML for effects) and a ReAct-only planner. CAIS is the better
template for our purposes because it covers OLS / IV / RDD / DiD / PSM /
PSW / backdoor / frontdoor — the same method set that QRData scores on.

---

## 1. CAIS pipeline (the components we'd want)

CAIS orchestrates ten sequential stages in `cais/agent.py`:

| # | Stage | What it does | Source |
|---|---|---|---|
| 1 | **Input parsing** | Query + path/DataFrame + description | `cais/components/input_parser.py` |
| 2 | **Dataset analysis** | Column types, missing values, distribution profiling, detection of temporal structure / discontinuities / candidate instruments | `cais/components/dataset_analyzer.py` |
| 3 | **Query interpretation** | LLM-based extraction of treatment, outcome, candidate covariates from the NL query | `cais/components/query_interpreter.py` |
| 4 | **Method selection** | **Rule-based decision tree** (this is the heart) | `cais/components/decision_tree.py` |
| 5 | **Controls selection** | Pick covariates to actually condition on | `cais/components/controls_selector.py` |
| 6 | **Method validation** | Run method-specific assumption checks; if they fail, exclude the method and re-enter the tree | `cais/components/assumption_checks.py`, `method_validator.py` |
| 7 | **Data cleaning** | Drop NaN, coerce dtypes, handle outliers, etc. | `cais/components/dataset_cleaner.py` |
| 8 | **Method execution** | Call the right Python library wrapper (see §3) | `cais/methods/<method>/estimator.py` |
| 9 | **Explanation generation** | LLM converts numerical output to plain English + statistical tests | `cais/components/explanation_generator.py` |
| 10 | **Output formatting** | Emit structured JSON (effect, CI, p-value, method, assumptions) | `cais/components/output_formatter.py` |

Stages 4 and 8 are the **deterministic** core. Stages 3, 5, 6 and 9 are
LLM-driven but each constrained to a narrow sub-task with a Pydantic
schema. That's why CAIS is robust where free-form ReACT isn't — most of
the pipeline isn't free-form.

---

## 2. The decision tree (`cais/components/decision_tree.py:150`)

This is the single most useful artifact for our skill. It's a rule-based
function that returns a ranked list of viable methods from dataset
properties — no LLM inside.

```
┌── is_rct == True ────────────────────────────────────────────────────────────┐
│   priority order: IV > OLS > diff-in-means                                   │
│   • instrument_var ≠ None and ≠ treatment   → INSTRUMENTAL_VARIABLE          │
│   • has covariates                          → LINEAR_REGRESSION (OLS)        │
│   • no covariates                           → DIFF_IN_MEANS                  │
└──────────────────────────────────────────────────────────────────────────────┘
┌── observational ─────────────────────────────────────────────────────────────┐
│   structural signals first:                                                  │
│   • has_temporal_structure and time_var   → DIFFERENCE_IN_DIFFERENCES        │
│   • running_var and cutoff_value          → REGRESSION_DISCONTINUITY         │
│                                                                              │
│   binary treatment (priority: IV > PSM > PSW > frontdoor > OLS):             │
│   • instrument_var                        → INSTRUMENTAL_VARIABLE            │
│   • covariates + overlap_score < 0.1      → PROPENSITY_SCORE_WEIGHTING       │
│   • covariates + overlap_score ≥ 0.1      → PROPENSITY_SCORE_MATCHING        │
│   • frontdoor_criterion                   → FRONTDOOR_ADJUSTMENT             │
│   • fallback                              → LINEAR_REGRESSION                │
│                                                                              │
│   non-binary treatment (priority: IV > frontdoor > OLS):                     │
│   • instrument_var                        → INSTRUMENTAL_VARIABLE            │
│   • frontdoor_criterion                   → FRONTDOOR_ADJUSTMENT             │
│   • fallback                              → LINEAR_REGRESSION                │
└──────────────────────────────────────────────────────────────────────────────┘
```

All branches that fire become candidates; the tree picks the one with the
lowest `priority_index` among the non-excluded set. If method validation
(stage 6) excludes the top pick later, the tree is re-entered with that
method blocked, so the same code drives the self-correction loop.

**Inputs the tree consumes** (filled by stages 2 & 3):
- `is_rct: bool`
- `treatment_variable_type: "binary" | "continuous" | …`
- `instrument_variable: str | None`
- `running_variable: str | None`, `cutoff_value: float | None`
- `has_temporal_structure: bool`, `time_variable: str | None`
- `frontdoor_criterion: bool`
- `covariates: list[str]`, `covariate_overlap_score: float | None`

---

## 3. Library/class map per method

What each estimator actually calls, distilled from
`cais/methods/<method>/estimator.py`:

| Method | Library / class | Notes |
|---|---|---|
| **OLS / Linear regression** | `statsmodels.api.OLS`, `statsmodels.formula.api.ols` | Reference-level for binary treatments inferred via LLM (`STATSMODELS_PARAMS_IDENTIFICATION_PROMPT_TEMPLATE`) |
| **Difference-in-means** | `statsmodels.formula.api.ols(y ~ treatment)` | Same as OLS without covariates |
| **DiD** | `statsmodels.formula.api.ols`, with `D × Post` two-way interaction | `cais/methods/difference_in_differences/utils.py` creates the `post` indicator; `diagnostics.validate_parallel_trends` checks the parallel-trends assumption |
| **RDD** | [`rdd`](https://github.com/evan-magnusson/rdd) package: `rdd.optimal_bandwidth`, `rdd.truncated_data`, `rdd.rdd(...)` | CAIS picks bandwidth automatically; falls back to a manual rule if the package's optimizer fails |
| **IV / 2SLS** | `statsmodels.sandbox.regression.gmm.IV2SLS`, with `dowhy.CausalModel` as a sanity-check refit | Can additionally be gated by the **IV-LLM** module (§4) |
| **Propensity-score matching** | `sklearn.neighbors.NearestNeighbors` on LR-fitted PS scores | `cais/methods/propensity_score/matching.py` |
| **Propensity-score weighting** | Manual IPW from `sklearn.linear_model.LogisticRegression` PS scores | `cais/methods/propensity_score/weighting.py` |
| **Backdoor adjustment** | `dowhy.CausalModel(...).estimate_effect(method_name="backdoor.linear_regression")` | `cais/methods/backdoor_adjustment/estimator.py` |
| **Frontdoor adjustment** | `dowhy.CausalModel` with `method_name="frontdoor.linear_regression"` | Same wrapper as backdoor |

Each estimator returns a uniform dict: `{effect, std_error, p_value,
confidence_interval, method, equation, assumptions_checked}`.

---

## 4. IV-LLM sub-module (`cais/iv_llm/`)

When the tree picks IV, CAIS optionally fires a hypothesizer/critic loop
to validate the instrument. Lifted from the "IV Co-Scientist" idea:

```
hypothesizer.py    ─ proposes candidate instruments from context + var names
confounder_miner.py ─ enumerates likely confounders of treatment↔outcome
critics/
  exclusion_critic.py   ─ argues why each candidate IV might violate the
                          exclusion restriction (Z → outcome only through T)
  independence_critic.py ─ argues why each candidate IV might fail the
                          independence assumption (Z ⊥ U)
```

A candidate IV survives only if both critics return "plausible". The
critics are role-played by separate LLM calls with strict instructions —
this is what the CauSciBench paper means by "agentic streams of thought
for causal discovery."

---

## 5. Implementation hints — three increasing-effort paths

These trade off engineering cost vs. faithfulness to CAIS.

### Path A — Static guidance file injected into the prompt (1–2 hours)

The simplest win and the one most likely to give the biggest jump in our
QRData numbers, because most of our errors are method-selection errors
on RCT-IHDP (IPW picked instead of OLS) and on the matching subset (OLS
picked instead of PS/matching).

1. Create `causci_bench/baselines/method_explanations.txt` (the path
   `query_formats.py:40` already references). Content:
   - The decision tree from §2, written as ~30 numbered rules
   - A "library + class" line per method (§3)
   - The `METHOD_ASSUMPTIONS` dict from `decision_tree.py:29-91` verbatim
   - A short worked example per method showing the call signature
2. Flip the default to `include_method_explanation=True` in
   `CausalQueryFormat.get_query_format` and `ReActFormat`, or expose
   `--method-explanation` on `run_baselines.py` and turn it on by default
   for `--api codex`.
3. **Estimated effort: ~2 hours.** No new code paths, no Python deps.

What this addresses:
- IPW-on-RCT defaults (the model would read "is_rct → OLS, not IPW")
- OLS-on-matching defaults
- Confused PSM vs PSW pick (the overlap-threshold rule is explicit)

### Path B — Standalone "decide" CLI tool that codex can shell out to (~1 day)

Wrap `cais.components.decision_tree.select_method` in a tiny CLI that
takes JSON in, JSON out:

```bash
echo '{"is_rct": false, "treatment_variable_type": "binary",
       "instrument_variable": null, "running_variable": "agecell",
       "cutoff_value": 21, "has_temporal_structure": false,
       "frontdoor_criterion": false, "covariates": ["age"]}' \
  | causci-decide
# → {"method": "regression_discontinuity_design",
#    "library": "rdd.rdd", "alternatives": [...],
#    "assumptions": ["continuity at cutoff", ...]}
```

Then in the codex prompt add a single line:

> "If unsure which method to use, run `causci-decide '<json>'` once after
> you've identified treatment/outcome/covariates. Pass the returned method
> to the corresponding library in §3."

The model now uses its tool-calling abilities (which it has) to consult a
deterministic oracle. Method choice becomes a tool result, not a guess.

**Effort**: copy `decision_tree.py` (it has no LangChain deps) and the
`METHOD_ASSUMPTIONS` dict, wrap in `argparse`/`click`, register on PATH.
No new Python deps required.

What this addresses (over Path A):
- The model doesn't have to *read* the decision tree, just *use* it. For
  smaller models that mis-apply branching rules, this is materially better.
- Deterministic decision = reproducible scores.

### Path C — Port the full CAIS pipeline as a codex tool-suite (~3–5 days)

Expose each CAIS component as a separate codex tool, chained:

```
tools available to codex:
  cais.analyze_dataset(path)       → DatasetAnalysis JSON
  cais.interpret_query(query, ds)  → Variables JSON
  cais.select_method(props)        → MethodInfo JSON
  cais.validate(method, df, vars)  → {ok: bool, excluded?: [methods]}
  cais.estimate(method, df, vars)  → effect estimate + SE + CI
  cais.explain(result, query)      → natural-language answer
```

The codex agent's job shrinks to *orchestrating* these tools — not
re-deriving the causal logic. This is essentially the CAIS pipeline with
codex replacing CAIS's hard-coded sequencer (and with our network-isolation
shim preserved).

**Effort**: most components in CAIS use LangChain + multiple LLM provider
configs; we'd strip those and reuse just the decision tree, the estimator
implementations, and the assumption checks. Plan ~3-5 days end-to-end.

What this addresses (over Path B):
- Variable identification, assumption checks, and validation feedback
  become deterministic too.
- The codex agent essentially becomes a thin shell, so its quality matters
  much less. Small open models would suffice.

---

## 6. Suggested next step on this branch

Path A is the highest-ROI starting point. Concretely:

```
causci_bench/baselines/method_explanations.txt   # new file (see §5 Path A)
causci_bench/baselines/codex_baseline.py         # default include_method_explanation=True
scripts/run_codex_qrdata.py                       # add flag for ablation
```

Run the full QRData (39 queries, ~90 min wallclock against Qwen3.5-27B
on LM Studio) twice: with and without the file. If MSA goes 51% → 70%+,
Path B is justified.

If Path B then shows a further bump, consider Path C for the final
"local-only frontier" headline number.

---

## References

- `cais/components/decision_tree.py` — the rule-based tree (lines 150-341)
- `cais/components/decision_tree.py:29-91` — `METHOD_ASSUMPTIONS` dict
- `cais/methods/*/estimator.py` — per-method library wrappers
- `cais/iv_llm/` — IV hypothesizer/critic sub-pipeline
- `cais/agent.py` — orchestration of all ten stages
- Han et al., *Causal Agent based on Large Language Model*, arXiv:2408.06849
