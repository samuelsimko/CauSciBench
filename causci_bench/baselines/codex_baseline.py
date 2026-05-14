import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from .query_formats import CausalQueryFormat


FINAL_JSON_INSTRUCTIONS = """
After you finish the analysis, your LAST output to the terminal must be a single
fenced JSON block (starting with ```json and ending with ```) containing exactly
these keys (use null for any field that does not apply):

  - method: name of the primary causal inference method
  - causal_effect: numeric estimate of the causal effect
  - standard_deviation: standard error / SD of the estimate
  - treatment_variable
  - rct: true/false/null
  - outcome_variable
  - mediators
  - covariates: list of control variables / confounders
  - instrument_variable
  - running_variable
  - temporal_variable
  - statistical_test_results: short summary of p-values / CIs
  - explanation_for_model_choice
  - regression_equation

Output the JSON block as the very last thing in your final assistant message.
Do not add any text after the closing ``` of the JSON block.
"""


def _build_prompt(query, dataset_path, dataset_description,
                  include_method_explanation=False):
    fmt = CausalQueryFormat(query, dataset_path, dataset_description)
    base = fmt.get_query_format(
        include_method_explanation=include_method_explanation
    )["pre"][0]

    base = base.replace(
        "The code you output will be executed, and you will receive the output. "
        "Please make sure to output only one block of code, and make sure the code prints the result you are looking for at the end.\n"
        "Everything between your first code block: '```python' and '```' will be executed. "
        "If there is an error, you will have several attempts to correct the code.",
        "You have shell access and can run python files yourself to inspect the dataset and "
        "compute the causal effect. Iterate as needed until you have a result.",
    )
    return base + "\n" + FINAL_JSON_INSTRUCTIONS


def _extract_final_json(text):
    """Pull the last fenced ```json ... ``` block out of codex's output."""
    fence = re.findall(r"```json\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if not fence:
        fence = re.findall(r"```\s*(\{.*?\})\s*```", text, re.DOTALL)
    if not fence:
        m = re.search(r"\{[^{}]*\"method\"[^{}]*\}", text, re.DOTALL)
        if m:
            fence = [m.group(0)]
    if not fence:
        return {"error": "No JSON block found in codex output",
                "raw_response": text[-2000:]}
    try:
        return json.loads(fence[-1].strip())
    except json.JSONDecodeError as e:
        return {"error": f"Failed to decode JSON: {e}",
                "raw_response": fence[-1][:2000]}


class CodexBaseline:
    """A baseline that delegates a causal-analysis query to the codex CLI.

    Codex runs as an autonomous agent against an OpenAI-compatible local
    endpoint (LM Studio). We pass a single prompt with the query + dataset
    info, codex executes shell/python commands itself, and we parse the
    final fenced JSON block out of its terminal output.
    """

    def __init__(self, model="qwen-3.5-9b", provider="lmstudio",
                 codex_binary="codex", timeout=600, workdir=None,
                 isolate_network=False, net_shim_path=None,
                 include_method_explanation=False, **kwargs):
        if shutil.which(codex_binary) is None:
            raise RuntimeError(
                f"codex CLI '{codex_binary}' not found on PATH. "
                "Install with: npm install -g @openai/codex")
        self.model = model
        self.provider = provider
        self.codex_binary = codex_binary
        self.timeout = timeout
        self.workdir = workdir
        self.persistent = False
        self.conversation_history = []
        self.isolate_network = isolate_network
        self.net_shim_path = net_shim_path or "/usr/local/lib/no_external_net.so"
        self.include_method_explanation = include_method_explanation
        if self.isolate_network and not os.path.exists(self.net_shim_path):
            raise RuntimeError(
                f"Network-isolation shim not found at {self.net_shim_path}. "
                "Build it from causci_bench/baselines/no_external_net.c")

    # --- API parity helpers (called by run_baselines.py / scripts) -----------

    def start_persistent_session(self):
        return True

    def stop_persistent_session(self):
        return True

    def upload_file(self, local_path, container_path=None):
        # codex runs locally with full filesystem access -> nothing to do
        return f"(codex baseline runs locally; using {local_path} in-place)"

    # --- core entry point ---------------------------------------------------

    def answer(self, query, dataset_path, dataset_description="",
               qf=None, post_steps=False):
        prompt = _build_prompt(
            query, dataset_path, dataset_description,
            include_method_explanation=self.include_method_explanation,
        )

        workdir = self.workdir or tempfile.mkdtemp(prefix="codex_baseline_")
        Path(workdir).mkdir(parents=True, exist_ok=True)

        cmd = [
            self.codex_binary, "exec",
            "--oss", "--local-provider", self.provider,
            "-m", self.model,
            "--skip-git-repo-check",
            "--cd", workdir,
            prompt,
        ]

        env = os.environ.copy()
        env.setdefault("LMSTUDIO_API_KEY", "lm-studio")
        if self.isolate_network:
            existing = env.get("LD_PRELOAD", "")
            env["LD_PRELOAD"] = (
                f"{self.net_shim_path}:{existing}" if existing else self.net_shim_path
            )

        proc = subprocess.run(
            cmd, env=env, capture_output=True, text=True,
            timeout=self.timeout, check=False,
        )

        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        final_result = _extract_final_json(stdout)

        return {
            "query": query,
            "codes": [],
            "code_outputs": [],
            "chat_history": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": stdout},
            ],
            "retries": 0,
            "final_result": final_result,
            "stderr": stderr,
            "returncode": proc.returncode,
        }
