"""A subprocess-based code runner that doesn't require Docker.

Designed as a drop-in for CodeRunner when the agent should execute
python locally (e.g. for the ReACT baseline against LM Studio when no
Docker daemon is available). Supports the same `run_code(code)` and
no-op persistent-session methods used by Baseline.

When isolate_network=True (default), every spawned python process is
launched with LD_PRELOAD pointing at /usr/local/lib/no_external_net.so,
so the model's tool calls can't curl out to the open internet — useful
for ruling out benchmark contamination.
"""
import os
import subprocess
import tempfile
import time
from pathlib import Path


class LocalCodeRunner:
    def __init__(self, safe_exec=True, persistent=False, session_timeout=3600,
                 worker_id=None, timeout=180,
                 isolate_network=True,
                 net_shim_path="/usr/local/lib/no_external_net.so"):
        self.safe_exec = safe_exec
        self.persistent = persistent           # noop here — no kernel mode
        self.session_timeout = session_timeout
        self.worker_id = worker_id
        self.timeout = timeout
        self.isolate_network = isolate_network
        self.net_shim_path = net_shim_path
        if isolate_network and not os.path.exists(net_shim_path):
            # Soft-fail — user can disable isolation. Loud warning so it's not silent.
            print(f"WARNING: net-shim not found at {net_shim_path}; running without network isolation")
            self.isolate_network = False

    # --- API methods Baseline expects ---

    def start_persistent_container(self):
        return True

    def stop_persistent_container(self):
        return True

    def is_container_running(self):
        return True

    def upload_file(self, local_path, container_path=None):
        return f"(local runner: {local_path} accessible in-place)"

    def download_file(self, container_path, local_path=None):
        return container_path

    def list_files(self, directory="."):
        return os.listdir(directory)

    def get_variable_value(self, variable_name):
        return "Error: LocalCodeRunner does not maintain a persistent kernel"

    def get_defined_variables(self):
        return []

    def check_session_timeout(self):
        return False

    def run_code(self, code, help=False, persistent=None):
        """Write code to a tempfile, execute with subprocess, return combined stdout+stderr."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", prefix="local_runner_", delete=False
        ) as f:
            f.write(code)
            path = f.name
        env = os.environ.copy()
        if self.isolate_network:
            existing = env.get("LD_PRELOAD", "")
            env["LD_PRELOAD"] = (f"{self.net_shim_path}:{existing}"
                                 if existing else self.net_shim_path)
        try:
            proc = subprocess.run(
                ["python3", path],
                env=env, capture_output=True, text=True,
                timeout=self.timeout, check=False,
            )
            out = proc.stdout or ""
            err = proc.stderr or ""
            if err.strip():
                return f"{out}\n{err}".strip()
            return out.strip()
        except subprocess.TimeoutExpired:
            return f"Error: code timed out after {self.timeout}s"
        except Exception as e:
            return f"Error executing code: {e}"
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
