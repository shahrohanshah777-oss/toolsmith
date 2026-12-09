"""Generate the Phase 3 launcher notebook: untuned base model baseline on a free T4 (Colab).

Serves the base model with vLLM (native tool calling) and runs, in separate Python 3.12 envs so
their pins don't clash with vLLM's:
  - Planner-Bench Track A on test (once, CLAUDE.md §4.4) and dev, with `toolsmith-eval`;
  - Track B dev with the scripted user (deterministic; the LLM-user protocol comes later);
  - the BFCL regression sample with `toolsmith/eval/bfcl_runner.py`.
Results are copied to Google Drive after every stage and zipped at the end.

    python notebooks/_build_baseline.py <commit-sha>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = "https://github.com/shahrohanshah777-oss/toolsmith.git"
HERE = Path(__file__).parent


def md(s: str) -> dict[str, object]:
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s: str) -> dict[str, object]:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


INTRO = """
# Phase 3: base model baseline (Colab, T4)

Untuned `Qwen/Qwen3.5-2B` served with vLLM 0.34.0 and its native tool-call parser (`qwen3_coder`),
evaluated with exactly the benchmark's system prompt, tool schemas and decoding settings
(temperature 0, seed 3407, max 1,024 new tokens):

1. **Track A test** (160 cases, frozen; run once) and **Track A dev** (200 cases).
2. **Track B test** (50 tasks x 4 trials, for pass^k) and **Track B dev** (40 tasks) with the
   LLM simulated user: `Qwen3-4B-Instruct-2507` (GGUF Q4_K_M, pinned) on llama.cpp, on the same T4;
   plus Track B dev with the deterministic scripted user.
3. **BFCL** regression sample (50 per category, 5 non-live categories).

**Before running:** Runtime -> Change runtime type -> **T4 GPU**, then Runtime -> Run all and allow
Google Drive access. Results are saved to `MyDrive/toolsmith/baselines/` after every stage; runs
resume where they stopped if the session dies (Run all again). Expected time: about 1.5 hours,
most of it installs, the first vLLM start (one-time kernel build) and Track B.

**Output:** `baselines_<alias>.zip` (also on Drive). Unzip it into `results/baselines/` in the repo.
"""


def settings(commit: str) -> str:
    return f'''
REPO_URL = "{REPO}"
COMMIT = "{commit}"            # code, data and pins this baseline uses
MODEL = "Qwen/Qwen3.5-2B"
SERVED = "qwen3.5-2b"          # name the endpoint serves the model under
ALIAS = "qwen3.5-2b-base"      # results/baselines/<ALIAS>/
PORT = 8000
DRIVE_DIR = "/content/drive/MyDrive/toolsmith/baselines"
EXTRA_BODY = {{"chat_template_kwargs": {{"enable_thinking": False}}}}  # non-thinking, as everywhere
USER_PORT = 8081               # simulated user (llama.cpp), shares the T4 with vLLM (0.6 of memory)
USER_MODEL = "qwen3-4b-instruct-2507"
SERVE_CMD = [
    "vllm", "serve", MODEL, "--served-model-name", SERVED, "--dtype", "half", "--port", str(PORT),
    "--max-model-len", "16384", "--gpu-memory-utilization", "0.6", "--seed", "3407",
    "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder", "--language-model-only",
]
'''


HELPERS = '''
import json, os, pathlib, shutil, subprocess, sys, threading, time, urllib.request

def stream(cmd, timeout=None, env=None):
    """Run a command, streaming its output into this cell. Returns the exit code."""
    print("$", " ".join(map(str, cmd)), flush=True)
    p = subprocess.Popen(list(map(str, cmd)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1, env=env)
    reader = threading.Thread(target=lambda: [print(l, end="", flush=True) for l in p.stdout],
                              daemon=True)
    reader.start()
    try:
        p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        print(f"TIMEOUT after {timeout}s", flush=True)
    reader.join(10)
    return p.returncode

def must(cmd, **kw):
    code = stream(cmd, **kw)
    if code != 0:
        raise RuntimeError(f"command failed (exit {code}); the reason is in the output above.")

def save():
    """Copy results to Drive after each stage, so a disconnect loses at most one stage."""
    src = pathlib.Path("results/baselines") / ALIAS
    if src.exists():
        shutil.copytree(src, pathlib.Path(DRIVE_DIR) / ALIAS, dirs_exist_ok=True)

STAGE_SECONDS = {}

def stage(name, cmd, **kw):
    t0 = time.time()
    code = stream(cmd, **kw)
    STAGE_SECONDS[name] = round(time.time() - t0, 1)
    print(f"[{name}] exit {code}, {STAGE_SECONDS[name]} s", flush=True)
    save()
    return code
'''

SETUP = '''
import torch
assert torch.cuda.is_available(), "No GPU: Runtime -> Change runtime type -> T4 GPU, then Run all."
GPU = torch.cuda.get_device_name(0)
print("GPU:", GPU, "| Python", sys.version.split()[0])
from google.colab import drive
drive.mount("/content/drive")
pathlib.Path(DRIVE_DIR).mkdir(parents=True, exist_ok=True)
try:
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
except Exception as exc:
    print("No HF_TOKEN secret (fine for public models):", type(exc).__name__)

if not pathlib.Path("/content/toolsmith/pyproject.toml").exists():
    must(["git", "clone", "-q", REPO_URL, "/content/toolsmith"])
    must(["git", "-C", "/content/toolsmith", "checkout", "-q", COMMIT])
os.chdir("/content/toolsmith")
print("code at", subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout)
# Resume: bring back anything already saved on Drive for this alias.
if (pathlib.Path(DRIVE_DIR) / ALIAS).exists():
    shutil.copytree(pathlib.Path(DRIVE_DIR) / ALIAS, pathlib.Path("results/baselines") / ALIAS,
                    dirs_exist_ok=True)
'''

INSTALL = '''
# Server: vLLM 0.34.0 into the notebook's Python. Clients: two Python 3.12 venvs made with uv.
must([sys.executable, "-m", "pip", "install", "--progress-bar", "off", "-r", "requirements-gpu-serve.txt"])
must([sys.executable, "-m", "pip", "install", "-q", "uv"])
if not pathlib.Path("/content/evalenv/bin/python").exists():
    must(["uv", "venv", "-q", "-p", "3.12", "/content/evalenv"])
    must(["uv", "pip", "install", "-q", "-p", "/content/evalenv", "-r", "requirements.txt"])
    must(["uv", "pip", "install", "-q", "-p", "/content/evalenv", "--no-deps", "-e", "."])
if not pathlib.Path("/content/bfclenv/bin/python").exists():
    must(["uv", "venv", "-q", "-p", "3.12", "/content/bfclenv"])
    must(["uv", "pip", "install", "-q", "-p", "/content/bfclenv", "--torch-backend", "cpu",
          "-r", "requirements-bfcl.txt"])
if not pathlib.Path("/content/userenv/bin/python").exists():
    must(["uv", "venv", "-q", "-p", "3.12", "/content/userenv"])
    must(["uv", "pip", "install", "-q", "-p", "/content/userenv", "-r", "requirements-user-cuda.txt",
          "--index-strategy", "unsafe-best-match"])
must(["/content/userenv/bin/python", "toolsmith/eval/user_server.py", "download",
      "--models-dir", "/content/models"])  # verifies the pinned SHA-256
VLLM_VERSION = subprocess.run([sys.executable, "-c", "import vllm; print(vllm.__version__)"],
                              capture_output=True, text=True).stdout.strip()
print("vllm", VLLM_VERSION)
'''

SERVE = '''
def wait_for(url, proc, logfile, minutes):
    t0 = time.time()
    while True:
        try:
            urllib.request.urlopen(url, timeout=5)
            return round(time.time() - t0, 1)
        except Exception:
            if proc.poll() is not None:
                print(open(logfile).read()[-5000:])
                raise RuntimeError(f"server exited during startup; log tail above ({logfile})")
            if time.time() - t0 > minutes * 60:
                raise RuntimeError(f"{url} not healthy in {minutes} minutes")
            time.sleep(10)

# The simulated user starts first (small, fixed memory); vLLM then takes 0.6 of the GPU.
user_log = open("/content/user_server.log", "w")
user_server = subprocess.Popen(["/content/userenv/bin/python", "toolsmith/eval/user_server.py",
                                "serve", "--device", "gpu", "--port", str(USER_PORT),
                                "--models-dir", "/content/models"],
                               stdout=user_log, stderr=subprocess.STDOUT)
USER_STARTUP_S = wait_for(f"http://localhost:{USER_PORT}/v1/models", user_server,
                          "/content/user_server.log", 10)
print(f"user model ready after {USER_STARTUP_S} s")
log = open("/content/vllm_server.log", "w")
server = subprocess.Popen(SERVE_CMD, stdout=log, stderr=subprocess.STDOUT)
STARTUP_S = wait_for(f"http://localhost:{PORT}/health", server, "/content/vllm_server.log", 30)
print(f"vLLM healthy after {STARTUP_S} s")
META = json.dumps({"gpu": GPU, "engine": f"vllm {VLLM_VERSION}", "serve_cmd": " ".join(SERVE_CMD),
                   "platform": "colab", "startup_s": STARTUP_S,
                   "user_model": "unsloth/Qwen3-4B-Instruct-2507-GGUF Q4_K_M (pinned), llama.cpp GPU"})
'''

RUN = '''
EVAL = "/content/evalenv/bin/toolsmith-eval"
BASE = ["--endpoint", f"http://localhost:{PORT}/v1", "--model", SERVED,
        "--extra-body", json.dumps(EXTRA_BODY), "--meta", META]
out = f"results/baselines/{ALIAS}"
stage("trackA_test", [EVAL, *BASE, "--track", "A", "--data", "data/bench/track_a_test.jsonl",
                      "--out", f"{out}/trackA_test"])
stage("trackA_dev", [EVAL, *BASE, "--track", "A", "--data", "data/dev/track_a_dev.jsonl",
                     "--out", f"{out}/trackA_dev"])
USER = ["--user", "llm", "--user-endpoint", f"http://localhost:{USER_PORT}/v1",
        "--user-model", USER_MODEL, "--user-temperature", "1.0"]
stage("trackB_test", [EVAL, *BASE, "--track", "B", "--data", "data/bench/track_b_test.jsonl",
                      "--out", f"{out}/trackB_test", *USER, "--trials", "4"])
stage("trackB_dev", [EVAL, *BASE, "--track", "B", "--data", "data/dev/track_b_dev.jsonl",
                     "--out", f"{out}/trackB_dev", *USER, "--trials", "1"])
stage("trackB_dev_scripted", [EVAL, *BASE, "--track", "B", "--data", "data/dev/track_b_dev.jsonl",
                              "--out", f"{out}/trackB_dev_scripted", "--user", "scripted",
                              "--trials", "1"])
stage("bfcl", ["/content/bfclenv/bin/python", "toolsmith/eval/bfcl_runner.py", "--alias", ALIAS,
               "--model", SERVED, "--base-url", f"http://localhost:{PORT}/v1",
               "--per-category", "50", "--workdir", "/content/bfcl_work", "--out", f"{out}/bfcl"])
print(STAGE_SECONDS)
'''

FINISH = '''
server.terminate()
user_server.terminate()
shutil.copy("/content/vllm_server.log", f"results/baselines/{ALIAS}/vllm_server.log")
shutil.copy("/content/user_server.log", f"results/baselines/{ALIAS}/user_server.log")
(pathlib.Path("results/baselines") / ALIAS / "stages.json").write_text(json.dumps(
    {"stage_seconds": STAGE_SECONDS, "startup_s": STARTUP_S, "gpu": GPU, "commit": COMMIT}, indent=2))
save()
with open(f"results/baselines/{ALIAS}/pip_freeze.txt", "w") as f:
    subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f)
save()
shutil.make_archive(f"/content/baselines_{ALIAS}", "zip", "results/baselines", ALIAS)
from google.colab import files
files.download(f"/content/baselines_{ALIAS}.zip")
'''


def main(commit: str) -> None:
    cells = [md(INTRO), code(settings(commit)), code(HELPERS), code(SETUP), code(INSTALL),
             code(SERVE), code(RUN), code(FINISH)]  # fmt: skip
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i}"
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path = HERE / "03_baseline_base_colab.ipynb"
    path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path} pinned to {commit}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
