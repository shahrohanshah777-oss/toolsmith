"""Generate the Kaggle and Colab launcher notebooks for the Phase 0 T4 probe.

The notebooks are thin launchers: clone the repo at COMMIT, install pinned requirement files, run
`toolsmith.probe` modules, save results. Both are generated from this script so they stay in sync.

    python notebooks/_build.py <commit-sha>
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


def settings(commit: str) -> str:
    return f'''
# --- settings -------------------------------------------------------------------
REPO_URL = "{REPO}"
COMMIT = "{commit}"   # the code and requirement pins this probe measures
MODELS = ["Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-0.8B", "Qwen/Qwen3-1.7B"]
STAGE_TIMEOUT_S = 45 * 60
'''


HELPERS = '''
import os, subprocess, sys, threading, pathlib, shutil, json

def stream(cmd, timeout=None):
    """Run a command, streaming its output into this cell. Returns the exit code."""
    print("$", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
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

def pip_install(*args):
    """Install pinned requirements. Stops the notebook with pip's own error if it fails."""
    code = stream([sys.executable, "-m", "pip", "install", "--progress-bar", "off", *args])
    if code != 0:
        raise RuntimeError(f"pip install failed (exit {code}); the reason is in the output above.")

def run(*args, timeout=STAGE_TIMEOUT_S):
    """Run one probe stage in its own process. A failing or hanging stage is recorded in its
    JSON result and the notebook moves on to the next stage."""
    code = stream([sys.executable, "-u", "-m", *args], timeout=timeout)
    print("exit code", code, flush=True)
    after_stage()

def summary():
    for p in sorted(pathlib.Path("results/phase0/t4_probe").rglob("*.json")):
        r = json.loads(p.read_text())
        if "stage" in r:
            err = f"  ERROR: {r['error'].splitlines()[0][:120]}" if r.get("error") else ""
            print(f"{r['model']:20} {p.stem:18} ok={r['ok']!s:5} s/step={r['seconds_per_step_median']} "
                  f"peak_GB={r['peak_gpu_memory_gb']} dtype={r['model_dtype']} "
                  f"tok/s={r['tokens_per_second']}{err}")
'''


def clone(repo_dir: str) -> str:
    return f'''
REPO_DIR = "{repo_dir}"
if not pathlib.Path(REPO_DIR, "pyproject.toml").exists():
    subprocess.run(["git", "clone", "-q", REPO_URL, REPO_DIR], check=True)
    subprocess.run(["git", "-C", REPO_DIR, "checkout", "-q", COMMIT], check=True)
os.chdir(REPO_DIR)
print("code at", subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # single-T4 measurements: what training and serving use
os.environ["TQDM_MININTERVAL"] = "30"     # keep progress bars from flooding the cell
'''


TRAIN = '''
# 1. Training stack (pinned in requirements-gpu-train.txt): Unsloth, 16-bit LoRA, no vLLM.
pip_install("-r", "requirements-gpu-train.txt")
pip_install("--no-deps", "-e", ".")
run("toolsmith.probe.t4_feasibility", "--stage", "env", "--out", "results/phase0/t4_probe/train_env")
for model in MODELS:
    run("toolsmith.probe.t4_feasibility", "--stage", "sft", "--model", model)
    run("toolsmith.probe.t4_feasibility", "--stage", "grpo", "--model", model)
summary()
'''

ROLLOUT = '''
# 2. GRPO with vLLM rollouts through Unsloth. vllm==0.33.0 is the newest that co-installs with
# Unsloth (requirements-gpu-rollout.txt). Unsloth's docs say only the standard-attention model
# supports this; all three are tried and failures are recorded.
pip_install("-r", "requirements-gpu-rollout.txt")
run("toolsmith.probe.t4_feasibility", "--stage", "env", "--out", "results/phase0/t4_probe/rollout_env")
for model in MODELS:
    run("toolsmith.probe.t4_feasibility", "--stage", "grpo", "--model", model, "--fast-inference")
summary()
'''

SERVE = '''
# 3. Serving with native tool calling: vllm==0.34.0 (has the T4 fix for Qwen3.5). It upgrades
# transformers beyond Unsloth's cap, so it is installed last; no Unsloth stage runs after it.
pip_install("-r", "requirements-gpu-serve.txt")
run("toolsmith.probe.t4_feasibility", "--stage", "env", "--out", "results/phase0/t4_probe/serve_env")
for model in MODELS:
    run("toolsmith.probe.vllm_serve", "--model", model, timeout=40 * 60)
summary()
'''

FREEZE = '''
with open("results/phase0/t4_probe/pip_freeze.txt", "w") as f:
    subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f)
'''

COMMON_INTRO = """
Measures LoRA SFT and GRPO speed and memory, and vLLM tool-calling serving, for the candidate base \
models on a free T4. All logic lives in `toolsmith/probe/`; this notebook only clones the repo at a \
pinned commit, installs the pinned `requirements-gpu-*.txt` files, runs the modules and saves results.

Three steps, each in its own cell: (1) training stack: SFT and GRPO per model; (2) GRPO with vLLM \
rollouts; (3) vLLM serving. Each stage runs in its own process with a timeout, so one failure \
doesn't stop the rest; failures are recorded as results, not hidden. Expected GPU time: about \
2–3 hours.
"""


def build(path: Path, cells: list[dict[str, object]], colab: bool) -> None:
    meta: dict[str, object] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    if colab:
        meta |= {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}}
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i}"
    nb = {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}
    path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")


def main(commit: str) -> None:
    build(HERE / "00_t4_probe.ipynb", [
        md("# Phase 0: T4 feasibility probe (Kaggle launcher)\n" + COMMON_INTRO + """
**Kaggle settings:** Accelerator **GPU T4 x2**, Internet **on**. Optional secret: `HF_TOKEN` (the \
models are public; it only raises download rate limits).

**Output:** `/kaggle/working/t4_probe.zip`. Download it and unzip into `results/phase0/` in the repo.
A Colab version is `00_t4_probe_colab.ipynb`.
"""),
        code(settings(commit)),
        code(HELPERS + '''
def after_stage():
    pass  # Kaggle keeps /kaggle/working as notebook output; nothing extra to save
'''),
        code(clone("/kaggle/working/toolsmith") + '''
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception as exc:
    print("No HF_TOKEN secret (fine for public models):", type(exc).__name__)
'''),
        code(TRAIN), code(ROLLOUT), code(SERVE),
        code(FREEZE + '''
shutil.make_archive("/kaggle/working/t4_probe", "zip", "results/phase0", "t4_probe")
print("Download /kaggle/working/t4_probe.zip from the Output tab.")
'''),
    ], colab=False)

    build(HERE / "00_t4_probe_colab.ipynb", [
        md("# Phase 0: T4 feasibility probe (Colab launcher)\n" + COMMON_INTRO + """
**Before running:** Runtime → Change runtime type → **T4 GPU**. Then Runtime → Run all, and allow \
Google Drive access when asked. Optional secret: `HF_TOKEN` in the 🔑 Secrets panel (notebook access on).

**Saved after every stage** to `MyDrive/toolsmith/t4_probe/`, because free Colab sessions can \
disconnect. Keep the tab open. If the session dies, Run all again; to skip finished work, remove \
finished models from `MODELS`.

**Output:** a `t4_probe.zip` download at the end (also on Drive). Unzip into `results/phase0/` in the repo.
"""),
        code(settings(commit) + '''
SAVE_TO_DRIVE = True
DRIVE_DIR = "/content/drive/MyDrive/toolsmith/t4_probe"
'''),
        code(HELPERS + '''
def after_stage():
    """Copy results to Drive after each stage, so a disconnect loses at most one stage."""
    if SAVE_TO_DRIVE and pathlib.Path("results/phase0/t4_probe").exists():
        shutil.copytree("results/phase0/t4_probe", DRIVE_DIR, dirs_exist_ok=True)
'''),
        code('''
import torch
assert torch.cuda.is_available(), "No GPU: Runtime -> Change runtime type -> T4 GPU, then Run all again."
print("GPU:", torch.cuda.get_device_name(0), "| Python", sys.version.split()[0])
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    pathlib.Path(DRIVE_DIR).mkdir(parents=True, exist_ok=True)
try:
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
except Exception as exc:
    print("No HF_TOKEN secret (fine for public models):", type(exc).__name__)
'''),
        code(clone("/content/toolsmith")),
        code(TRAIN), code(ROLLOUT), code(SERVE),
        code(FREEZE + '''
after_stage()
shutil.make_archive("/content/t4_probe", "zip", "results/phase0", "t4_probe")
from google.colab import files
files.download("/content/t4_probe.zip")
'''),
    ], colab=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
