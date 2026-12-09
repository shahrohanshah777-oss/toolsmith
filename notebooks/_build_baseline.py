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
PLATFORM = "@@PLATFORM@@"
DRIVE_DIR = @@DRIVE_DIR@@
EXTRA_BODY = {{"chat_template_kwargs": {{"enable_thinking": False}}}}  # non-thinking, as everywhere
USER_PORT = 8081               # simulated user (llama.cpp): own GPU if there are two, else shared
USER_MODEL = "qwen3-4b-instruct-2507"
SERVE_CMD = [
    "vllm", "serve", MODEL, "--served-model-name", SERVED, "--dtype", "half", "--port", str(PORT),
    "--max-model-len", "16384", "--seed", "3407",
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
    """Colab: copy results to Drive after each stage, so a disconnect loses at most one stage.
    Kaggle: results already live in /kaggle/working, which is kept as notebook output."""
    src = pathlib.Path("results/baselines") / ALIAS
    if DRIVE_DIR and src.exists():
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

SETUP_COLAB = '''
import torch
assert torch.cuda.is_available(), "No GPU: Runtime -> Change runtime type -> T4 GPU, then Run all."
GPU = torch.cuda.get_device_name(0)
print("GPU:", GPU, "x", torch.cuda.device_count(), "| Python", sys.version.split()[0])
DRIVER = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                        capture_output=True, text=True).stdout.split()[0]
print("NVIDIA driver", DRIVER, "| preinstalled torch", torch.__version__, "CUDA", torch.version.cuda)
from google.colab import drive
drive.mount("/content/drive")
pathlib.Path(DRIVE_DIR).mkdir(parents=True, exist_ok=True)
try:
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
except Exception as exc:
    print("No HF_TOKEN secret (fine for public models):", type(exc).__name__)
'''

SETUP_KAGGLE = '''
import torch
assert torch.cuda.is_available(), "No GPU: Settings -> Accelerator -> GPU T4 x2, then Run all."
GPU = torch.cuda.get_device_name(0)
print("GPU:", GPU, "x", torch.cuda.device_count(), "| Python", sys.version.split()[0])
DRIVER = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                        capture_output=True, text=True).stdout.split()[0]
print("NVIDIA driver", DRIVER, "| preinstalled torch", torch.__version__, "CUDA", torch.version.cuda)
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception as exc:
    print("No HF_TOKEN secret (fine for public models):", type(exc).__name__)
'''

CLONE = '''
pathlib.Path("@@SCRATCH@@").mkdir(parents=True, exist_ok=True)
if not pathlib.Path("@@REPO_DIR@@/pyproject.toml").exists():
    must(["git", "clone", "-q", REPO_URL, "@@REPO_DIR@@"])
    must(["git", "-C", "@@REPO_DIR@@", "checkout", "-q", COMMIT])
os.chdir("@@REPO_DIR@@")
print("code at", subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout)
if DRIVE_DIR and (pathlib.Path(DRIVE_DIR) / ALIAS).exists():
    # Resume: bring back anything already saved on Drive for this alias.
    shutil.copytree(pathlib.Path(DRIVE_DIR) / ALIAS, pathlib.Path("results/baselines") / ALIAS,
                    dirs_exist_ok=True)
'''

INSTALL = '''
# Server: vLLM 0.34.0 into the notebook's Python. Clients: two Python 3.12 venvs made with uv.
must([sys.executable, "-m", "pip", "install", "--progress-bar", "off", "-r", "requirements-gpu-serve.txt"])
must([sys.executable, "-m", "pip", "install", "-q", "uv"])
if not pathlib.Path("@@SCRATCH@@/evalenv/bin/python").exists():
    must(["uv", "venv", "-q", "-p", "3.12", "@@SCRATCH@@/evalenv"])
    must(["uv", "pip", "install", "-q", "-p", "@@SCRATCH@@/evalenv", "-r", "requirements.txt"])
    must(["uv", "pip", "install", "-q", "-p", "@@SCRATCH@@/evalenv", "--no-deps", "-e", "."])
if not pathlib.Path("@@SCRATCH@@/bfclenv/bin/python").exists():
    must(["uv", "venv", "-q", "-p", "3.12", "@@SCRATCH@@/bfclenv"])
    must(["uv", "pip", "install", "-q", "-p", "@@SCRATCH@@/bfclenv", "--torch-backend", "cpu",
          "-r", "requirements-bfcl.txt"])
if not pathlib.Path("@@SCRATCH@@/userenv/bin/python").exists():
    must(["uv", "venv", "-q", "-p", "3.12", "@@SCRATCH@@/userenv"])
    must(["uv", "pip", "install", "-q", "-p", "@@SCRATCH@@/userenv", "-r", "requirements-user-cuda.txt",
          "--index-strategy", "unsafe-best-match"])
must(["@@SCRATCH@@/userenv/bin/python", "toolsmith/eval/user_server.py", "download",
      "--models-dir", "@@SCRATCH@@/models"])  # verifies the pinned SHA-256
VLLM_VERSION = subprocess.run([sys.executable, "-c", "import vllm; print(vllm.__version__)"],
                              capture_output=True, text=True).stdout.strip()
TORCH_AFTER = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__, torch.version.cuda)"],
                             capture_output=True, text=True).stdout.strip()
print("vllm", VLLM_VERSION, "| torch now", TORCH_AFTER, "| NVIDIA driver", DRIVER)

# FlashInfer JIT-compiles a kernel on the first Qwen3.5 start and links it with -lcuda, searching
# /usr/local/cuda/lib64/stubs. Kaggle's image (2026-12-09) has no libcuda.so there and mounts
# /usr/local/cuda read-only, so the link fails ("cannot find -lcuda"). Fix: put a libcuda.so link
# in a writable folder and add it to LIBRARY_PATH, which the gcc linker searches and the vLLM
# process inherits. The target is the toolkit's stub if one exists elsewhere, else the driver
# library this process has loaded (not in Kaggle's ldconfig cache; /proc/self/maps finds it).
import glob
if not pathlib.Path("/usr/local/cuda/lib64/stubs/libcuda.so").exists():
    found = glob.glob("/usr/local/cuda*/targets/*/lib/stubs/libcuda.so")
    if not found:
        torch.zeros(1).cuda()  # loads the driver library into this process
        found = sorted({l.split()[-1] for l in open("/proc/self/maps") if "libcuda.so" in l})
    if not found:
        raise RuntimeError("no libcuda found to link FlashInfer kernels against")
    stub_dir = pathlib.Path("@@SCRATCH@@/cudastub")
    stub_dir.mkdir(parents=True, exist_ok=True)
    link = stub_dir / "libcuda.so"
    if not link.exists():
        link.symlink_to(found[0])
    os.environ["LIBRARY_PATH"] = f"{stub_dir}:" + os.environ.get("LIBRARY_PATH", "")
    print("libcuda for linking:", link, "->", found[0])
'''

SERVE = '''
# Safe to re-run: force-stop servers from an earlier attempt first (a leftover vLLM holding GPU
# memory makes the new one fail with "out of memory"). Matched in Python, not with a shell pkill,
# whose own command line would match the pattern.
import signal
for line in subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout.splitlines()[1:]:
    pid = int(line.split()[0])
    if pid != os.getpid() and any(k in line for k in ("vllm serve", "EngineCore", "llama_cpp.server")):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
time.sleep(5)

def keep_log(logfile):
    """Copy a server log into the results folder (kept on Drive / as Kaggle output)."""
    dest = pathlib.Path("results/baselines") / ALIAS / "logs"
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy(logfile, dest / pathlib.Path(logfile).name)
    save()

def wait_for(url, proc, logfile, minutes):
    t0 = time.time()
    while True:
        try:
            urllib.request.urlopen(url, timeout=5)
            return round(time.time() - t0, 1)
        except Exception:
            if proc.poll() is not None:
                text = open(logfile).read()
                keep_log(logfile)
                # The root cause is usually far above the final traceback: show every error line
                # with context, then the tail.
                lines = text.splitlines()
                hits = [i for i, l in enumerate(lines)
                        if any(k in l for k in ("Error", "ERROR", "Exception", "error:"))]
                shown = sorted({j for i in hits for j in range(max(0, i - 3), min(len(lines), i + 4))})
                print("\\n".join(lines[j] for j in shown[:300]))
                print("----- log tail -----")
                print("\\n".join(lines[-40:]))
                raise RuntimeError(f"server exited during startup; errors above ({logfile})")
            if time.time() - t0 > minutes * 60:
                raise RuntimeError(f"{url} not healthy in {minutes} minutes")
            time.sleep(10)

# Two GPUs (Kaggle T4 x2): agent on GPU 0 with 0.85 of its memory, simulated user on GPU 1.
# One GPU (Colab): the user starts first (small, fixed memory), then vLLM takes 0.6.
N_GPUS = torch.cuda.device_count()
agent_env, user_env = dict(os.environ), dict(os.environ)
if N_GPUS >= 2:
    agent_env["CUDA_VISIBLE_DEVICES"], user_env["CUDA_VISIBLE_DEVICES"] = "0", "1"
    SERVE_CMD += ["--gpu-memory-utilization", "0.85"]
else:
    SERVE_CMD += ["--gpu-memory-utilization", "0.6"]
user_log = open("@@SCRATCH@@/user_server.log", "w")
user_server = subprocess.Popen(["@@SCRATCH@@/userenv/bin/python", "toolsmith/eval/user_server.py",
                                "serve", "--device", "gpu", "--port", str(USER_PORT),
                                "--models-dir", "@@SCRATCH@@/models"],
                               stdout=user_log, stderr=subprocess.STDOUT, env=user_env)
USER_STARTUP_S = wait_for(f"http://localhost:{USER_PORT}/v1/models", user_server,
                          "@@SCRATCH@@/user_server.log", 10)
print(f"user model ready after {USER_STARTUP_S} s")
log = open("@@SCRATCH@@/vllm_server.log", "w")
server = subprocess.Popen(SERVE_CMD, stdout=log, stderr=subprocess.STDOUT, env=agent_env)
STARTUP_S = wait_for(f"http://localhost:{PORT}/health", server, "@@SCRATCH@@/vllm_server.log", 30)
print(f"vLLM healthy after {STARTUP_S} s")
META = json.dumps({"gpu": GPU, "engine": f"vllm {VLLM_VERSION}", "serve_cmd": " ".join(SERVE_CMD),
                   "platform": PLATFORM, "n_gpus": N_GPUS, "startup_s": STARTUP_S,
                   "nvidia_driver": DRIVER,
                   "user_model": "unsloth/Qwen3-4B-Instruct-2507-GGUF Q4_K_M (pinned), llama.cpp GPU"})
'''

RUN = '''
EVAL = "@@SCRATCH@@/evalenv/bin/toolsmith-eval"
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
stage("bfcl", ["@@SCRATCH@@/bfclenv/bin/python", "toolsmith/eval/bfcl_runner.py", "--alias", ALIAS,
               "--model", SERVED, "--base-url", f"http://localhost:{PORT}/v1",
               "--per-category", "50", "--workdir", "@@SCRATCH@@/bfcl_work", "--out", f"{out}/bfcl"])
print(STAGE_SECONDS)
'''

FINISH = '''
server.terminate()
user_server.terminate()
shutil.copy("@@SCRATCH@@/vllm_server.log", f"results/baselines/{ALIAS}/vllm_server.log")
shutil.copy("@@SCRATCH@@/user_server.log", f"results/baselines/{ALIAS}/user_server.log")
(pathlib.Path("results/baselines") / ALIAS / "stages.json").write_text(json.dumps(
    {"stage_seconds": STAGE_SECONDS, "startup_s": STARTUP_S, "gpu": GPU, "n_gpus": N_GPUS,
     "platform": PLATFORM, "commit": COMMIT}, indent=2))
with open(f"results/baselines/{ALIAS}/pip_freeze.txt", "w") as f:
    subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=f)
save()
ZIP = shutil.make_archive(f"@@ZIP_DIR@@/baselines_{ALIAS}", "zip", "results/baselines", ALIAS)
print("results zip:", ZIP)
'''

DOWNLOAD_COLAB = '''
from google.colab import files
files.download(ZIP)
'''

INTRO_KAGGLE_NOTE = '''
**Kaggle settings (right panel):** Accelerator **GPU T4 x2**, Internet **on**. Then **Save Version ->
Save & Run All (Commit)**: it runs in the background (no tab needed, up to 12 hours) and keeps
`/kaggle/working` as output. Optional secret: `HF_TOKEN`. The agent uses GPU 0 and the simulated
user GPU 1. Expected time: about 1.5 hours.

**Output:** `baselines_<alias>.zip` in the version's Output tab. Download it and unzip into
`results/baselines/` in the repo.
'''


PLATFORMS = {
    "colab": {"@@SCRATCH@@": "/content", "@@REPO_DIR@@": "/content/toolsmith",
              "@@ZIP_DIR@@": "/content", "@@PLATFORM@@": "colab",
              "@@DRIVE_DIR@@": '"/content/drive/MyDrive/toolsmith/baselines"'},
    "kaggle": {"@@SCRATCH@@": "/tmp/toolsmith", "@@REPO_DIR@@": "/kaggle/working/toolsmith",
               "@@ZIP_DIR@@": "/kaggle/working", "@@PLATFORM@@": "kaggle", "@@DRIVE_DIR@@": "None"},
}


def fill(text: str, platform: str) -> str:
    for key, value in PLATFORMS[platform].items():
        text = text.replace(key, value)
    assert "@@" not in text, text[text.index("@@") - 40 : text.index("@@") + 40]
    return text


def write(path: Path, cells: list[dict[str, object]], colab: bool) -> None:
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i}"
    meta: dict[str, object] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    if colab:
        meta |= {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}}
    nb = {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}
    path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")


def main(commit: str) -> None:
    for platform in ("colab", "kaggle"):
        colab = platform == "colab"
        intro = INTRO if colab else INTRO.split("**Before running:**")[0] + INTRO_KAGGLE_NOTE
        body = [settings(commit), HELPERS, SETUP_COLAB if colab else SETUP_KAGGLE, CLONE, INSTALL,
                SERVE, RUN, FINISH] + ([DOWNLOAD_COLAB] if colab else [])  # fmt: skip
        cells = [md(intro.replace("(Colab, T4)", "(Colab, T4)" if colab else "(Kaggle, T4 x2)"))]
        cells += [code(fill(c, platform)) for c in body]
        write(HERE / f"03_baseline_base_{platform}.ipynb", cells, colab)
    print(f"pinned to {commit}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
