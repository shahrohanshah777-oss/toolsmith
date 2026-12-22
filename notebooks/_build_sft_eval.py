"""Generate the Phase 5 dev-evaluation notebook for Kaggle (T4 x2).

Serves Qwen3.5-2B with vLLM 0.34.0 (the baseline's exact serving setup) and runs Planner-Bench
**dev** only (CLAUDE.md rule 4.4: tuning and checkpoint choice use dev; test runs once, later):
  - the base model on Track A dev, which was rebuilt on 2026-12-12 (`docs/decisions.md`);
  - each SFT adapter (served as a LoRA module) on Track A dev and Track B dev, with the LLM
    simulated user and with the scripted user.

    python notebooks/_build_sft_eval.py <commit-sha>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = "https://github.com/shahrohanshah777-oss/toolsmith.git"
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import _build_baseline as bb  # noqa: E402  (shares the libcuda fix and server helpers)


def md(s: str) -> dict[str, object]:
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s: str) -> dict[str, object]:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}  # fmt: skip


INTRO = """
# Phase 5: dev evaluation of SFT adapters (Kaggle, T4 x2)

`Qwen/Qwen3.5-2B` served with vLLM 0.34.0 exactly as in the Phase 3 baseline (native `qwen3_coder`
tool parser, non-thinking, temperature 0, seed 3407); adapters are served as LoRA modules on top of
it. **Dev sets only**: checkpoints are compared and chosen on dev (CLAUDE.md rule 4.4).

1. `BASE_DEV`: the base model on Track A dev (the dev set was rebuilt on 2026-12-12).
2. For each adapter in `ADAPTERS`: Track A dev, then Track B dev with the LLM simulated user
   (`Qwen3-4B-Instruct-2507`, GGUF, on GPU 1) and with the scripted user.

**Adapters come from a training run's output.** Add the training notebook's output as input data
(Add Input -> Your Work -> the SFT notebook's version), then set `ADAPTERS` to the adapter folder,
e.g. `{"sft-main": "/kaggle/input/<name>/ckpt/sft-main/adapter"}`. A `checkpoint-N` folder works too.

**Kaggle settings:** Accelerator **GPU T4 x2**, Internet **on**. Run with **Save Version -> Save &
Run All**. About 10 minutes of setup, then about 5 minutes per Track A dev run and 25 minutes per
adapter with Track B.

**Output:** `/kaggle/working/sft_eval.zip`: unzip it at the repo root (it holds
`results/runs/<alias>/dev/` and, with `BASE_DEV`, `results/baselines/qwen3.5-2b-base/trackA_dev/`).
"""


def settings(commit: str) -> str:
    return f'''
REPO_URL = "{REPO}"
COMMIT = "{commit}"            # code, data and pins this evaluation uses
BASE_DEV = True                # base model on Track A dev
ADAPTERS = {{}}                  # alias -> adapter folder, e.g. {{"sft-main": "/kaggle/input/..."}}
TRACK_B = True                 # Track B dev for each adapter (LLM user and scripted user)
MODEL = "Qwen/Qwen3.5-2B"
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"   # the revision the adapters were trained on
SERVED = "qwen3.5-2b"
PORT = 8000
USER_PORT = 8081
USER_MODEL = "qwen3-4b-instruct-2507"
EXTRA_BODY = {{"chat_template_kwargs": {{"enable_thinking": False}}}}  # non-thinking, as everywhere
SERVE_CMD = [
    "vllm", "serve", MODEL, "--revision", REVISION, "--tokenizer-revision", REVISION,
    "--served-model-name", SERVED,
    "--dtype", "half", "--port", str(PORT), "--max-model-len", "16384", "--seed", "3407",
    "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder", "--language-model-only",
]
ALIAS = "qwen3.5-2b-base"   # used by the shared helpers for log folders
DRIVE_DIR = None
PLATFORM = "kaggle"
'''


SETUP = '''
pathlib.Path("/tmp/toolsmith").mkdir(parents=True, exist_ok=True)
if not pathlib.Path("/kaggle/working/toolsmith/pyproject.toml").exists():
    must(["git", "clone", "-q", REPO_URL, "/kaggle/working/toolsmith"])
    must(["git", "-C", "/kaggle/working/toolsmith", "checkout", "-q", COMMIT])
os.chdir("/kaggle/working/toolsmith")
print("code at", subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout)
for alias, path in ADAPTERS.items():
    assert pathlib.Path(path, "adapter_model.safetensors").exists(), f"{alias}: no adapter in {path}"
'''

INSTALL = '''
must([sys.executable, "-m", "pip", "install", "--progress-bar", "off", "-r",
      "requirements-gpu-serve.txt"])
must([sys.executable, "-m", "pip", "install", "-q", "uv"])
if not pathlib.Path("/tmp/toolsmith/evalenv/bin/python").exists():
    must(["uv", "venv", "-q", "-p", "3.12", "/tmp/toolsmith/evalenv"])
    must(["uv", "pip", "install", "-q", "-p", "/tmp/toolsmith/evalenv", "-r", "requirements.txt"])
    must(["uv", "pip", "install", "-q", "-p", "/tmp/toolsmith/evalenv", "--no-deps", "-e", "."])
NEED_USER = bool(ADAPTERS) and TRACK_B
if NEED_USER and not pathlib.Path("/tmp/toolsmith/userenv/bin/python").exists():
    must(["uv", "venv", "-q", "-p", "3.12", "/tmp/toolsmith/userenv"])
    must(["uv", "pip", "install", "-q", "-p", "/tmp/toolsmith/userenv", "-r",
          "requirements-user-cuda.txt", "--index-strategy", "unsafe-best-match"])
    must(["/tmp/toolsmith/userenv/bin/python", "toolsmith/eval/user_server.py", "download",
          "--models-dir", "/tmp/toolsmith/models"])  # verifies the pinned SHA-256
VLLM_VERSION = subprocess.run([sys.executable, "-c", "import vllm; print(vllm.__version__)"],
                              capture_output=True, text=True).stdout.strip()
print("vllm", VLLM_VERSION)
'''

PREPARE = '''
# Name each adapter's weights the way vLLM maps Qwen3.5's (toolsmith/train/adapter.py).
LORA_DIRS = {}
for alias, path in ADAPTERS.items():
    out = pathlib.Path("/tmp/toolsmith/adapters") / alias
    must([sys.executable, "-m", "toolsmith.train.adapter", path, out])
    LORA_DIRS[alias] = str(out)
MAX_RANK = max([json.load(open(pathlib.Path(d) / "adapter_config.json"))["r"]
                for d in LORA_DIRS.values()] or [16])
'''

RUN = '''
import signal
STAGES = {}

def stop_servers():
    for line in subprocess.run(["ps", "-eo", "pid,args"], capture_output=True,
                               text=True).stdout.splitlines()[1:]:
        pid = int(line.split()[0])
        if pid != os.getpid() and any(k in line for k in ("vllm serve", "EngineCore",
                                                          "llama_cpp.server")):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    time.sleep(5)

def start_vllm(cmd, logname):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    logfile = f"/tmp/toolsmith/{logname}"
    proc = subprocess.Popen(cmd, stdout=open(logfile, "w"), stderr=subprocess.STDOUT, env=env)
    secs = wait_for(f"http://localhost:{PORT}/health", proc, logfile, 30)
    print(f"vLLM healthy after {secs} s", flush=True)
    return secs

def evaluate(name, cmd):
    t0 = time.time()
    code = stream(cmd)
    STAGES[name] = {"exit": code, "seconds": round(time.time() - t0, 1)}
    print(f"[{name}] exit {code}, {STAGES[name]['seconds']} s", flush=True)

EVAL = "/tmp/toolsmith/evalenv/bin/toolsmith-eval"
stop_servers()

if BASE_DEV:
    cmd = SERVE_CMD + ["--gpu-memory-utilization", "0.85"]
    secs = start_vllm(cmd, "vllm_base.log")
    meta = json.dumps({"gpu": GPU, "engine": f"vllm {VLLM_VERSION}", "serve_cmd": " ".join(cmd),
                       "platform": "kaggle", "startup_s": secs, "nvidia_driver": DRIVER})
    evaluate("base/trackA_dev", [EVAL, "--endpoint", f"http://localhost:{PORT}/v1", "--model",
             SERVED, "--extra-body", json.dumps(EXTRA_BODY), "--meta", meta, "--track", "A",
             "--data", "data/dev/track_a_dev.jsonl",
             "--out", "results/baselines/qwen3.5-2b-base/trackA_dev"])
    stop_servers()

if ADAPTERS:
    if NEED_USER:
        user_env = dict(os.environ, CUDA_VISIBLE_DEVICES="1")
        user = subprocess.Popen(["/tmp/toolsmith/userenv/bin/python",
                                 "toolsmith/eval/user_server.py", "serve", "--device", "gpu",
                                 "--port", str(USER_PORT), "--models-dir", "/tmp/toolsmith/models"],
                                stdout=open("/tmp/toolsmith/user_server.log", "w"),
                                stderr=subprocess.STDOUT, env=user_env)
        wait_for(f"http://localhost:{USER_PORT}/v1/models", user, "/tmp/toolsmith/user_server.log", 10)
    cmd = SERVE_CMD + ["--gpu-memory-utilization", "0.85", "--enable-lora",
                       "--max-lora-rank", str(MAX_RANK), "--max-loras", str(len(LORA_DIRS)),
                       "--lora-modules", *[f"{a}={d}" for a, d in LORA_DIRS.items()]]
    secs = start_vllm(cmd, "vllm_lora.log")
    for alias in LORA_DIRS:
        meta = json.dumps({"gpu": GPU, "engine": f"vllm {VLLM_VERSION}", "serve_cmd": " ".join(cmd),
                           "platform": "kaggle", "startup_s": secs, "adapter": ADAPTERS[alias],
                           "nvidia_driver": DRIVER,
                           "user_model": "unsloth/Qwen3-4B-Instruct-2507-GGUF Q4_K_M (pinned)"})
        common = [EVAL, "--endpoint", f"http://localhost:{PORT}/v1", "--model", alias,
                  "--extra-body", json.dumps(EXTRA_BODY), "--meta", meta]
        out = f"results/runs/{alias}/dev"
        evaluate(f"{alias}/trackA_dev", [*common, "--track", "A", "--data",
                 "data/dev/track_a_dev.jsonl", "--out", f"{out}/trackA_dev"])
        if TRACK_B:
            evaluate(f"{alias}/trackB_dev", [*common, "--track", "B", "--data",
                     "data/dev/track_b_dev.jsonl", "--out", f"{out}/trackB_dev", "--user", "llm",
                     "--user-endpoint", f"http://localhost:{USER_PORT}/v1", "--user-model",
                     USER_MODEL, "--user-temperature", "1.0", "--trials", "1"])
            evaluate(f"{alias}/trackB_dev_scripted", [*common, "--track", "B", "--data",
                     "data/dev/track_b_dev.jsonl", "--out", f"{out}/trackB_dev_scripted",
                     "--user", "scripted", "--trials", "1"])
    stop_servers()
print(json.dumps(STAGES, indent=1))
'''

FINISH = '''
import zipfile
logs = pathlib.Path("results/phase5/eval_logs")
logs.mkdir(parents=True, exist_ok=True)
for f in pathlib.Path("/tmp/toolsmith").glob("*.log"):
    shutil.copy(f, logs / f.name)
(logs / "stages.json").write_text(json.dumps({"stages": STAGES, "commit": COMMIT, "gpu": GPU,
                                              "adapters": ADAPTERS}, indent=1))
with zipfile.ZipFile("/kaggle/working/sft_eval.zip", "w", zipfile.ZIP_DEFLATED) as z:
    roots = [logs] + [pathlib.Path("results/runs") / a / "dev" for a in ADAPTERS]
    if BASE_DEV:
        roots.append(pathlib.Path("results/baselines/qwen3.5-2b-base/trackA_dev"))
    for root in roots:
        for f in root.rglob("*"):
            if f.is_file():
                z.write(f, f.as_posix())
print("Download /kaggle/working/sft_eval.zip from the Output tab; unzip at the repo root.")
assert all(s["exit"] == 0 for s in STAGES.values()), "a stage failed; see its output above"
'''


def server_helpers() -> str:
    """`wait_for` and `keep_log` from the baseline notebook, unchanged."""
    text = bb.SERVE
    start = text.index("def keep_log")
    end = text.index("# Two GPUs")
    return text[start:end]


def libcuda_fix() -> str:
    text = bb.fill(bb.INSTALL, "kaggle")
    return text[text.index("# FlashInfer JIT") :]


def build(path: Path, cells: list[dict[str, object]]) -> None:
    meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}}  # fmt: skip
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i}"
    nb = {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}
    path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")


def main(commit: str) -> None:
    helpers = bb.HELPERS + "\n" + server_helpers()
    build(HERE / "05_sft_eval_kaggle.ipynb", [
        md(INTRO), code(settings(commit)), code(helpers), code(bb.SETUP_KAGGLE), code(SETUP),
        code(INSTALL + "\n" + libcuda_fix()), code(PREPARE), code(RUN), code(FINISH),
    ])  # fmt: skip


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
