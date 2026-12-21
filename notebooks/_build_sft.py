"""Generate the Phase 5 SFT launcher notebook for Kaggle (free T4).

A thin launcher: clone the repo at COMMIT, install `requirements-gpu-train.txt`, rebuild the xLAM
sample if the config uses it, restore checkpoints, run `toolsmith.train.sft`, save checkpoints and
the run record. All logic is in `toolsmith/train/`.

    python notebooks/_build_sft.py <commit-sha>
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
            "source": s.strip("\n").splitlines(True)}  # fmt: skip


INTRO = """
# Phase 5: supervised fine-tuning (Kaggle, T4)

LoRA SFT of `Qwen/Qwen3.5-2B` (pinned revision) on the Planner data with Unsloth, one T4, fp16.
All logic is in `toolsmith/train/sft.py`; the run's settings are the YAML file in `CONFIG`.

**Kaggle settings:** Accelerator **GPU T4 x2** (one is used), Internet **on**. Secrets (Add-ons ->
Secrets): `HF_TOKEN`, needed for the gated xLAM data and, if `HUB_REPO` is set, with **write**
access to that repo.

**Long runs span sessions.** Training stops by itself after `SESSION_MINUTES` with a checkpoint,
which is then saved:
- with `HUB_REPO` set: pushed to that private Hugging Face repo, and pulled back at the start of
  the next session (recommended);
- otherwise: kept in this notebook's output. Next session, add that output as input data and set
  `RESUME_DIR` to its checkpoint folder.

Run it with **Save Version -> Save & Run All**, which runs in the background for up to 12 hours.
For a speed and memory check first, set `TRIAL_STEPS` (e.g. 20).

**Output:** `/kaggle/working/sft_<run_id>.zip` with `results/runs/<run_id>/`: unzip it into
`results/runs/` in the repo. The adapter is in the checkpoint folder (and on the Hub).
"""


def settings(commit: str) -> str:
    return f'''
REPO_URL = "{REPO}"
COMMIT = "{commit}"                      # code, data and pins this run uses
CONFIG = "configs/train/sft_main.yaml"   # the run's settings (run_id inside)
TRIAL_STEPS = None                       # e.g. 20: measure speed and memory, then stop
SESSION_MINUTES = 630                    # stop with a checkpoint before Kaggle's 12-hour limit
HUB_REPO = None                          # e.g. "<your-hf-username>/toolsmith-sft-ckpt" (private)
RESUME_DIR = None                        # without HUB_REPO: a previous output's checkpoint folder
'''


HELPERS = """
import json, os, pathlib, shutil, subprocess, sys, threading, time

def stream(cmd, env=None):
    print("$", " ".join(map(str, cmd)), flush=True)
    p = subprocess.Popen(list(map(str, cmd)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1, env=env)
    reader = threading.Thread(target=lambda: [print(l, end="", flush=True) for l in p.stdout],
                              daemon=True)
    reader.start()
    p.wait()
    reader.join(10)
    return p.returncode

def must(cmd, **kw):
    code = stream(cmd, **kw)
    if code != 0:
        raise RuntimeError(f"command failed (exit {code}); the reason is in the output above.")
"""

SETUP = """
import torch
assert torch.cuda.is_available(), "No GPU: Settings -> Accelerator -> GPU T4 x2, then run again."
print("GPU:", torch.cuda.get_device_name(0), "x", torch.cuda.device_count(),
      "| Python", sys.version.split()[0])
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception as exc:
    print("No HF_TOKEN secret: xLAM configs and HUB_REPO need it.", type(exc).__name__)
REPO_DIR = "/kaggle/working/toolsmith"
if not pathlib.Path(REPO_DIR, "pyproject.toml").exists():
    subprocess.run(["git", "clone", "-q", REPO_URL, REPO_DIR], check=True)
    subprocess.run(["git", "-C", REPO_DIR, "checkout", "-q", COMMIT], check=True)
os.chdir(REPO_DIR)
os.environ["TOOLSMITH_COMMIT"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                                text=True).stdout.strip()
print("code at", os.environ["TOOLSMITH_COMMIT"])
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # one T4, as measured in Phase 0
os.environ["TQDM_MININTERVAL"] = "30"
"""

INSTALL = """
must([sys.executable, "-m", "pip", "install", "--progress-bar", "off", "-r",
      "requirements-gpu-train.txt"])
must([sys.executable, "-m", "pip", "install", "--progress-bar", "off", "--no-deps", "-e", "."])
import yaml
cfg = yaml.safe_load(open(CONFIG))
RUN_ID = cfg["run_id"] + (f"-trial{TRIAL_STEPS}" if TRIAL_STEPS else "")
WORK = pathlib.Path("/kaggle/working/ckpt") / RUN_ID
print("run", RUN_ID, "| checkpoints in", WORK)
"""

DATA = """
# xLAM is gated, so its text is not in the repo: rebuild the exact sample from the committed IDs.
if cfg["data"].get("xlam") and cfg["data"].get("xlam_share", 0) > 0:
    must([sys.executable, "-m", "toolsmith.data.xlam", "--ids", "results/phase5/xlam/ids.json"])
    want = json.load(open("results/phase5/xlam/summary.json"))["file_sha256"]
    import hashlib
    got = hashlib.sha256(open(cfg["data"]["xlam"], "rb").read()).hexdigest()
    assert got == want, f"xLAM sample differs from the committed one: {got} != {want}"
"""

RESTORE = """
WORK.mkdir(parents=True, exist_ok=True)
if HUB_REPO and not TRIAL_STEPS:
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(HUB_REPO, private=True, exist_ok=True)
    if any(f.startswith(RUN_ID + "/") for f in api.list_repo_files(HUB_REPO)):
        snapshot_download(HUB_REPO, allow_patterns=[RUN_ID + "/*"], local_dir="/kaggle/working/hub",
                          token=os.environ["HF_TOKEN"])
        shutil.copytree(f"/kaggle/working/hub/{RUN_ID}", WORK, dirs_exist_ok=True)
elif RESUME_DIR:
    shutil.copytree(RESUME_DIR, WORK, dirs_exist_ok=True)
print("checkpoints found:", sorted(p.name for p in WORK.glob("checkpoint-*")) or "none")
"""

TRAIN = """
cmd = [sys.executable, "-u", "-m", "toolsmith.train.sft", "--config", CONFIG,
       "--work-dir", WORK, "--session-minutes", SESSION_MINUTES]
if TRIAL_STEPS:
    tmp = pathlib.Path("/kaggle/working/trial.yaml")
    tmp.write_text(yaml.safe_dump({**cfg, "run_id": RUN_ID}))
    cmd = [sys.executable, "-u", "-m", "toolsmith.train.sft", "--config", tmp, "--work-dir", WORK,
           "--session-steps", TRIAL_STEPS]
code = stream(cmd)
print("training exit code", code)
"""

SAVE = """
if HUB_REPO and not TRIAL_STEPS:
    from huggingface_hub import HfApi
    HfApi(token=os.environ["HF_TOKEN"]).upload_folder(
        repo_id=HUB_REPO, folder_path=str(WORK), path_in_repo=RUN_ID,
        commit_message=f"{RUN_ID}: checkpoints after a session")
run_dir = pathlib.Path("results/runs") / RUN_ID
if run_dir.exists():
    shutil.make_archive(f"/kaggle/working/sft_{RUN_ID}", "zip", "results/runs", RUN_ID)
    print(open(run_dir / "sessions.jsonl").read())
    print(f"Download /kaggle/working/sft_{RUN_ID}.zip from the Output tab.")
assert code == 0, "training failed; see the output above"
"""


def build(path: Path, cells: list[dict[str, object]]) -> None:
    meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}}  # fmt: skip
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i}"
    nb = {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}
    path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")


def main(commit: str) -> None:
    build(HERE / "05_sft_kaggle.ipynb", [
        md(INTRO), code(settings(commit)), code(HELPERS), code(SETUP), code(INSTALL), code(DATA),
        code(RESTORE), code(TRAIN), code(SAVE),
    ])  # fmt: skip


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
