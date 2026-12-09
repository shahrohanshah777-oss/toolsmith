"""Track B simulated-user model: download the pinned GGUF and serve it with llama.cpp.

Decided 2026-12-09 (Rohan): every Track B evaluation uses the same simulated user,
`Qwen3-4B-Instruct-2507` quantized to GGUF Q4_K_M, served by llama.cpp (llama-cpp-python's
OpenAI-compatible server). Same file (pinned revision + SHA-256), same prompt
(`toolsmith/eval/users.py`), same sampling (temperature 1.0, seed = trial number) for every agent.
It runs on the T4 next to the agent on Colab, and on the CPU of the local PC for agents served by an
API (e.g. the large-model baseline on Groq). CPU and GPU kernels can differ in the last bits, so
reruns are not bit-identical across machines; the model, file and settings are.

Runs in its own Python 3.12 env (`requirements-user-cpu.txt` or `requirements-user-cuda.txt`) and
imports nothing from `toolsmith`:

    .venv-user/Scripts/python toolsmith/eval/user_server.py download
    .venv-user/Scripts/python toolsmith/eval/user_server.py serve --device cpu --port 8081

Then point the eval at it: `toolsmith-eval ... --track B --user llm
--user-endpoint http://127.0.0.1:8081/v1 --user-model qwen3-4b-instruct-2507`.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

REPO_ID = "unsloth/Qwen3-4B-Instruct-2507-GGUF"
REVISION = "a06e946bb6b655725eafa393f4a9745d460374c9"  # pinned 2026-12-09
FILENAME = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
SHA256 = "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"
SIZE = 2_497_281_120
SERVED_NAME = "qwen3-4b-instruct-2507"
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507 (Apache 2.0, revision cdbee75f17c0)"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(models_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(REPO_ID, FILENAME, revision=REVISION, local_dir=str(models_dir)))
    if path.stat().st_size != SIZE or sha256_of(path) != SHA256:
        raise SystemExit(f"{path}: size or SHA-256 does not match the pinned file")
    print(f"verified {path} ({SIZE} bytes, sha256 {SHA256[:12]}...)")
    return path


def serve(models_dir: Path, device: str, port: int, n_ctx: int, threads: int | None) -> int:
    path = models_dir / FILENAME
    if not path.exists():
        path = download(models_dir)
    cmd = [
        sys.executable, "-m", "llama_cpp.server",
        "--model", str(path),
        "--model_alias", SERVED_NAME,
        "--n_gpu_layers", "-1" if device == "gpu" else "0",
        "--n_ctx", str(n_ctx),
        "--host", "127.0.0.1",
        "--port", str(port),
    ]  # fmt: skip
    if threads:
        cmd += ["--n_threads", str(threads)]
    env = dict(os.environ)
    if device == "gpu":
        # The cu124 wheel needs CUDA 12 runtime libraries; requirements-user-cuda.txt installs
        # them as pip packages, independent of the CUDA version the machine ships.
        import site

        libs = [
            str(p)
            for sp in site.getsitepackages()
            for p in Path(sp, "nvidia").glob("*/lib")
            if p.is_dir()
        ]
        env["LD_LIBRARY_PATH"] = ":".join([*libs, env.get("LD_LIBRARY_PATH", "")])
    print("$", " ".join(cmd), flush=True)
    return subprocess.call(cmd, env=env)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=["download", "serve"])
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    p.add_argument("--port", type=int, default=8081)
    p.add_argument("--n-ctx", type=int, default=8192)
    p.add_argument("--threads", type=int, default=None, help="CPU threads (default: llama.cpp's)")
    args = p.parse_args(argv)
    if args.command == "download":
        download(args.models_dir)
    else:
        sys.exit(serve(args.models_dir, args.device, args.port, args.n_ctx, args.threads))


if __name__ == "__main__":
    main()
