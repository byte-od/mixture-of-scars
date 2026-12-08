#!/usr/bin/env python3
"""Builds the 100% self-contained `ScarField_v11_2_Colab_4h_Heavy.ipynb` notebook.

Embeds the compressed `mixture-of-scars` v11.2 Python/C99 source packages directly in Cell 1 so
Google Colab can execute the 4-hour heavy training run immediately from a single `.ipynb` upload,
auto-syncing `telemetry_timeline.jsonl` and `.sfield.scar` checkpoints to Google Drive
(`/content/drive/MyDrive/ScarField_Colab_4h`) when mounted (with automatic local fallback).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
import tarfile

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_NB = REPO_ROOT / "artifacts" / "colab_heavy_4h" / "ScarField_v11_2_Colab_4h_Heavy.ipynb"


def build_notebook(out_nb: Path = DEFAULT_OUT_NB) -> Path:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for pkg in (
            "scar_field",
            "scar_cache",
            "scar_codec",
            "scar_native",
            "mixture_of_scars",
            "scripts",
            "pyproject.toml",
            "data/pointscar_v1_manifold_targets.json",
        ):
            p = REPO_ROOT / pkg
            if p.is_file():
                tf.add(p, arcname=pkg)
            elif p.is_dir():
                for f in sorted(p.rglob("*")):
                    if f.is_file() and f.suffix in (".py", ".c", ".h", ".toml", ".json") and "__pycache__" not in str(f):
                        tf.add(f, arcname=str(f.relative_to(REPO_ROOT)))
    b64_payload = base64.b64encode(buf.getvalue()).decode("ascii")
    chunks = [b64_payload[i : i + 120] for i in range(0, len(b64_payload), 120)]

    cell1_lines = [
        "# Célula 1: Extração autocontida do ecossistema ScarField v11.2 + Verificação de GPU CUDA\n",
        "import base64, io, os, pathlib, subprocess, sys, tarfile\n",
        "os.environ.setdefault('PYTHONWARNINGS', 'ignore::SyntaxWarning')\n",
        "os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')\n",
        "os.environ.setdefault('SCARFIELD_WIKI_CACHE', '/content/scarfield_cache/wiki_cache.json')\n",
        "os.environ.setdefault('SCARFIELD_PY_FUNC_CACHE', '/content/scarfield_cache/py_funcs_cache.json')\n",
        "import torch\n",
        "\n",
        "WORK_DIR = pathlib.Path('/content/scar-cache')\n",
        "WORK_DIR.mkdir(parents=True, exist_ok=True)\n",
        "B64_SRC = (\n",
        *[f"    '{ch}'\n" for ch in chunks],
        ")\n",
        "with tarfile.open(fileobj=io.BytesIO(base64.b64decode(B64_SRC)), mode='r:gz') as tf:\n",
        "    if sys.version_info >= (3, 12):\n",
        "        tf.extractall(WORK_DIR, filter='data')\n",
        "    else:\n",
        "        tf.extractall(WORK_DIR)\n",
        "\n",
        "print('Extraído em:', WORK_DIR)\n",
        "print('PyTorch:', torch.__version__, '| CUDA disponível:', torch.cuda.is_available())\n",
        "if torch.cuda.is_available():\n",
        "    print('GPU:', torch.cuda.get_device_name(0), f'({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)')\n",
    ]

    cell2_lines = [
        "# Célula 2: Montagem opcional do Google Drive para sincronia assíncrona com o Observatório 3D no Mac\n",
        "import os, pathlib\n",
        "OUT_DIR = '/content/artifacts_colab_4h'\n",
        "try:\n",
        "    from google.colab import drive\n",
        "    drive.mount('/content/drive', force_remount=False)\n",
        "    OUT_DIR = '/content/drive/MyDrive/ScarField_Colab_4h'\n",
        "    pathlib.Path(OUT_DIR).mkdir(parents=True, exist_ok=True)\n",
        "    print('Google Drive conectado! Telemetria 3D sincronizando em:', OUT_DIR)\n",
        "except Exception as exc:\n",
        "    pathlib.Path(OUT_DIR).mkdir(parents=True, exist_ok=True)\n",
        "    print('Seguindo sem Drive montado (fallback local):', OUT_DIR, '| Motivo:', exc)\n",
        "os.environ['SCARFIELD_OUT_DIR'] = OUT_DIR\n",
    ]

    cell3_lines = [
        "# Célula 3: Treino Pesado de 4 Horas (240 min) — 100% @torch.no_grad(), Zero-Backprop, Zero-Gaussian\n",
        "import os, subprocess, sys, time\n",
        "out_dir = os.environ.get('SCARFIELD_OUT_DIR', '/content/artifacts_colab_4h')\n",
        "env = dict(os.environ)\n",
        "env.setdefault('PYTHONWARNINGS', 'ignore::SyntaxWarning')\n",
        "env.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')\n",
        "env.setdefault('SCARFIELD_WIKI_CACHE', '/content/scarfield_cache/wiki_cache.json')\n",
        "env.setdefault('SCARFIELD_PY_FUNC_CACHE', '/content/scarfield_cache/py_funcs_cache.json')\n",
        "cmd = [\n",
        "    sys.executable, '-u', '/content/scar-cache/scripts/colab_train_4h_heavy_v11_2.py',\n",
        "    '--duration-minutes', '240.0',\n",
        "    '--out-dir', out_dir,\n",
        "    '--checkpoint-interval-s', '600.0',\n",
        "    '--obs-interval-steps', '50',\n",
        "]\n",
        "proc = subprocess.Popen(\n",
        "    cmd,\n",
        "    cwd='/content/scar-cache',\n",
        "    env=env,\n",
        "    stdout=subprocess.PIPE,\n",
        "    stderr=subprocess.STDOUT,\n",
        "    text=True,\n",
        "    bufsize=1,\n",
        ")\n",
        "assert proc.stdout is not None\n",
        "MILESTONES = ('[CHECKPOINT', '[PHASE', '[MOS', '[COLAB', '[RESUME', '[AUTOTUNE', 'Traceback', 'Error')\n",
        "buf_lines = []\n",
        "last_flush_t = time.monotonic()\n",
        "for ln in proc.stdout:\n",
        "    buf_lines.append(ln)\n",
        "    now_m = time.monotonic()\n",
        "    is_milestone = any(tag in ln for tag in MILESTONES)\n",
        "    if is_milestone or (now_m - last_flush_t) >= 0.5:\n",
        "        sys.stdout.write(''.join(buf_lines))\n",
        "        sys.stdout.flush()\n",
        "        buf_lines.clear()\n",
        "        last_flush_t = now_m\n",
        "if buf_lines:\n",
        "    sys.stdout.write(''.join(buf_lines))\n",
        "    sys.stdout.flush()\n",
        "rc = proc.wait()\n",
        "assert rc == 0, f'Treino retornou código {rc}'\n",
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "L4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "accelerator": "GPU",
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# ScarField v11.2 — Treino Pesado de 4 Horas (`Gosset E8` + `MoS` + `SCache O(1)` + `PointScarFlow 3D`)\n",
                    "Execução 100% pós-Transformer e pós-Backprop (`@torch.no_grad()`, `0` Gaussianas), transmitindo `telemetry_timeline.jsonl` e `.sfield.scar` para visualização assíncrona no Observatório 3D Mandala."
                ],
            },
            {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": cell1_lines},
            {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": cell2_lines},
            {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": cell3_lines},
        ],
    }

    out_path = Path(out_nb)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Built {out_path} ({out_path.stat().st_size} bytes)")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Build self-contained ScarField v11.2 4h Colab notebook.")
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT_NB), help="Output .ipynb path")
    args = ap.parse_args()
    build_notebook(Path(args.out))


if __name__ == "__main__":
    main()
