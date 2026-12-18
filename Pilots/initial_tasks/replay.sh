#!/bin/bash
# Fresh Apple Silicon / macOS 15 environment; write results into a separate output directory.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:?Pass a new output directory for the reproduced experiment}"
CACHE="${FYP_PI05_CACHE:-${TMPDIR:-/tmp}/fyp-midterm-replay}"
PYTHON="${FYP_PYTHON:-python3.12}"
mkdir -p "$OUT/logs" "$CACHE"
if [[ ! -e "$CACHE/env/bin/python" ]]; then "$PYTHON" -m venv "$CACHE/env"; fi
"$CACHE/env/bin/python" -m pip install -r "$HERE/requirements.txt"
if [[ ! -d "$CACHE/pi05-mlx/.git" ]]; then
  git clone https://github.com/papasanimohansrinivas/pi05-mlx.git "$CACHE/pi05-mlx"
fi
git -C "$CACHE/pi05-mlx" checkout --detach 6a63544d75db45c63f114e9c014c9deff924a7fe
if [[ ! -f "$CACHE/pi05_mlx_4bit.npz" ]]; then
  curl -fL --retry 2 'https://huggingface.co/mohan007/pi05-mlx-4bit/resolve/d66b7b6db97b19e0211d95cfbb5a626837d3a4f7/pi05_mlx_4bit.npz' -o "$CACHE/weights.partial"
  mv "$CACHE/weights.partial" "$CACHE/pi05_mlx_4bit.npz"
fi
if [[ ! -f "$CACHE/tokenizer.model" ]]; then
  curl -fL --retry 2 https://storage.googleapis.com/big_vision/paligemma_tokenizer.model -o "$CACHE/tokenizer.partial"
  mv "$CACHE/tokenizer.partial" "$CACHE/tokenizer.model"
fi
export PYTHONPATH="$CACHE/pi05-mlx"
"$CACHE/env/bin/python" "$HERE/run.py" manifest --output "$OUT"
"$CACHE/env/bin/python" -u "$HERE/run.py" expert --output "$OUT" 2>&1 | tee -a "$OUT/logs/expert.log"
"$CACHE/env/bin/python" -u "$HERE/run.py" model --weights "$CACHE" --output "$OUT" 2>&1 | tee -a "$OUT/logs/model.log"
"$CACHE/env/bin/python" "$HERE/finish.py" --output "$OUT"
