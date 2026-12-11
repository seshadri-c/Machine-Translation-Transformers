#!/usr/bin/env bash
# Train + evaluate a list of seeds for one config on the current GPU (sequential).
# Usage: bash scripts/run_queue.sh CONFIG "0 1 2 3 4" [RUN_ROOT] [EXTRA train args...]
# Hard-fails if CUDA is unavailable. Results: results/eval/<config>_s<seed>.json, runs/<config>_s<seed>/
set -uo pipefail
cfg="${1:?config}"; seeds="${2:?seeds}"; root="${3:-runs}"; shift 3 || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
python -c "import torch,sys; torch.zeros(1).cuda(); print(torch.cuda.get_device_name(0))" || { echo "NO CUDA"; exit 1; }
mkdir -p "$root" results/eval results/hyps
for s in $seeds; do
  name="${cfg}_s${s}"
  if [ ! -f "results/eval/${name}.json" ]; then
    python -m mt_transformer.train --config "$cfg" --seed "$s" --out "$root/$name" "$@" > "$root/$name.log" 2>&1 \
      && python -m mt_transformer.evaluate --ckpt "$root/$name/best.pt" --out "results/eval/${name}.json" --hyp_dir results/hyps >> "$root/$name.log" 2>&1
  fi
  cp -f "$root/$name/train_log.json" "results/train_${name}.json" 2>/dev/null
done
echo QUEUE_DONE
