#!/usr/bin/env bash
# Download Multi30k task-1 (German->English) splits from the official multi30k/dataset repository.
# Data is NOT stored in this repo; see the licence note in README.md.
set -euo pipefail
python -m mt_transformer.data_download "${1:-data/multi30k}"
