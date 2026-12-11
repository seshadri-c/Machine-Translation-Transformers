"""Copy the best-by-validation checkpoint of each config into checkpoints/, write SHA256SUMS and the model card.

    python scripts/package_checkpoints.py RUNS_DIR
Selection: results/best_by_val.json (written by scripts/aggregate.py) = highest validation beam-5 BLEU.
"""
import hashlib
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
runs = sys.argv[1]
best = json.load(open(os.path.join(ROOT, "results/best_by_val.json")))
os.makedirs(os.path.join(ROOT, "checkpoints"), exist_ok=True)
sums, rows = [], []
for cfg, info in sorted(best.items()):
    seed = info["best_seed_by_val_beam5"]
    name = f"mt-transformer-{cfg}-seed{seed}.pt"
    dst = os.path.join(ROOT, "checkpoints", name)
    shutil.copyfile(os.path.join(runs, f"{cfg}_s{seed}", "best.pt"), dst)
    h = hashlib.sha256(open(dst, "rb").read()).hexdigest()
    ev = json.load(open(os.path.join(ROOT, f"results/eval/{cfg}_s{seed}.json")))
    t = ev["test"]["test_2016_flickr"]
    sums.append(f"{h}  {name}")
    rows.append((name, os.path.getsize(dst) / 1e6, h, cfg, seed, ev["best_epoch"], t["greedy"]["bleu"], t["beam5"]["bleu"],
                 t["beam5"]["signature"]))
open(os.path.join(ROOT, "checkpoints/SHA256SUMS"), "w").write("\n".join(sums) + "\n")
L = ["# Checkpoints", "",
     "Weights are **not** committed (see `.gitignore`); download links will be added after upload. "
     "Each file is a PyTorch dict with `model` (state_dict), `cfg` (model config), `args` (training args) and the "
     "SentencePiece model bytes, so a checkpoint is self-contained. Verify with `sha256sum -c checkpoints/SHA256SUMS`.", "",
     "| File | Size | sha256 | Config | Seed | Best epoch | Test-2016 BLEU greedy / beam-5 | Download |", "|---|---|---|---|---|---|---|---|"]
for n, sz, h, cfg, seed, ep, g, b, sig in rows:
    L.append(f"| `{n}` | {sz:.0f} MB | `{h}` | {cfg} | {seed} | {ep} | {g:.2f} / {b:.2f} | TBD-after-upload |")
L += ["", "Selection rule: for each config the seed with the highest **validation** beam-5 BLEU (never the test score). "
      "The seed-to-seed spread, which is the honest uncertainty, is in `results/RESULTS.md`.", "",
      "## Model card", "",
      "- **Task**: German -> English translation of image captions (Multi30k task 1). Not a general-purpose translator.",
      "- **Architecture**: encoder-decoder Transformer written from scratch (pre-norm, tied embeddings); "
      "`base` = 6 layers / d_model 512 / 8 heads / 48.2M params, `small` = 3 layers / 256 / 4 heads / 7.6M params.",
      "- **Training data**: Multi30k train (29,000 pairs) only; joint 8k BPE vocabulary built on train only.",
      "- **Evaluation**: sacreBLEU (cased, 13a, detokenised) -- signature `" + rows[0][-1] + "`. Protocol in `docs/PROTOCOL.md`.",
      "- **Limitations**: in-domain Flickr captions (~12 words per sentence); quality drops on 2017 MSCOCO and on text unlike "
      "image descriptions; trained on one small corpus, so rare words and long sentences are error-prone (see `docs/SAMPLES.md`). "
      "No safety filtering of the (public, crowd-sourced) training text.",
      "- **Licence**: code licence to be set by the repository owner (no LICENSE file exists yet). Multi30k is distributed by its authors "
      "under CC BY-NC-SA 4.0 per its repository (the Flickr30k descriptions carry their own terms), so treat the weights as "
      "research-use only.", "",
      "## Evaluate / use", "", "```bash",
      "sha256sum -c checkpoints/SHA256SUMS",
      "python -m mt_transformer.evaluate --ckpt checkpoints/<file>.pt --out results/eval/check.json",
      "```", "",
      "```python",
      "from mt_transformer.evaluate import load",
      "from mt_transformer.decode import translate",
      "model, tok, ck = load('checkpoints/<file>.pt', 'cuda')",
      "print(translate(model, tok, ['Ein Mann sitzt auf einer Bank.'], 'beam', beam=5, alpha=0.6))",
      "```"]
open(os.path.join(ROOT, "checkpoints/README.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
