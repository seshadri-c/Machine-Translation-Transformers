# Checkpoints

Weights are **not** committed (see `.gitignore`); download links will be added after upload. Each file is a PyTorch dict with `model` (state_dict), `cfg` (model config), `args` (training args) and the SentencePiece model bytes, so a checkpoint is self-contained. Verify with `sha256sum -c checkpoints/SHA256SUMS`.

| File | Size | sha256 | Config | Seed | Best epoch | Test-2016 BLEU greedy / beam-5 | Download |
|---|---|---|---|---|---|---|---|
| `mt-transformer-base-seed2.pt` | 194 MB | `e20ce0b0b4bce62c9850e274c1a2618878157b8027a6a427b25e7229b073235e` | base | 2 | 41 | 38.73 / 38.99 | [release](https://github.com/seshadri-c/Machine-Translation-Transformers/releases/tag/v2.0-checkpoints) |
| `mt-transformer-small-seed2.pt` | 31 MB | `0f453ca2f1412e5a87a314ca457c9a83af72972895d4773864c39efb0edfba6c` | small | 2 | 40 | 41.25 / 42.16 | [release](https://github.com/seshadri-c/Machine-Translation-Transformers/releases/tag/v2.0-checkpoints) |

Selection rule: for each config the seed with the highest **validation** beam-5 BLEU (never the test score). The seed-to-seed spread, which is the honest uncertainty, is in `results/RESULTS.md`.

## Model card

- **Task**: German -> English translation of image captions (Multi30k task 1). Not a general-purpose translator.
- **Architecture**: encoder-decoder Transformer written from scratch (pre-norm, tied embeddings); `base` = 6 layers / d_model 512 / 8 heads / 48.2M params, `small` = 3 layers / 256 / 4 heads / 7.6M params.
- **Training data**: Multi30k train (29,000 pairs) only; joint 8k BPE vocabulary built on train only.
- **Evaluation**: sacreBLEU (cased, 13a, detokenised) -- signature `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.4.3`. Protocol in `docs/PROTOCOL.md`.
- **Limitations**: in-domain Flickr captions (~12 words per sentence); quality drops on 2017 MSCOCO and on text unlike image descriptions; trained on one small corpus, so rare words and long sentences are error-prone (see `docs/SAMPLES.md`). No safety filtering of the (public, crowd-sourced) training text.
- **Licence**: code licence to be set by the repository owner (no LICENSE file exists yet). Multi30k is distributed by its authors under CC BY-NC-SA 4.0 per its repository (the Flickr30k descriptions carry their own terms), so treat the weights as research-use only.

## Evaluate / use

```bash
sha256sum -c checkpoints/SHA256SUMS
python -m mt_transformer.evaluate --ckpt checkpoints/<file>.pt --out results/eval/check.json
```

```python
from mt_transformer.evaluate import load
from mt_transformer.decode import translate
model, tok, ck = load('checkpoints/<file>.pt', 'cuda')
print(translate(model, tok, ['Ein Mann sitzt auf einer Bank.'], 'beam', beam=5, alpha=0.6))
```
