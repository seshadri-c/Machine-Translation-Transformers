# Machine Translation with Transformers (German to English, Multi30k)

A from-scratch PyTorch implementation of the Transformer encoder-decoder ("Attention Is All You Need"), trained and evaluated on Multi30k German->English. Attention, positional encoding, feed-forward blocks, label smoothing, the Noam schedule, greedy decoding and beam search are all implemented in `mt_transformer/` (no `nn.Transformer`, no torchtext).

**Note on history.** The 2020 version of this repository never recorded a BLEU score (the BLEU fields in its logs are empty or 0.0) and contained several bugs that make its logs unreliable (see `docs/PROTOCOL.md`). Everything under `legacy/` is that original code, kept for reference only. The numbers below are the first measured evaluation, from the rewritten code.

## Results

Multi30k task 1, standard splits (train 29,000 / val 1,014 / **test = 2016 Flickr, 1,000**). sacreBLEU on detokenised, cased text, mean +- sample std over 5 seeds. Model selection and early stopping use validation BLEU only; the beam length penalty is chosen on validation. Protocol and caveats: [`docs/PROTOCOL.md`](docs/PROTOCOL.md). Full tables (chrF, per-seed): [`results/RESULTS.md`](results/RESULTS.md).

| Config | Params | Decoding | Flickr 2016 (main) | Flickr 2017 | Flickr 2018 | MSCOCO 2017 (out of domain) |
|---|---|---|---|---|---|---|
| `small` (3 layers, d=256) | 7.6M | greedy | 41.34 +- 0.31 | 37.42 +- 0.76 | 33.95 +- 0.34 | 28.75 +- 0.46 |
| `small` | | beam 5 | **42.32 +- 0.23** | **38.60 +- 0.43** | **34.78 +- 0.34** | **29.86 +- 0.62** |
| `base` (6 layers, d=512; the 2020 architecture) | 48.2M | greedy | 38.54 +- 0.51 | 33.36 +- 0.88 | 29.62 +- 0.61 | 25.54 +- 1.10 |
| `base` | | beam 5 | 39.36 +- 0.52 | 35.16 +- 0.54 | 31.01 +- 0.53 | 27.33 +- 0.66 |

Validation BLEU (beam 5): small 43.26 +- 0.22, base 40.05 +- 0.42. Beam search adds roughly +0.8 to +1.8 BLEU over greedy. The smaller model beats the original-size model by about 3 BLEU on the main test set (well outside seed noise): with only 29k sentence pairs the 48M-parameter model overfits after ~12 epochs (validation loss rises, see the curves below), while selecting on validation BLEU keeps it from getting worse.

Remarks: the beam length penalty alpha picked on validation was 1.0 for 9 of 10 models (the largest value in the grid, so a wider grid might help slightly); training/validation text contains HTML entities such as `&amp;` that the model reproduces (`Texas A&amp;M`), which costs a little BLEU on affected sentences and is left as in the official data.

sacreBLEU signature: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.4.3`. Scores are not comparable with papers that report `multi-bleu.perl` BLEU on tokenised text.

![training curves](docs/training_curves.png)

Sample translations, including failure cases: [`docs/SAMPLES.md`](docs/SAMPLES.md).

Technical report (PDF): [`docs/REPORT.pdf`](docs/REPORT.pdf).

## Pilot and hyper-parameters

Nothing was tuned. The two configurations (the original 6x512 architecture and a smaller one) and the training recipe (label smoothing 0.1, Noam with 2000 warm-up steps, batch 128, dropout 0.1 / 0.3) were fixed before the main runs. A seed-0 pilot of each config only checked that training and validation BLEU behave sensibly (it reached ~41 greedy val BLEU for `small`; the `base` pilot was stopped after a few epochs because the main runs replace it). No hyper-parameter was changed afterwards, and no decision ever used a test set.

## Limitations

- Image-caption domain only; scores drop on the out-of-domain MSCOCO set. Single reference per sentence, so differences under ~0.5 BLEU are within seed noise.
- Trained on 29k sentence pairs only, so rare words, names and long sentences are error-prone (see failure cases).
- Beam search has no KV cache: correct, but slow on long inputs.
- The test set was never used for any decision, but a 10-epoch smoke test of the evaluation script on a pilot checkpoint did print its test scores once (that checkpoint is not part of the results).

## Quickstart

```bash
bash scripts/setup_env.sh .venv && source .venv/bin/activate   # Python 3.10, torch 2.5.1 (CUDA 12.1 wheels), pinned in requirements.txt
bash scripts/download_data.sh                                   # Multi30k from github.com/multi30k/dataset -> data/multi30k (not committed)
python -m pytest -q tests                                       # CPU unit tests (~20 s)
python -m mt_transformer.train --config base --seed 0 --out runs/base_s0     # needs a GPU; ~15 s/epoch for small and ~30-70 s/epoch for base on a 2080 Ti / 1080 Ti
python -m mt_transformer.evaluate --ckpt runs/base_s0/best.pt --out results/eval/base_s0.json
bash scripts/run_queue.sh small "0 1 2 3 4"                     # all seeds of one config (train + evaluate)
python scripts/aggregate.py                                     # -> results/RESULTS.md
```

Translate with a released checkpoint:

```python
from mt_transformer.evaluate import load
from mt_transformer.decode import translate
model, tok, ck = load("checkpoints/mt-transformer-small-seedN.pt", "cuda")
print(translate(model, tok, ["Ein Hund rennt am Strand."], "beam", beam=5, alpha=0.6))
```

## Repository layout

```
mt_transformer/   model.py losses.py optim.py data.py decode.py metrics.py train.py evaluate.py
tests/            attention vs torch.nn.MultiheadAttention, masks, label smoothing, Noam, copy task, beam==greedy
scripts/          setup_env.sh download_data.sh run_queue.sh aggregate.py samples.py package_checkpoints.py plot_curves.py
results/          eval/*.json (per run, with sacreBLEU signature), train_*.json (per-epoch logs), RESULTS.md, hyps/ (translations)
docs/             PROTOCOL.md, SAMPLES.md, training_curves.png
checkpoints/      README.md (table, sha256, model card), SHA256SUMS; weights are not committed
legacy/           the original 2020 code, data archives and logs (unchanged)
```

## Checkpoints

See [`checkpoints/README.md`](checkpoints/README.md) for file names, sizes, sha256 and the model card. Download links: hash only (not uploaded).

## Data and licence notes

Multi30k (Elliott et al., 2016) is not stored in this repository; `scripts/download_data.sh` fetches it from the official repository. Check its licence (CC BY-NC-SA 4.0 as stated there; Flickr30k descriptions carry their own terms) before redistributing data or derived weights. The small archives under `legacy/data` were already in the repository before this rewrite. Code licence: to be set by the repository owner.

## References

Vaswani et al., *Attention Is All You Need*, 2017. Elliott et al., *Multi30K: Multilingual English-German Image Descriptions*, 2016. Post, *A Call for Clarity in Reporting BLEU Scores* (sacreBLEU), 2018. Wu et al., *Google's NMT System*, 2016 (length penalty). Rush, *The Annotated Transformer*.

## Licence

Code: MIT (see [LICENSE](LICENSE)). Datasets and pretrained models used here keep their own licences; no dataset is redistributed. Trained weights follow the terms of the data they were trained on (see the checkpoint cards).
