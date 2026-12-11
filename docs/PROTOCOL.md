# Evaluation protocol

## Data
- Multi30k task 1 (German -> English), the standard splits from the official
  [multi30k/dataset](https://github.com/multi30k/dataset) repository: train 29,000, val 1,014,
  **test = 2016 Flickr test (1,000)**. Extra test sets reported separately: 2017 Flickr (1,000),
  2018 Flickr (1,071), 2017 MSCOCO (461; out-of-domain captions).
- Downloaded by `scripts/download_data.sh` and line counts are asserted; nothing is committed.
- Text is **cased and untokenised** on disk. (The 2020 code upper-cased the training text, which makes
  the model emit upper-case-only vocabulary and distorts any BLEU computed against cased references.)
- Subwords: one **joint SentencePiece BPE model (8,000 pieces) trained on the training split only**
  (German + English). Val/test text never touches vocabulary building. Training pairs longer than
  100 subwords are dropped (none are removed in practice; see `train pairs` line in the logs).
  This replaces the 2020 word-level spaCy 2 / torchtext vocabulary (19,212 / 10,838 types), which maps
  every unseen word to an unknown token; with BPE there are practically no unknowns, and
  detokenisation is exact (`sp.decode`).

## Training
- Models: `base` = the 2020 architecture (6 layers, d_model 512, 8 heads, d_ff 2048, dropout 0.1, pre-norm
  as in the Annotated Transformer) and `small` (3 layers, d_model 256, 4 heads, d_ff 1024, dropout 0.3).
  Tied source/target embeddings and output projection (joint vocabulary).
- Label smoothing 0.1 (KL to the smoothed distribution), Noam schedule (Adam 0.9/0.98, eps 1e-9) with
  warmup 2000 steps and factor 1.0, batch 128 sentences, gradient clipping 1.0, fp32.
- 5 seeds (0-4) per config. Seeds change initialisation, dropout and data order.
- **Model selection and early stopping use validation BLEU only** (greedy, sacreBLEU, every epoch, patience
  10, max 80 epochs). The test sets are never used for any decision: no checkpoint picking, no
  hyper-parameter choice, no length-penalty choice.
- No hyper-parameter was tuned: configs and recipe were fixed a priori; a seed-0 pilot only verified that
  training works (see "Pilot" in the README). Everything is selected on validation data only.

## Decoding and scoring
- Greedy, and beam search (beam 5, GNMT length penalty `((5+len)/6)^alpha`). `alpha` is chosen **per model
  on validation BLEU** from {0, 0.6, 1.0} and then applied unchanged to all test sets.
- Hypotheses are detokenised text; references are the raw cased reference files.
- Scoring: sacreBLEU 2.4.3 with defaults (13a tokenisation, cased, exponential smoothing, 1 reference);
  the signature is stored in every results JSON. chrF is reported too. BLEU numbers from papers that
  use `multi-bleu.perl` on tokenised text are **not comparable** with these.
- Mean +- sample std (ddof=1) over the 5 seeds.

## Deviations from / bugs in the 2020 repository (all fixed here)
1. No BLEU was ever recorded (the BLEU fields in the logs are empty or 0.0), so the 2020 repo supports no
   quantitative claim. This release is the first measured evaluation.
2. All text was upper-cased; vocabulary came from the upper-cased train set while val/test were not.
3. Unknown words were mapped to index 2, which is also the padding index.
4. The last line of the train/val files was dropped (`[:-1]`) and the dataset class returned only the first
   10 pairs (`files[:10]`, apparently a leftover debugging slice) -- as committed, training would see 10 sentences.
5. `F.dropout` in attention had no `training` flag, so attention dropout stayed active at inference.
6. The loss was normalised by target length instead of the number of real tokens, and the validation loop
   passed a truthy flag that made it run backward passes.
7. Evaluation used `torchtext.data.metrics.bleu_score` on upper-cased, spaCy-tokenised text with greedy decoding
   (not a standard, comparable metric).
8. torchtext / spaCy 2 / torch 1.5 are dropped; the code is a package with unit tests.

## Known limitations
- Single-reference BLEU on a small, in-domain corpus; differences below ~0.5 BLEU are within seed noise.
- Multi30k test sets are image captions; scores do not transfer to other domains.
- Beam search is implemented without a KV cache: correct but slow for long inputs (fine for Multi30k).
- Model selection uses greedy val BLEU, so the beam-search numbers are not tuned beyond `alpha`.

## Reproducibility notes
- Torch 2.5.1+cu121, sacreBLEU 2.4.3, SentencePiece 0.2.0 (full `pip freeze` in `results/freeze.txt`). Runs used a mix of GTX 1080 Ti
  and RTX 2080 Ti GPUs, fp32, non-deterministic CUDA kernels, so re-running a seed gives close but not bit-identical numbers.
- The SentencePiece model is trained once per machine from the same training text; the copies used for all 10 runs have identical sha256.
- Raw data contains HTML entities (`&amp;`, `&quot;`); they are kept as is, in references and training targets alike.
