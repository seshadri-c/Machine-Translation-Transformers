# Machine Translation with Transformers (German to English)

A from-scratch PyTorch implementation of the Transformer encoder-decoder from "Attention Is All You Need", applied to German-to-English translation on the Multi30k dataset. Every building block (multi-head attention, positional encoding, position-wise feed-forward, sublayer connections, label-smoothed loss and the Noam learning-rate schedule) is implemented in this repo rather than imported from a library.

![Logged loss values during training](docs/training_log_loss.png)

*Loss values extracted from `output.txt` (blocks headed "Training" and "Validation", in the order they appear in the log). The log is concatenated from more than one run, so this is plotted by position in the log rather than by epoch number.*

## Method

- **Model** (`make_transformer_model.py`, `transformer/`): encoder-decoder with N=6 layers, d_model=512, d_ff=2048, 8 attention heads, dropout 0.1, sinusoidal positional encodings and a linear + softmax generator.
- **Data pipeline** (`make_data_ready.py`, `make_vocab.py`, `data_loader.py`): downloads Multi30k, upper-cases and tokenises the text with spaCy (`de_core_news_sm`, `en_core_web_sm`), builds source/target vocabularies from the training split and creates padding and subsequent-position masks.
- **Training** (`train.py`): label smoothing 0.1, Noam optimiser (Adam with beta 0.9/0.98, 4000 warm-up steps), batch size 128, greedy decoding for sample outputs, per-epoch checkpoints.
- **Evaluation helpers:** `inference.py` uses torchtext's `bleu_score`; `toy_example.py` is the standard copy-task sanity check.

## Dataset

[Multi30k](https://github.com/multi30k/dataset) (WMT16 multimodal task 1): 29,000 training, 1,014 validation and 1,000 test sentence pairs. Vocabulary sizes in the training log are 19,212 (German source) and 10,838 (English target). The raw archives and extracted text files are included under `data/multi30k/`.

## Results

No final BLEU score is recorded in the repo (the BLEU fields in the logs are empty or 0.0), so no quantitative translation score is claimed here. The training log shows the loss falling steadily over about 138 logged epochs. Sample translations printed in `output.txt` after training progressed (source / reference / model output as logged):

| German source | Reference | Predicted |
|---|---|---|
| Ein Hund rennt am Strand. | A dog running on the beach | A dog running on a beach . . . . |
| Die Frau hält eine Geige. | The woman is holding a violin. | The woman is holding a violin . . . . |
| Drei Fußballspieler kämpfen um den Ballbesitz. | Three soccer players are battling for possession of the ball. | Three soccer players are tackling for the of the soccer . . the. |

Short sentences are translated well; long sentences still show errors and trailing repeated tokens, which is typical of greedy decoding with a model that has not been trained to convergence.

## Repository structure

```
transformer/                  Transformer building blocks (attention, encoder, decoder, embeddings, ...)
make_transformer_model.py     assembles the full encoder-decoder model
make_data_ready.py            downloads and unpacks Multi30k
make_vocab.py                 reads the data, tokenises with spaCy and builds vocabularies
data_loader.py                PyTorch dataset / collate function producing masks
label_smoothing.py, loss_backprop.py, optimizer.py, training_setup.py   loss, backprop and Noam schedule
train.py                      training / validation loop with checkpointing
inference.py                  greedy-decoding translation and BLEU helper
toy_example.py, real_world_example.py   copy-task and torchtext examples
script1.sh                    minimal launcher for train.py (add your own scheduler directives / env activation)
data/multi30k/                Multi30k archives and extracted text
output.txt, op_file.txt       raw training logs (machine paths/job identifiers replaced by <path>, <node>, <id>)
outputs/                      folder where train.py writes per-epoch sample translations (kept via .gitkeep)
requirements.txt              pinned dependencies (Python 3.5 era: torch 1.5.1, torchtext 0.6.0, spaCy 2.3.5)
docs/                         figure used in this README
```

## How to run

Inferred from `requirements.txt` and the scripts:

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt      # includes the spaCy de/en models listed there
mkdir -p checkpoints outputs         # checkpoints/ is where train.py saves; outputs/ holds sample translations
python train.py                      # trains on data/multi30k/uncompressed_data
```

`train.py` and `inference.py` save/load checkpoints in `./checkpoints/`, a relative placeholder (`checkpoint_dir` in `training_testing()` / `main()`); change it if you want them elsewhere. `make_data_ready.py` re-downloads the Multi30k archives if they are missing.
The original runs used a cluster and a different directory; those machine-specific paths were removed from the code and from the committed logs, so the logs show `<path>` where a directory used to be.
## Report and slides

This repository has no separate report or slides; the logs (`output.txt`, `op_file.txt`) are the only experiment records.

## Author

Seshadri Mazumder, IIIT Hyderabad. More work: [seshadri-c.github.io](https://seshadri-c.github.io)
