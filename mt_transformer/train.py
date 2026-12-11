"""Train one model. Model selection / early stopping use VALIDATION BLEU only (greedy, sacreBLEU).

    python -m mt_transformer.train --config base --seed 0 --out runs/base_s0
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch

from . import data as D
from .decode import translate
from .losses import LabelSmoothingLoss
from .metrics import score
from .model import ModelConfig, Transformer
from .optim import NoamOpt

CONFIGS = {
    # the 2020 repo's architecture (Vaswani et al. "base") on a 29k-pair corpus
    "base": dict(d_model=512, n_heads=8, d_ff=2048, n_layers=6, dropout=0.1),
    # smaller model; usually better on Multi30k-sized data
    "small": dict(d_model=256, n_heads=4, d_ff=1024, n_layers=3, dropout=0.3),
}


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def require_cuda():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available: refusing to train on CPU (use --allow_cpu for debugging).")
    torch.zeros(1).cuda()


@torch.no_grad()
def val_loss(model, crit, pairs, bs, dev):
    model.eval()
    tot, n = 0.0, 0
    nll_tot = 0.0
    for src, tin, tout in D.batches(pairs, bs, shuffle=False):
        src, tin, tout = src.to(dev), tin.to(dev), tout.to(dev)
        logits = model(src, tin)
        l, k = crit(logits, tout)
        tot += l.item() * k.item(); n += k.item()
        lp = torch.log_softmax(logits.float(), -1)
        nll_tot += -lp.gather(-1, tout.unsqueeze(-1)).squeeze(-1)[tout != D.PAD].sum().item()
    return tot / n, nll_tot / n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=CONFIGS, default="base")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data_dir", default="data/multi30k")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab_size", type=int, default=8000)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=10, help="stop after this many epochs without val-BLEU gain")
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--lr_factor", type=float, default=1.0)
    ap.add_argument("--smoothing", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--allow_cpu", action="store_true")
    a = ap.parse_args(argv)

    if not a.allow_cpu:
        require_cuda()
    dev = "cuda" if torch.cuda.is_available() and not a.allow_cpu else "cpu"
    os.makedirs(a.out, exist_ok=True)
    set_seed(a.seed)

    D.download(a.data_dir)
    spm_prefix = os.path.join(a.data_dir, f"spm_bpe{a.vocab_size}")
    if not os.path.exists(spm_prefix + ".model"):
        D.train_spm(a.data_dir, spm_prefix, a.vocab_size)
    tok = D.Tok(spm_prefix + ".model")
    spm_bytes = open(spm_prefix + ".model", "rb").read()

    tr_de, tr_en = D.load_split(a.data_dir, "train")
    va_de, va_en = D.load_split(a.data_dir, "val")
    train_pairs = D.encode_pairs(tok, tr_de, tr_en)
    val_pairs = D.encode_pairs(tok, va_de, va_en, max_len=10 ** 6)
    print(f"train pairs {len(train_pairs)}/{len(tr_de)}  val pairs {len(val_pairs)}/{len(va_de)}", flush=True)

    cfg = ModelConfig(vocab_size=tok.vocab_size, pad_id=D.PAD, **CONFIGS[a.config])
    model = Transformer(cfg).to(dev)
    print(f"config {a.config}: {model.n_params()/1e6:.1f}M params", flush=True)
    crit = LabelSmoothingLoss(cfg.vocab_size, D.PAD, a.smoothing)
    opt = NoamOpt(model.parameters(), cfg.d_model, a.warmup, a.lr_factor)

    best, bad, hist = -1.0, 0, []
    ckpt_path = os.path.join(a.out, "best.pt")
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for src, tin, tout in D.batches(train_pairs, a.batch_size, True, seed=a.seed * 1000 + epoch):
            src, tin, tout = src.to(dev), tin.to(dev), tout.to(dev)
            loss, k = crit(model(src, tin), tout)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            lr = opt.step()
            tot += loss.item() * k.item(); n += k.item()
        vl, vnll = val_loss(model, crit, val_pairs, a.batch_size, dev)
        hyp = translate(model, tok, va_de, "greedy", device=dev)
        vb = score(hyp, va_en)["bleu"]
        rec = dict(epoch=epoch, train_loss=tot / n, val_loss=vl, val_nll=vnll, val_bleu_greedy=vb, lr=lr,
                   seconds=round(time.time() - t0, 1))
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        if vb > best:
            best, bad = vb, 0
            torch.save({"model": model.state_dict(), "cfg": cfg.to_dict(), "config_name": a.config,
                        "args": vars(a), "epoch": epoch, "val_bleu_greedy": vb, "spm_model": spm_bytes}, ckpt_path)
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stop at epoch {epoch} (best val BLEU {best:.2f})", flush=True)
                break
    json.dump({"args": vars(a), "n_params": model.n_params(), "best_val_bleu_greedy": best, "history": hist,
               "torch": torch.__version__}, open(os.path.join(a.out, "train_log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
