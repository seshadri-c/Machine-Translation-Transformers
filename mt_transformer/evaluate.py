"""Evaluate a checkpoint: greedy and beam search, sacreBLEU on detokenised text.

    python -m mt_transformer.evaluate --ckpt runs/base_s0/best.pt --out results/eval/base_s0.json

The beam-search length-penalty alpha is chosen on the VALIDATION set (grid below) and then applied
unchanged to every test set.
"""
import argparse
import json
import os

import torch

from . import data as D
from .decode import translate
from .metrics import score
from .model import ModelConfig, Transformer

TEST_SETS = ["test_2016_flickr", "test_2017_flickr", "test_2018_flickr", "test_2017_mscoco"]
ALPHAS = [0.0, 0.6, 1.0]


def load(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = Transformer(ModelConfig(**ck["cfg"]))
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), D.Tok(model_bytes=ck["spm_model"]), ck


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_dir", default="data/multi30k")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hyp_dir", default=None, help="write hypothesis files here")
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--allow_cpu", action="store_true")
    a = ap.parse_args(argv)
    if not a.allow_cpu and not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok, ck = load(a.ckpt, dev)
    D.download(a.data_dir)

    va_de, va_en = D.load_split(a.data_dir, "val")
    val = {"greedy": score(translate(model, tok, va_de, "greedy", device=dev), va_en)}
    for al in ALPHAS:
        val[f"beam{a.beam}_alpha{al}"] = score(translate(model, tok, va_de, "beam", a.beam, al, device=dev), va_en)
    best_alpha = max(ALPHAS, key=lambda al: val[f"beam{a.beam}_alpha{al}"]["bleu"])
    res = {"ckpt": os.path.basename(os.path.dirname(a.ckpt)), "config": ck["config_name"], "seed": ck["args"]["seed"],
           "best_epoch": ck["epoch"], "beam": a.beam, "beam_alpha_chosen_on_val": best_alpha, "val": val, "test": {}}
    for split in ["val"] + TEST_SETS:
        de, en = D.load_split(a.data_dir, split)
        out = {}
        for mode, kw in (("greedy", {}), (f"beam{a.beam}", dict(beam=a.beam, alpha=best_alpha))):
            hyps = translate(model, tok, de, "greedy" if mode == "greedy" else "beam", device=dev, **kw)
            out[mode] = score(hyps, en)
            if a.hyp_dir:
                os.makedirs(a.hyp_dir, exist_ok=True)
                base = os.path.splitext(os.path.basename(a.out))[0]
                with open(os.path.join(a.hyp_dir, f"{base}.{split}.{mode}.en"), "w", encoding="utf-8") as f:
                    f.write("\n".join(hyps) + "\n")
        if split != "val":
            res["test"][split] = out
        print(split, {m: v["bleu"] for m, v in out.items()}, flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
