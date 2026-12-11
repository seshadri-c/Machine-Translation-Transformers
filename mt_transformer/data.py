"""Multi30k download, SentencePiece vocabulary (train split only), batching.

Text stays cased and untokenised on disk; subword segmentation is done by a joint SentencePiece BPE
model trained on the *training* split only. Decoding a hypothesis is `spm.decode`, which returns
detokenised text that sacreBLEU can score directly.
"""
import gzip
import hashlib
import os
import random
import urllib.request

import sentencepiece as spm
import torch

BASE_URL = "https://github.com/multi30k/dataset/raw/master/data/task1/raw/"
# split name -> expected number of lines (checked after download)
SPLITS = {
    "train": 29000, "val": 1014,
    "test_2016_flickr": 1000, "test_2017_flickr": 1000,
    "test_2017_mscoco": 461, "test_2018_flickr": 1071,
}
PAD, UNK, BOS, EOS = 0, 1, 2, 3


def download(data_dir):
    os.makedirs(data_dir, exist_ok=True)
    for split, n in SPLITS.items():
        for lang in ("de", "en"):
            txt = os.path.join(data_dir, f"{split}.{lang}")
            if not os.path.exists(txt):
                url = f"{BASE_URL}{split}.{lang}.gz"
                print("downloading", url)
                gz, _ = urllib.request.urlretrieve(url, txt + ".gz")
                with gzip.open(gz, "rt", encoding="utf-8") as f, open(txt, "w", encoding="utf-8") as g:
                    g.write(f.read())
                os.remove(gz)
            lines = read_lines(txt)
            assert len(lines) == n, f"{txt}: expected {n} lines, got {len(lines)}"


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [l.rstrip("\n") for l in f]


def load_split(data_dir, split):
    return read_lines(os.path.join(data_dir, f"{split}.de")), read_lines(os.path.join(data_dir, f"{split}.en"))


def train_spm(data_dir, prefix, vocab_size=8000):
    """Joint BPE trained on the training split (de + en) only."""
    de, en = load_split(data_dir, "train")
    corpus = prefix + ".train_corpus.txt"
    with open(corpus, "w", encoding="utf-8") as f:
        f.write("\n".join(de + en) + "\n")
    spm.SentencePieceTrainer.train(
        input=corpus, model_prefix=prefix, vocab_size=vocab_size, model_type="bpe",
        character_coverage=1.0, pad_id=PAD, unk_id=UNK, bos_id=BOS, eos_id=EOS,
        input_sentence_size=0, num_threads=4, minloglevel=2)
    os.remove(corpus)


class Tok:
    def __init__(self, model_path=None, model_bytes=None):
        self.sp = spm.SentencePieceProcessor()
        if model_bytes is not None:
            self.sp.load_from_serialized_proto(model_bytes)
        else:
            self.sp.load(model_path)

    @property
    def vocab_size(self):
        return self.sp.get_piece_size()

    def encode(self, text):
        return self.sp.encode(text)

    def decode(self, ids):
        ids = [i for i in ids if i not in (PAD, BOS, EOS)]
        return self.sp.decode(ids)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def encode_pairs(tok, src_lines, tgt_lines, max_len=100):
    """Encode and drop pairs that are empty or longer than max_len subwords (train only)."""
    out = []
    for s, t in zip(src_lines, tgt_lines):
        si, ti = tok.encode(s), tok.encode(t)
        if 0 < len(si) <= max_len and 0 < len(ti) <= max_len:
            out.append((si, ti))
    return out


def pad_batch(seqs, pad=PAD):
    m = max(len(s) for s in seqs)
    return torch.tensor([s + [pad] * (m - len(s)) for s in seqs], dtype=torch.long)


def batches(pairs, batch_size, shuffle, seed=0):
    """Yield (src, tgt_in, tgt_out). src = x + <eos>; tgt_in = <bos> y; tgt_out = y <eos>."""
    idx = list(range(len(pairs)))
    if shuffle:
        random.Random(seed).shuffle(idx)
    for i in range(0, len(idx), batch_size):
        chunk = [pairs[j] for j in idx[i:i + batch_size]]
        src = pad_batch([s + [EOS] for s, _ in chunk])
        tin = pad_batch([[BOS] + t for _, t in chunk])
        tout = pad_batch([t + [EOS] for _, t in chunk])
        yield src, tin, tout
