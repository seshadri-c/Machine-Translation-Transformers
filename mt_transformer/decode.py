"""Batched greedy and beam-search decoding (no KV cache; Multi30k sentences are short)."""
import torch
import torch.nn.functional as F

from .data import BOS, EOS, PAD, pad_batch
from .model import make_pad_mask, subsequent_mask


def _next_logp(model, memory, src_mask, ys):
    tgt_mask = subsequent_mask(ys.size(1), ys.device)
    out = model.decode(memory, src_mask, ys, tgt_mask)[:, -1]
    logp = F.log_softmax(model.generator(out).float(), dim=-1)
    logp[:, PAD] = float("-inf")
    logp[:, BOS] = float("-inf")
    return logp


@torch.no_grad()
def greedy(model, src, max_len=None):
    model.eval()
    B = src.size(0)
    max_len = max_len or int(src.size(1) * 1.5) + 10
    src_mask = make_pad_mask(src, PAD)
    memory = model.encode(src, src_mask)
    ys = torch.full((B, 1), BOS, dtype=torch.long, device=src.device)
    done = torch.zeros(B, dtype=torch.bool, device=src.device)
    for _ in range(max_len):
        nxt = _next_logp(model, memory, src_mask, ys).argmax(-1)
        nxt = nxt.masked_fill(done, PAD)
        ys = torch.cat([ys, nxt.unsqueeze(1)], 1)
        done |= nxt == EOS
        if done.all():
            break
    return [_strip(r.tolist()) for r in ys[:, 1:]]


def _strip(ids):
    out = []
    for i in ids:
        if i in (EOS, PAD):
            break
        out.append(i)
    return out


def length_penalty(length, alpha):
    return ((5.0 + length) / 6.0) ** alpha  # GNMT (Wu et al. 2016); alpha=0 -> none


@torch.no_grad()
def beam_search(model, src, beam=5, alpha=0.6, max_len=None):
    """Returns best hypothesis (list of ids) per source. Hypothesis score = sum logp / lp(len incl. <eos>)."""
    model.eval()
    B, K, dev = src.size(0), beam, src.device
    max_len = max_len or int(src.size(1) * 1.5) + 10
    src_mask = make_pad_mask(src, PAD)
    memory = model.encode(src, src_mask)
    memory = memory.repeat_interleave(K, 0)
    src_mask = src_mask.repeat_interleave(K, 0)
    V = model.cfg.vocab_size
    ys = torch.full((B * K, 1), BOS, dtype=torch.long, device=dev)
    scores = torch.zeros(B, K, device=dev)
    scores[:, 1:] = float("-inf")  # only one live beam at t=0
    finished = [[] for _ in range(B)]  # (normalised score, ids)
    done = [False] * B
    for t in range(max_len):
        logp = _next_logp(model, memory, src_mask, ys)            # (B*K, V)
        cand = (scores.view(B * K, 1) + logp).view(B, K * V)
        top_v, top_i = cand.topk(2 * K, dim=-1)
        top_v, top_i = top_v.cpu().tolist(), top_i.cpu().tolist()
        new_src_idx, new_tok, new_scores = [], [], []
        for b in range(B):
            keep = []
            if not done[b]:
                for rank, (v, i) in enumerate(zip(top_v[b], top_i[b])):
                    if v == float("-inf"):
                        continue
                    beam_i, tok = divmod(i, V)
                    if tok == EOS:
                        if rank < K:
                            hyp = ys[b * K + beam_i, 1:].tolist()
                            finished[b].append((v / length_penalty(t + 1, alpha), hyp))
                    else:
                        keep.append((v, b * K + beam_i, tok))
                    if len(keep) == K:
                        break
                if len(finished[b]) >= K:
                    done[b] = True
            while len(keep) < K:  # pad (finished sentences / rare dead beams)
                keep.append((float("-inf"), b * K, PAD))
            for v, g, tok in keep:
                new_scores.append(v); new_src_idx.append(g); new_tok.append(tok)
        if all(done):
            break
        idx = torch.tensor(new_src_idx, device=dev)
        ys = torch.cat([ys[idx], torch.tensor(new_tok, device=dev).unsqueeze(1)], 1)
        scores = torch.tensor(new_scores, device=dev).view(B, K)
    out = []
    for b in range(B):
        if not finished[b]:  # hit max_len: take the live beams
            for k in range(K):
                s = scores[b, k].item()
                if s > float("-inf"):
                    finished[b].append((s / length_penalty(max_len, alpha), _strip(ys[b * K + k, 1:].tolist())))
        out.append(max(finished[b], key=lambda x: x[0])[1] if finished[b] else [])
    return out


def translate(model, tok, sentences, mode="greedy", beam=5, alpha=0.6, batch_size=64, device="cuda"):
    """Translate raw German sentences; returns detokenised English strings in input order."""
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))
    hyps = [None] * len(sentences)
    for s in range(0, len(order), batch_size):
        ids = order[s:s + batch_size]
        src = pad_batch([tok.encode(sentences[i])[:200] + [EOS] for i in ids]).to(device)
        res = greedy(model, src) if mode == "greedy" else beam_search(model, src, beam, alpha)
        for i, r in zip(ids, res):
            hyps[i] = tok.decode(r)
    return hyps
