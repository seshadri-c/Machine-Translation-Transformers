import math

import torch
import torch.nn as nn

from mt_transformer.decode import beam_search, greedy
from mt_transformer.losses import LabelSmoothingLoss
from mt_transformer.model import (ModelConfig, MultiHeadAttention, Transformer, make_pad_mask, make_tgt_mask,
                                  subsequent_mask)
from mt_transformer.optim import NoamOpt, noam_rate

PAD, BOS, EOS = 0, 2, 3


def test_attention_matches_torch_mha():
    torch.manual_seed(0)
    d, h = 32, 4
    mine = MultiHeadAttention(h, d, dropout=0.0).eval()
    ref = nn.MultiheadAttention(d, h, dropout=0.0, batch_first=True).eval()
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([mine.q_proj.weight, mine.k_proj.weight, mine.v_proj.weight]))
        ref.in_proj_bias.copy_(torch.cat([mine.q_proj.bias, mine.k_proj.bias, mine.v_proj.bias]))
        ref.out_proj.weight.copy_(mine.o_proj.weight); ref.out_proj.bias.copy_(mine.o_proj.bias)
    q, kv = torch.randn(3, 5, d), torch.randn(3, 7, d)
    keep = torch.ones(3, 5, 7, dtype=torch.bool)
    keep[0, :, 5:] = False; keep[1, :, 3:] = False  # padded keys
    out = mine(q, kv, kv, keep)
    expect, _ = ref(q, kv, kv, attn_mask=(~keep).repeat_interleave(h, 0))
    assert torch.allclose(out, expect, atol=1e-5)


def test_causal_and_pad_masks():
    m = subsequent_mask(4)[0]
    assert m.tolist() == [[True, False, False, False], [True, True, False, False],
                          [True, True, True, False], [True, True, True, True]]
    tgt = torch.tensor([[2, 5, 6, 0, 0]])
    tm = make_tgt_mask(tgt, PAD)[0]
    assert not tm[0, 1] and tm[2, 1] and not tm[2, 3] and not tm[4, 3]  # no future, no pad keys
    assert make_pad_mask(tgt, PAD).tolist() == [[[True, True, True, False, False]]]


def test_no_future_leak_and_pad_invariance():
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=20, d_model=32, n_heads=4, d_ff=64, n_layers=2, dropout=0.0)
    m = Transformer(cfg).eval()
    src = torch.randint(4, 20, (2, 6)); tin = torch.randint(4, 20, (2, 5))
    base = m(src, tin)
    tin2 = tin.clone(); tin2[:, 4] = (tin2[:, 4] + 1) % 16 + 4  # change last input token
    assert torch.allclose(m(src, tin2)[:, :4], base[:, :4], atol=1e-5)  # earlier positions unchanged
    src_pad = torch.cat([src, torch.zeros(2, 3, dtype=torch.long)], 1)  # right-pad source
    assert torch.allclose(m(src_pad, tin), base, atol=1e-5)


def test_eval_is_deterministic_train_is_not():
    cfg = ModelConfig(vocab_size=20, d_model=32, n_heads=4, d_ff=64, n_layers=2, dropout=0.5)
    m = Transformer(cfg)
    src = torch.randint(4, 20, (2, 6)); tin = torch.randint(4, 20, (2, 5))
    m.eval()
    assert torch.equal(m(src, tin), m(src, tin))  # attention dropout is off in eval (a bug in the 2020 code)
    m.train()
    assert not torch.equal(m(src, tin), m(src, tin))


def test_label_smoothing_values():
    V, eps = 6, 0.1
    crit = LabelSmoothingLoss(V, PAD, eps)
    logits = torch.randn(1, 3, V)
    target = torch.tensor([[2, 4, PAD]])
    loss, n = crit(logits, target)
    assert n.item() == 2
    lp = torch.log_softmax(logits, -1)[0]
    exp = 0.0
    for pos, t in enumerate([2, 4]):
        dist = torch.full((V,), eps / (V - 2)); dist[t] = 1 - eps; dist[PAD] = 0
        exp += (dist[dist > 0] * (dist[dist > 0].log() - lp[pos][dist > 0])).sum().item()
    assert math.isclose(loss.item(), exp / 2, rel_tol=1e-5)
    # eps=0 equals plain cross entropy over non-pad tokens
    l0, _ = LabelSmoothingLoss(V, PAD, 0.0)(logits, target)
    ce = nn.functional.cross_entropy(logits.view(-1, V), target.view(-1), ignore_index=PAD)
    assert math.isclose(l0.item(), ce.item(), rel_tol=1e-5)


def test_noam_schedule():
    d, w = 512, 4000
    assert math.isclose(noam_rate(w, d, w), d ** -0.5 * w ** -0.5)       # peak at warmup
    assert noam_rate(100, d, w) < noam_rate(2000, d, w) < noam_rate(w, d, w)  # linear ramp
    assert noam_rate(8000, d, w) < noam_rate(w, d, w)                      # inverse-sqrt decay
    assert math.isclose(noam_rate(16000, d, w) / noam_rate(4000, d, w), 0.5, rel_tol=1e-9)
    p = nn.Parameter(torch.zeros(1)); o = NoamOpt([p], d, w, factor=2.0)
    p.grad = torch.ones(1); lr = o.step()
    assert math.isclose(lr, 2.0 * noam_rate(1, d, w)) and o.optimizer.param_groups[0]["lr"] == lr


def _copy_batch(n, T, V=12):
    x = torch.randint(4, V, (n, T))
    src = torch.cat([x, torch.full((n, 1), EOS)], 1)
    tin = torch.cat([torch.full((n, 1), BOS), x], 1)
    tout = torch.cat([x, torch.full((n, 1), EOS)], 1)
    return src, tin, tout


def test_copy_task_converges_and_decoders_agree():
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=12, d_model=64, n_heads=4, d_ff=128, n_layers=2, dropout=0.0)
    m = Transformer(cfg)
    crit = LabelSmoothingLoss(12, PAD, 0.0)
    opt = NoamOpt(m.parameters(), 64, 100, 1.0)
    for _ in range(500):
        src, tin, tout = _copy_batch(64, 6)
        loss, _ = crit(m(src, tin), tout)
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.1
    src, _, tout = _copy_batch(32, 6)  # fresh sequences never seen in training
    g = greedy(m, src)
    exact = lambda hyps: sum(h == t[:-1].tolist() for h, t in zip(hyps, tout)) / len(hyps)
    assert exact(g) >= 0.9
    b1 = beam_search(m, src, beam=1, alpha=0.0)
    assert b1 == g                                  # beam 1 == greedy
    b5 = beam_search(m, src, beam=5, alpha=0.6)
    assert exact(b5) >= 0.9
