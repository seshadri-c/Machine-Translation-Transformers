from mt_transformer.data import batches, pad_batch
from mt_transformer.metrics import score


def test_batches_shapes_and_shift():
    pairs = [([5, 6], [7, 8, 9]), ([5], [7])]
    src, tin, tout = next(batches(pairs, 2, shuffle=False))
    assert src.tolist() == [[5, 6, 3], [5, 3, 0]]
    assert tin.tolist() == [[2, 7, 8, 9], [2, 7, 0, 0]]
    assert tout.tolist() == [[7, 8, 9, 3], [7, 3, 0, 0]]


def test_sacrebleu_identity_and_signature():
    s = score(["A man is running ."], ["A man is running ."])
    assert s["bleu"] == 100.0 and "nrefs:1" in s["signature"] and "tok:13a" in s["signature"] and "case:mixed" in s["signature"]
