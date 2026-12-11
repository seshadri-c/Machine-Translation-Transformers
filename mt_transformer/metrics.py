import sacrebleu
from sacrebleu.metrics import BLEU, CHRF


def score(hyps, refs):
    """Corpus BLEU/chrF with sacreBLEU defaults (13a tokenisation, cased, exp smoothing) on detokenised text."""
    bleu = BLEU()
    b = bleu.corpus_score(hyps, [refs])
    c = CHRF().corpus_score(hyps, [refs])
    return {"bleu": round(b.score, 2), "chrf": round(c.score, 2), "signature": str(bleu.get_signature()),
            "sacrebleu_version": sacrebleu.__version__}
