"""Build docs/SAMPLES.md: sample translations (first-N, random, and worst-sentence-BLEU failures) for one run.

    python scripts/samples.py CONFIG SEED [N]
"""
import random
import sys

import sacrebleu

cfg, seed = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 6
base = f"results/hyps/{cfg}_s{seed}.test_2016_flickr.beam5.en"
hyp = open(base, encoding="utf-8").read().split("\n")[:-1]
src = open("data/multi30k/test_2016_flickr.de", encoding="utf-8").read().split("\n")[:-1]
ref = open("data/multi30k/test_2016_flickr.en", encoding="utf-8").read().split("\n")[:-1]
sb = [sacrebleu.sentence_bleu(h, [r]).score for h, r in zip(hyp, ref)]
rnd = random.Random(0).sample(range(len(src)), n)
worst = sorted(range(len(src)), key=lambda i: sb[i])
worst = [i for i in worst if len(ref[i].split()) >= 6][:n]
esc = lambda s: s.replace("|", "\\|")
out = [f"# Sample translations ({cfg}, seed {seed}, beam 5, Flickr 2016 test)", "",
       "Random sentences (fixed RNG seed 0, not cherry-picked) and the lowest sentence-BLEU failures "
       "(reference at least 6 words).", ""]
for title, ids in (("Random sample", rnd), ("Failure cases (lowest sentence BLEU)", worst)):
    out += [f"## {title}", "", "| German source | Reference | Model output | sent-BLEU |", "|---|---|---|---|"]
    out += [f"| {esc(src[i])} | {esc(ref[i])} | {esc(hyp[i])} | {sb[i]:.1f} |" for i in ids] + [""]
open("docs/SAMPLES.md", "w", encoding="utf-8").write("\n".join(out))
print("\n".join(out))
