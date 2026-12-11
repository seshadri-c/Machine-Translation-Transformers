"""Plot validation loss / validation BLEU per epoch for every run -> docs/training_curves.png"""
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
colors = {"base": "#1f77b4", "small": "#d95f02"}
for p in sorted(glob.glob("results/train_*.json")):
    d = json.load(open(p)); c = d["args"]["config"]; h = d["history"]
    ax[0].plot([r["epoch"] for r in h], [r["val_nll"] for r in h], color=colors[c], alpha=.6, lw=1)
    ax[1].plot([r["epoch"] for r in h], [r["val_bleu_greedy"] for r in h], color=colors[c], alpha=.6, lw=1)
ax[0].set(xlabel="epoch", ylabel="validation NLL per token", title="Validation loss")
ax[1].set(xlabel="epoch", ylabel="validation BLEU (greedy)", title="Validation BLEU")
for k, v in colors.items():
    ax[1].plot([], [], color=v, label=k)
ax[1].legend()
fig.tight_layout(); fig.savefig("docs/training_curves.png", dpi=140)
