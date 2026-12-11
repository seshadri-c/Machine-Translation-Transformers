import torch
import torch.nn as nn
import torch.nn.functional as F


class LabelSmoothingLoss(nn.Module):
    """Label-smoothed cross entropy, summed over non-pad tokens and divided by the token count.

    Target distribution: 1-eps on the gold class, eps/(V-2) on every other non-pad class, 0 on pad
    (as in the Annotated Transformer). Returns (mean loss per token, number of tokens).
    """

    def __init__(self, vocab_size, pad_id, smoothing=0.1):
        super().__init__()
        self.V, self.pad, self.eps = vocab_size, pad_id, smoothing

    def forward(self, logits, target):
        logp = F.log_softmax(logits.float(), dim=-1).view(-1, self.V)
        target = target.reshape(-1)
        true = torch.full_like(logp, self.eps / (self.V - 2))
        true.scatter_(1, target.unsqueeze(1), 1.0 - self.eps)
        true[:, self.pad] = 0.0
        keep = target != self.pad
        true = true * keep.unsqueeze(1)
        loss = F.kl_div(logp, true, reduction="sum")
        n = keep.sum()
        return loss / n.clamp(min=1), n
