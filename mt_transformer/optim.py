import torch


def noam_rate(step, d_model, warmup, factor=1.0):
    """lrate = factor * d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)  (step >= 1)."""
    step = max(step, 1)
    return factor * d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


class NoamOpt:
    def __init__(self, params, d_model, warmup=4000, factor=1.0, betas=(0.9, 0.98), eps=1e-9):
        self.optimizer = torch.optim.Adam(params, lr=0.0, betas=betas, eps=eps)
        self.d_model, self.warmup, self.factor, self._step = d_model, warmup, factor, 0

    def step(self):
        self._step += 1
        lr = noam_rate(self._step, self.d_model, self.warmup, self.factor)
        for g in self.optimizer.param_groups:
            g["lr"] = lr
        self.optimizer.step()
        return lr

    def zero_grad(self):
        self.optimizer.zero_grad(set_to_none=True)

    def state_dict(self):
        return {"opt": self.optimizer.state_dict(), "step": self._step}

    def load_state_dict(self, sd):
        self.optimizer.load_state_dict(sd["opt"]); self._step = sd["step"]
