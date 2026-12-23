import math

import torch

CUTOFF = -math.log(2)


def log1mexp(x, eps=1e-12):
    """
    Numerically accurate evaluation of log(1 - exp(x)) for x <= 0.
    See [Maechler2012accurate]_ for details.
    https://github.com/pytorch/pytorch/issues/39242

    At x = 0 the derivative is unbounded. With eps > 0 it is -1 / eps there,
    with eps = 0 the result is -inf and the gradient is defined as zero.
    """
    mask = CUTOFF < x
    singular = (x == 0) & (eps == 0)
    x_near = torch.where(mask & ~singular, x, CUTOFF)
    x_far = torch.where(mask, CUTOFF, x)
    result = torch.where(
        mask,
        (-x_near.expm1() + eps).log(),
        (-x_far.exp() + eps).log1p()
    )
    return torch.where(singular, float('-inf'), result)


def negate_real(x, eps):
    return 1 - x


def unroll_ixs(ixs):
    deltas = torch.diff(ixs)
    ixs = torch.arange(len(deltas), dtype=torch.long, device=ixs.device)
    return ixs.repeat_interleave(repeats=deltas)
