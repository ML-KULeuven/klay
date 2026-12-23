import math

from jax import numpy as jnp
from jax.lax import stop_gradient
from jax.ops import segment_sum, segment_max


CUTOFF = -math.log(2)


def log1mexp(x, eps=0):
    """
    Numerically accurate evaluation of log(1 - exp(x)) for x <= 0.
    See [Maechler2012accurate]_ for details.
    https://github.com/pytorch/pytorch/issues/39242

    At x = 0 the derivative is unbounded. With eps > 0 it is -1 / eps there,
    with eps = 0 the result is -inf and the gradient is defined as zero.
    """
    mask = CUTOFF < x
    singular = (x == 0) & (eps == 0)
    x_near = jnp.where(mask & ~singular, x, CUTOFF)
    x_far = jnp.where(mask, CUTOFF, x)
    result = jnp.where(
        mask,
        jnp.log(-jnp.expm1(x_near) + eps),
        jnp.log1p(-jnp.exp(x_far) + eps),
    )
    return jnp.where(singular, float('-inf'), result)


def make_encode_input_log(eps: float):
    def encode_input_log(pos, neg):
        if neg is None:
            neg = log1mexp(pos, eps)

        result = jnp.stack([pos, neg], axis=1).flatten()
        constants = jnp.array([float('-inf'), 0], dtype=pos.dtype)
        return jnp.concat([constants, result])
    return encode_input_log


def make_log_sum_layer(eps: float):
    def log_sum_layer(num_segments, ix_in, ix_out, x):
        x = x[ix_in]
        x_max = segment_max(stop_gradient(x), ix_out, indices_are_sorted=True, num_segments=num_segments)
        x = x - x_max[ix_out]
        x = jnp.nan_to_num(x, copy=False, nan=0.0, posinf=float('inf'), neginf=float('-inf'))
        x = jnp.exp(x)
        x = segment_sum(x, ix_out, indices_are_sorted=True, num_segments=num_segments)
        x = jnp.log(x + eps) + x_max
        return x
    return log_sum_layer
