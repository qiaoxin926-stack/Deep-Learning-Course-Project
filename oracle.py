"""Conditional mean velocity for the eight equally likely squares in train.draw."""
import numpy as np
from scipy.special import log_ndtr, softmax


def velocity(y, t):
    """Return E[X-Z | tX+(1-t)Z=y] at an interior time, y of shape (n, 2)."""
    y = np.asarray(y, dtype=np.float64)
    if t == 0:
        return -y
    edges = np.arange(-2, 3) * np.sqrt(.75)
    z = (t * edges - y[..., None]) / (1-t)
    a, b = z[..., :-1], z[..., 1:]
    # Reflect right-tail intervals to avoid subtracting two CDFs near 1.
    lo, hi = log_ndtr(np.minimum(a, -b)), log_ndtr(np.minimum(b, -a))
    log_mass = hi + np.log(-np.expm1(lo-hi))
    # Truncated mean of (tX-y)/(1-t) = -Z in each 1-D interval.
    c = log_mass + .5*np.log(2*np.pi)
    m = np.exp(-.5*a*a-c) - np.exp(-.5*b*b-c)
    i, j = np.where(np.add.outer(np.arange(4), np.arange(4)) % 2 == 0)
    w = softmax(log_mass[:, 0, i] + log_mass[:, 1, j], axis=1)
    neg_z = np.stack(((w*m[:, 0, i]).sum(1), (w*m[:, 1, j]).sum(1)), axis=1)
    return (y + neg_z) / t


if __name__ == "__main__":
    # Independent 160-point Gauss-Legendre integration per axis and interval.
    np.testing.assert_allclose(velocity([[.35, -.7]], .6),
                               [[.34545138242281, -.60239409623843]], atol=1e-12, rtol=0)
