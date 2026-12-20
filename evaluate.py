"""Run after train.py. NFE counts every call, including both midpoint stages."""
import csv
from itertools import product
import math
import random
from time import perf_counter_ns

import numpy as np
from scipy.spatial.distance import cdist, pdist
import torch

from train import DATA, SEEDS, ARMS, RESULTS, WEIGHTS, network, draw

KSET = (2, 4, 8, 16, 32)
N, M, START = 4096, 1536, 1/32
METHODS = {"eps": ("ddim", "ddim_c", "ddim_late"),
           "fm": ("fm", "fm_c", "fm_zero", "mid", "end"),
           "weighted": ("weighted", "weighted_c")}
TIMED = ("ddim", "fm", "ddim_c", "fm_c", "mid")


def q(t):
    return math.hypot(t, 1-t)


def cosine(t, s):
    return (t*s + (1-t)*(1-s)) / (q(t)*q(s))


def grid(k, start=START):
    return [start + i*(1-start)/k for i in range(k+1)]


def get_model(data, seed, arm):
    net = network()
    net.load_state_dict(torch.load(WEIGHTS / f"{data}_{seed}_{arm}.pt",
                                   map_location="cpu", weights_only=True))
    return net.eval()


def test_inputs(name, seed):
    torch.manual_seed(10000 + seed)
    z = torch.randn(N, 2)
    return z, draw(name, N).numpy().astype(float), draw(name, N).numpy().astype(float)


@torch.inference_mode()
def sample(net, z, method, k, trace=False):
    start = {"fm_zero": 0., "ddim_late": 1/8}.get(method, START)
    steps = grid(k//2 if method == "mid" else k, start)
    y = z * q(start)
    path = [y] if trace else None
    col = torch.empty_like(y[:, :1])
    for t, s in zip(steps, steps[1:]):
        h = s - t
        if method.startswith("ddim"):
            noise = net(torch.cat((y / q(t), col.fill_(t)), 1))
            v = (y - noise) / t
        else:
            v = net(torch.cat((y, col.fill_(t)), 1))
        if method == "mid":
            v = net(torch.cat((y + .5*h*v, col.fill_(t + h*.5)), 1))
        y = y + h*v
        if method.endswith("_c"):
            y = y / cosine(t, s)
        if trace:
            path.append(y)
    if method == "end":
        y = y / math.prod(cosine(t, s) for t, s in zip(steps, steps[1:]))
        if trace:
            path[-1] = y
    return torch.stack(path) if trace else y


def kernel_mean(x, y=None):
    # V-statistic: diagonal contributes M ones in each within-sample sum.
    d = pdist(x, "sqeuclidean") if y is None else cdist(x, y, "sqeuclidean")
    val = sum(np.exp(-d/(2*b*b)).sum() for b in (.2, .5, 1.)) / 3
    return ((2*val + len(x)) if y is None else val) / len(x)**2


def metrics_fn(name, target):
    xx = kernel_mean(target[:M])
    phi = np.arange(64)*np.pi/64
    vec = np.array([np.cos(phi), np.sin(phi)])
    ref = np.sort(target @ vec, axis=0)

    def metrics(y):
        assert y.shape == (N, 2) and np.isfinite(y).all()
        mmd2 = xx + kernel_mean(y[:M]) - 2*kernel_mean(y[:M], target[:M])
        sw = np.abs(ref - np.sort(y @ vec, axis=0)).mean()
        ratio = y.var(axis=0, ddof=1).sum()/2
        outside = wrong = ""
        if name == "board":
            cell = np.floor(y/math.sqrt(.75) + 2)
            inside = ((cell >= 0) & (cell < 4)).all(axis=1)
            outside = (~inside).mean()
            wrong = (inside & (cell.sum(axis=1) % 2 == 1)).mean()
        return [mmd2, sw, ratio, outside, wrong]
    return metrics


def exact_board(z, k, calibrated):
    from oracle import velocity
    y = z.astype(float)*q(START)
    nodes = grid(k)
    for t, s in zip(nodes, nodes[1:]):
        y = y + (s-t)*velocity(y, t)
        if calibrated:
            y /= cosine(t, s)
    return y


def quality():
    with (RESULTS / "quality.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["data", "seed", "method", "nfe", "mmd2", "sw1", "variance",
                      "outside", "wrong_cell"])
        for name, seed in product(DATA, SEEDS):
            z, target, other = test_inputs(name, seed)
            measure = metrics_fn(name, target)
            out.writerow([name, seed, "real", 0, *measure(other)])
            for arm in ARMS:
                model = get_model(name, seed, arm)
                for method, k in product(METHODS[arm], KSET):
                    y = sample(model, z, method, k).numpy().astype(float)
                    out.writerow([name, seed, method, k, *measure(y)])
            if name == "board":
                for cal, k in product((False, True), KSET):
                    y = exact_board(z.numpy(), k, cal)
                    out.writerow([name, seed, "exact_c" if cal else "exact", k, *measure(y)])
            f.flush()
            print("quality", name, seed, flush=True)


def field_errors():
    """Compare velocities at true board marginals, independent of sampled paths."""
    from oracle import velocity
    with (RESULTS / "field.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["seed", "time", "arm", "rmse"])
        for seed in SEEDS:
            nets = {a: get_model("board", seed, a) for a in ARMS}
            torch.manual_seed(20000 + seed)
            x, z = draw("board", 16384), torch.randn(16384, 2)
            for t in (START, .125, .25, .5, .75, .875, .9375, .96875):
                y = t*x + (1-t)*z
                ref = velocity(y.numpy(), t)
                for a, model in nets.items():
                    inp = y/q(t) if a == "eps" else y
                    with torch.inference_mode():
                        pred = model(torch.cat((inp, torch.full_like(y[:, :1], t)), 1))
                        v = (y-pred)/t if a == "eps" else pred
                    out.writerow([seed, t, a, np.sqrt(np.square(v.numpy()-ref).mean())])


def latency():
    with (RESULTS / "timing.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["data", "method", "nfe", "repeat", "ms_per_1024"])
        for name in DATA:
            models = {a: get_model(name, SEEDS[0], a) for a in ("eps", "fm")}
            z = test_inputs(name, SEEDS[0])[0][:1024].contiguous()
            order = list(product(TIMED, KSET))
            rng = random.Random(2026)
            for rep in range(-3, 15):
                rng.shuffle(order)
                for method, k in order:
                    net = models["eps" if method.startswith("ddim") else "fm"]
                    start = perf_counter_ns()
                    sample(net, z, method, k)
                    elapsed = (perf_counter_ns()-start) / 1e6
                    if rep >= 0:
                        out.writerow([name, method, k, rep, elapsed])
            print("latency", name, flush=True)


def checks():
    # Same arbitrary noise prediction in the DDIM formula and in y coordinates.
    torch.manual_seed(123)
    y, noise = torch.randn(2, 50, 2, dtype=torch.float64)
    for t, s in zip(grid(4), grid(4)[1:]):
        x0 = (y/q(t) - (1-t)/q(t)*noise) / (t/q(t))
        direct = s/q(s)*x0 + (1-s)/q(s)*noise
        torch.testing.assert_close(q(s)*direct, y + (s-t)*(y-noise)/t)
        u = (2*t-1)*y/q(t)**2
        torch.testing.assert_close((y+(s-t)*u)/cosine(t,s), q(s)/q(t)*y)
    net = network()
    calls = []
    hook = net.register_forward_hook(lambda *args: calls.append(1))
    for variants in METHODS.values():
        for method in variants:
            calls.clear()
            sample(net, y.float(), method, 8)
            assert len(calls) == 8
    hook.remove()


if __name__ == "__main__":
    torch.set_num_threads(1)
    checks()
    quality()
    field_errors()
    latency()
