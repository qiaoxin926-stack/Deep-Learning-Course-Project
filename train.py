"""Paired, online 2-D regression experiments. Run from the project directory."""
import csv
import math
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import torch
from torch import nn

DATA = ("moons", "board")
SEEDS = (11, 22, 33, 44, 55)
ARMS = ("eps", "fm", "weighted")
STEPS, BATCH = 8000, 256
WEIGHTS = Path("weights")
RESULTS = Path("results")


def draw(name, n):
    """Each coordinate has population mean 0 and variance 1."""
    if name == "moons":
        a = torch.rand(n) * math.pi
        sign = torch.randint(2, (n, 1)) * 2 - 1
        x = sign * torch.stack((a.cos() - .5, a.sin() - .25), 1)
        x = x + .06 * torch.randn_like(x)
        return x / torch.tensor([math.sqrt(.75 + .06**2),
                                 math.sqrt(.5625 - 1/math.pi + .06**2)])
    if name == "board":
        i = torch.randint(4, (n,))
        j = 2 * torch.randint(2, (n,)) + i % 2
        return (torch.stack((i, j), 1) + torch.rand(n, 2) - 2) * math.sqrt(.75)
    raise ValueError(name)


def network():
    return nn.Sequential(nn.Linear(3, 128), nn.SiLU(),
                         nn.Linear(128, 128), nn.SiLU(),
                         nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2))


def train(job):
    name, seed, arm = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = network()
    opt = torch.optim.Adam(net.parameters(), lr=.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.0001)
    start = time.perf_counter()
    history = []
    for k in range(STEPS):
        x, z, t = draw(name, BATCH), torch.randn(BATCH, 2), torch.rand(BATCH, 1)
        y = t*x + (1-t)*z
        if arm == "eps":
            y = y / (t.square() + (1-t).square()).sqrt()
        pred = net(torch.cat((y, t), 1))
        err = (pred - (z if arm == "eps" else x-z)).square()
        loss = (3*t.square()*err).mean() if arm == "weighted" else err.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        history.append(loss.item())
    elapsed = time.perf_counter() - start
    assert all(map(math.isfinite, history))
    torch.save(net.state_dict(), WEIGHTS / f"{name}_{seed}_{arm}.pt")
    print(name, seed, arm, round(elapsed, 2), flush=True)
    return [name, seed, arm, elapsed, *[sum(history[j:j+1000])/1000
                                      for j in range(0, STEPS, 1000)]]


if __name__ == "__main__":
    WEIGHTS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    print(sum(p.numel() for p in network().parameters()), "parameters", flush=True)
    jobs = [(d, s, a) for s, d, a in product(SEEDS, DATA, ARMS)]
    with ProcessPoolExecutor(3) as pool, (RESULTS / "training.csv").open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["data", "seed", "arm", "seconds"] +
                     [f"loss_{i}k" for i in range(1, 9)])
        for row in pool.map(train, jobs):
            log.writerow(row)
            f.flush()
