"""Aggregate results and reproduce paired comparisons without rerunning a model."""
from pathlib import Path
import pandas as pd

d = Path("results")
q = pd.read_csv(d / "quality.csv")
q["mmd2"] *= 1000
q["invalid_pct"] = 100*(q.outside + q.wrong_cell)
assert not q.duplicated(["data", "seed", "method", "nfe"]).any()
for name, group in q.groupby("data"):
    print(name, "M = 1000 x MMD^2")
    m = group.groupby(["method", "nfe"])
    assert (m.size() == 5).all()
    print(m.mmd2.mean().unstack().round(4).to_string())
    print("NFE = 4")
    cols = ["mmd2", "sw1", "variance", "invalid_pct"]
    print(group[group.nfe == 4].groupby("method")[cols].mean().round(6).to_string())
    for metric in ["mmd2", "sw1"]:
        a = group[group.nfe > 0].pivot(index=["nfe", "seed"], columns="method", values=metric)
        for arm in ("ddim", "fm"):
            before, after = a.loc[4, arm], a.loc[4, arm+"_c"]
            print(metric, arm, "pairs improved:", (before > after).sum(),
                  "relative reduction: %.2f%%" % (100*(1-after.mean()/before.mean())))
        print(metric, "stepwise better than endpoint:", (a.fm_c < a.end).sum(), "/", len(a))
t = pd.read_csv(d / "timing.csv")
print("Median ms/1024")
print(t.groupby(["method", "nfe"]).ms_per_1024.median().unstack().round(5))
f = pd.read_csv(d / "field.csv")
print("Field RMSE")
print(f.groupby(["time", "arm"]).rmse.mean().unstack().round(5))
