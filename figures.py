"""Rebuild the report figures from the saved runs; requires a Chinese font."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import torch

from evaluate import DATA, KSET, RESULTS, get_model, sample, test_inputs, exact_board, grid, cosine

OUT = Path("fig")
OUT.mkdir(exist_ok=True)
font = next(f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "SimHei",
                        "PingFang SC", "Source Han Sans SC")
            if f in {face.name for face in font_manager.fontManager.ttflist})
plt.rcParams.update({"font.family":font, "font.size":8.2, "axes.titlesize":9.3,
                     "pdf.fonttype":42, "axes.linewidth":.55, "axes.edgecolor":"#94A4AF",
                     "xtick.major.size":2.6, "ytick.major.size":2.6,
                     "xtick.color":"#425567", "ytick.color":"#425567",
                     "text.color":"#142E42", "axes.labelcolor":"#20384B"})
torch.set_num_threads(1)
ink, blue, red, teal, violet, gold = "#273D51", "#00669B", "#C34A14", "#007B62", "#74509D", "#965C04"
col = dict(real=ink, ddim=blue, ddim_c=blue, fm=red, fm_c=red,
           mid=teal, weighted=violet, weighted_c=violet, exact_c=teal, end=gold)
label = dict(real="目标样本", ddim="DDIM", ddim_c="DDIM + 校正", fm="FM", fm_c="FM + 校正",
             mid="FM 中点法", weighted="加权 FM", weighted_c="加权 FM + 校正",
             exact_c="解析场 + 校正", end="终点缩放")
shape = dict(ddim="o", ddim_c="s", fm="^", fm_c="D", mid="X", weighted="s",
             weighted_c="P", exact_c="X")
results = pd.read_csv(RESULTS/"quality.csv")
results["bad"] = (results.outside + results.wrong_cell)*100
results["mmd2"] *= 1000


def save(fig, name):
    fig.savefig(OUT/(name+".pdf"), dpi=500, facecolor="white")
    plt.close(fig)


def points(data, method, trace=False):
    z, target, _ = test_inputs(data, 11)
    if method == "real":
        return target
    if method == "exact_c":
        return exact_board(z.numpy(), 4, True)
    arm = "eps" if method.startswith("ddim") else "weighted" if "weighted" in method else "fm"
    return sample(get_model(data, 11, arm), z, method, 4, trace).numpy()


def backdrop(ax, d, lim):
    ax.set(xlim=(-lim,lim), ylim=(-lim,lim), xticks=[], yticks=[], aspect="equal")
    for sp in ax.spines.values():
        sp.set_color("#BECBD3")
    if d == "board":
        w = np.sqrt(.75)
        for i in range(-2,2):
            for j in range(-2,2):
                if (i+j)%2 == 0:
                    ax.add_patch(Rectangle((w*i,w*j),w,w,color="#DFE8ED",lw=0))
    else:
        a = np.linspace(0,np.pi,150)
        for s in (1,-1):
            ax.plot(s*(np.cos(a)-.5)/np.sqrt(.7536),
                    s*(np.sin(a)-.25)/np.sqrt(.5661-1/np.pi),
                    color="#CFDBE2",lw=3.2,zorder=0,solid_capstyle="round")


def scatter(d, methods, lim):
    fig, axes = plt.subplots(1,len(methods),figsize=(6.95,1.60))
    fig.subplots_adjust(left=.009,bottom=.035,right=.991,top=.835,wspace=.066)
    for ax, m in zip(axes,methods):
        backdrop(ax,d,lim)
        p = points(d,m)[:1536]
        assert np.abs(p).max() < lim
        ax.scatter(*p.T,s=.89,alpha=.67,edgecolors="none",color=col[m],rasterized=True)
        ax.set_title(label[m],color=col[m],pad=4)
    save(fig,d)


def paths():
    fig, axes = plt.subplots(2,4,figsize=(6.95,3.52))
    fig.subplots_adjust(left=.055,right=.994,top=.918,bottom=.016,wspace=.06,hspace=.075)
    for i, d in enumerate(DATA):
        for j,m in enumerate(("ddim","ddim_c","fm","fm_c")):
            ax = axes[i,j]
            if i == 0:
                ax.set_title(label[m],color=col[m],pad=5)
            if j == 0:
                ax.set_ylabel(("双月","棋盘格")[i],fontsize=9.4,labelpad=5)
            backdrop(ax,d,2.17)
            p = points(d,m,True)[:,:16]
            assert np.abs(p).max() < 2.17
            for path in p.transpose(1,0,2):
                ax.plot(*path.T,lw=.83,color=col[m],alpha=.91)
                ax.scatter(*path[1:-1].T,s=4,c=col[m],linewidth=0)
            ax.scatter(*p[0].T,s=12,edgecolor=ink,facecolor="white",linewidth=.73,zorder=4)
            ax.scatter(*p[-1].T,s=12,c=col[m],marker="s",linewidth=.35,edgecolor="white",zorder=5)
    save(fig,"paths")


def style(ax):
    ax.spines[["top","right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#D8E0E5",lw=.48)


def response():
    fig,axes = plt.subplots(1,2,figsize=(6.95,2.40))
    fig.subplots_adjust(left=.073,right=.982,top=.765,bottom=.205,wspace=.232)
    for i,(ax,d) in enumerate(zip(axes,DATA)):
        style(ax)
        df = results[results.data==d]
        ax.set_yscale("log")
        ax.set(ylim=(.82,185),xlim=(-.25,4.27))
        ax.set_yticks([1,3,10,30,100],labels=["1","3","10","30","100"])
        ax.minorticks_off()
        ax.set_xticks(range(5),labels=KSET)
        ax.set_xlabel("网络调用次数（NFE）",labelpad=2)
        if i==0:
            ax.set_ylabel(r"$10^3\,\mathrm{MMD}^2$",labelpad=2)
        ax.set_title(("（a）双月","（b）棋盘格")[i],loc="left",pad=4)
        ax.axhline(df[df.method=="real"].mmd2.mean(),lw=.86,color="#546874",ls=":")
        for j,m in enumerate(("ddim","ddim_c","fm","fm_c","mid")):
            a=df[df.method==m].groupby("nfe").mmd2
            ax.errorbar(np.arange(5)+.062*(j-2),a.mean(),yerr=a.std(),
                        label=label[m],color=col[m],marker=shape[m],lw=1.2,
                        ms=4.1,mew=.85,mfc="white" if m in ("ddim","fm") else col[m],
                        elinewidth=.63,capsize=1.45,ls="--" if m in ("ddim","fm") else "-")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=5,frameon=False,
               borderaxespad=0,columnspacing=1.8,handletextpad=.5)
    save(fig,"response")


def diagnostics():
    field = pd.read_csv(RESULTS/"field.csv")
    fig,(ax,bx)=plt.subplots(1,2,figsize=(6.95,2.28))
    fig.subplots_adjust(left=.071,right=.979,top=.849,bottom=.216,wspace=.29)
    style(ax)
    style(bx)
    ax.set_title("（a）棋盘格真实边缘上的速度误差",loc="left",pad=6)
    for arm,m in (("eps","ddim"),("fm","fm"),("weighted","weighted")):
        r=field[field.arm==arm].groupby("time").rmse
        ax.errorbar(r.mean().index,r.mean(),yerr=r.std(),label=label[m],color=col[m],
                    marker=shape[m],ms=3.8,lw=1.04,capsize=1.6,elinewidth=.6)
    ax.set(xlim=(0,1),ylim=(0,1.18),xticks=[0,.25,.5,.75,1],yticks=[0,.25,.5,.75,1])
    ax.set_xlabel(r"时间 $t$",labelpad=2)
    ax.set_ylabel("速度 RMSE",labelpad=3)
    ax.legend(frameon=False,loc="upper right",ncol=1,fontsize=7.7,borderaxespad=.25)
    bx.set_title("（b）棋盘格无效样本占比",loc="left",pad=6)
    for j,m in enumerate(("ddim_c","fm_c","weighted_c","exact_c")):
        d=results[(results.data=="board")&(results.method==m)].groupby("nfe").bad
        bx.errorbar(np.arange(5)+.05*(j-1.5),d.mean(),yerr=d.std(),label=label[m].split(" +")[0],
                    marker=shape[m],ms=3.7,color=col[m],lw=1.12,capsize=1.5,elinewidth=.62)
    bx.set(ylim=(-2,65),xlim=(-.21,4.21),yticks=[0,15,30,45,60])
    bx.set_xticks(range(5),labels=KSET)
    bx.set_ylabel("无效率（%）",labelpad=2)
    bx.set_xlabel("校正采样的调用次数",labelpad=3)
    bx.legend(ncol=2,loc="upper right",fontsize=7.25,columnspacing=.85,frameon=False,
              handlelength=1.5,borderaxespad=.12)
    save(fig,"diagnostics")


if __name__ == "__main__":
    scatter("moons", ["real","ddim","ddim_c","fm","fm_c"],2.18)
    scatter("board", ["real","ddim_c","fm_c","weighted_c","exact_c"],2.82)
    paths()
    response()
    diagnostics()
