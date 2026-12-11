"""Make the paper's figures from results/*.json (PDF, print-safe)."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "paper", "figures")
os.makedirs(OUT, exist_ok=True)

# Reference categorical palette, fixed order; hatches make series readable in grayscale.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
H = ["", "//", "\\\\", "..", "xx", "--", "oo"]
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.5,
                     "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42})

WL = ["payroll", "incident", "research"]
TOK = "o200k_base"
summ = json.load(open(os.path.join(RES, "summary.json")))
NAMES = {"json_pretty": "JSON (pretty)", "json_compact": "JSON (compact)",
         "natural_language": "NL template", "aacp_style": "AACP-style",
         "accp_style": "ACCP-style", "scap": "SCAP", "scap_alias": "SCAP+alias"}


def bars(ax, groups, series, getter, labels, cidx=None):
    cidx = cidx or list(range(len(series)))
    n = len(series)
    w = 0.8 / n
    for j, s in enumerate(series):
        xs, ys, lo, hi = [], [], [], []
        for i, g in enumerate(groups):
            d = getter(g, s)
            xs.append(i - 0.4 + w * (j + 0.5))
            ys.append(d["mean"])
            lo.append(d["mean"] - d["lo"])
            hi.append(d["hi"] - d["mean"])
        ax.bar(xs, ys, w * 0.92, color=C[cidx[j]], hatch=H[cidx[j]],
               edgecolor="white", linewidth=0.4, label=labels[j])
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)


# Fig. 1: token change relative to compact JSON (paired per seed)
fmts = list(NAMES)
rel = [f for f in fmts if f != "json_compact"]
fig, ax = plt.subplots(figsize=(3.45, 2.2))
bars(ax, WL, rel, lambda g, s: summ["tokens"][f"{g}/{s}"][TOK + "_vs_json_compact_pct"],
     [NAMES[f] for f in rel], [fmts.index(f) for f in rel])
ax.axhline(0, color=INK, lw=0.6)
ax.set_ylabel(f"Token reduction vs. compact JSON (%)\n({TOK}, spec excluded)")
ax.legend(ncol=3, fontsize=5.5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout()
fig.savefig(os.path.join(OUT, "tokens_by_format.pdf"))

# Fig. 2: ablation
abl = ["schema_only", "+delta", "+aliases", "+auth"]
fig, ax = plt.subplots(figsize=(3.45, 1.9))
bars(ax, WL, abl, lambda g, s: summ["ablation"][f"{g}/{s}"][TOK],
     ["schema cache only", "+ delta", "+ aliases", "+ auth tag"])
ax.set_ylabel(f"Tokens per workflow ({TOK})")
ax.legend(ncol=4, fontsize=5.5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout()
fig.savefig(os.path.join(OUT, "ablation.pdf"))

# Fig. 3: cumulative cost (spec included), seed 0, first 60 records
curves = json.load(open(os.path.join(RES, "curves.json")))
show = ["json_pretty", "json_compact", "scap"]
fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.9), sharey=False)
for ax, wl in zip(axes, WL):
    c = curves[wl]
    N = min(60, len(c["scap"]))
    for j, f in enumerate(show):
        ys = c[f][:N]
        ax.plot(range(1, N + 1), ys, color=C[fmts.index(f)], lw=1.4,
                ls=["-", "--", "-"][j])
        ax.annotate(NAMES[f], (N, ys[-1]), xytext=(2, 0), textcoords="offset points",
                    fontsize=5.5, color=INK, va="center")
    # break-even vs compact JSON
    be = None
    for i in range(N - 1, -1, -1):
        if c["scap"][i] <= c["json_compact"][i]:
            be = i + 1
        else:
            break
    if be:
        ax.axvline(be, color=INK2, lw=0.6, ls="-.")
        ax.annotate(f"break-even n={be}", (be, ax.get_ylim()[1] * 0.92), xytext=(3, 0),
                    textcoords="offset points", fontsize=5.5, color=INK2)
    ax.set_title(wl, fontsize=7, color=INK)
    ax.set_xlabel("Records sent")
    ax.set_xlim(0, N * 1.35)
axes[0].set_ylabel("Cumulative tokens incl. spec")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "cumulative.pdf"))
print("figures in", OUT)
