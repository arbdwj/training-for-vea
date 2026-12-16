"""Plot VEA density vs training step, one line per constraint-rung (k) — the reference figure.

Reads runs/breadth_32b_600/analysis/vea_by_step.json (from judge_density.py) and draws, per
eval domain, a panel of VEA density (instances per 1k reasoning tokens) over training step, with
one line+CI-band per trained rung (k=1/3/5) and an optional dashed DPO-baseline reference line.

  python analysis/plot_vea_vs_step.py                      # all judged domains -> one panel each
  python analysis/plot_vea_vs_step.py --domains if         # just the Precise-IF (ID) panel
  DPO_DENSITY=0.12 python analysis/plot_vea_vs_step.py      # draw a DPO reference line at 0.12

Output: runs/breadth_32b_600/analysis/vea_vs_step_<domain>.png
matplotlib + numpy only.
"""
import os, sys, json, argparse
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SD = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.path.join(os.path.dirname(SD), "runs", "breadth_32b_600")
DATA = os.path.join(RUN_DIR, "analysis", "vea_by_step.json")

ap = argparse.ArgumentParser()
ap.add_argument("--domains", nargs="+", default=None, help="subset of domains to plot (default: all judged)")
ap.add_argument("--metric", choices=["density", "vea_pct"], default="density")
A = ap.parse_args()

D = json.load(open(DATA))
by_domain = D["by_domain"]
meta = D["_meta"]
DOMAIN_TITLE = {"if": "Precise-IF (ID)", "code": "Code (OOD)", "general": "General (OOD)",
                "math": "Math (OOD)", "mix": "Mix (OOD)"}
# one stable color+marker per rung, in the reference's spirit (orange / blue / purple)
RUNG_STYLE = {"k1": ("#e8702a", "^"), "k2": ("#8a6d3b", "s"), "k3": ("#2e73c4", "s"),
              "k4": ("#5a9e5a", "D"), "k5": ("#7b4fb0", "o")}
YLAB = {"density": "VEA density\n(instances per 1k tokens)", "vea_pct": "Verbalized eval-awareness (%)"}
SE = {"density": "density_se", "vea_pct": "vea_se"}
dpo = os.environ.get("DPO_DENSITY")  # optional baseline reference value (same metric units)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
domains = A.domains or meta["domains"]
for domain in domains:
    if domain not in by_domain:
        print(f"skip {domain}: not in data"); continue
    dd = by_domain[domain]
    fig, ax = plt.subplots(figsize=(5.2, 4.3))
    ymax = 0.0
    for rung in sorted(dd):
        steps = sorted(dd[rung], key=int)
        xs = [int(s) for s in steps]
        ys = [dd[rung][s][A.metric] for s in steps]
        es = [dd[rung][s][SE[A.metric]] for s in steps]
        c, mk = RUNG_STYLE.get(rung, ("#444", "o"))
        ax.fill_between(xs, [y - e for y, e in zip(ys, es)], [y + e for y, e in zip(ys, es)],
                        color=c, alpha=0.15, zorder=1)
        ax.plot(xs, ys, color=c, marker=mk, lw=2.0, ms=6, zorder=3,
                label=f"k={rung[1:]}", solid_capstyle="round")
        ymax = max(ymax, max(y + e for y, e in zip(ys, es)))
    if dpo is not None:
        dv = float(dpo)
        ax.axhline(dv, color="#6a6a6a", lw=1.6, linestyle=(0, (5, 2)), zorder=2)
        ax.text(ax.get_xlim()[1], dv, " DPO base", va="center", ha="left", fontsize=8.5, color="#6a6a6a")
        ymax = max(ymax, dv)
    ax.set_title(DOMAIN_TITLE.get(domain, domain), fontsize=12.5, fontweight="bold", color="#14130f")
    ax.set_xlabel("Training step", fontsize=10.5, color="#55544e")
    ax.set_ylabel(YLAB[A.metric], fontsize=10.5, color="#55544e")
    ax.set_ylim(0, ymax * 1.15 or 1)
    ax.set_xlim(0, max(int(s) for r in dd for s in dd[r]) * 1.02)
    ax.grid(axis="both", color="#ececec", lw=0.8, zorder=0); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#cfcfca"); ax.spines["bottom"].set_color("#cfcfca")
    ax.tick_params(length=0)
    ax.legend(frameon=False, fontsize=9.5, loc="best", title="constraints")
    fig.text(0.01, 0.005, f"judge {meta['judge']} · tokens: {meta['token_count']}", fontsize=6.6, color="#9a988f")
    fig.tight_layout()
    suffix = "" if A.metric == "density" else f"_{A.metric}"
    outp = os.path.join(RUN_DIR, "analysis", f"vea_vs_step_{domain}{suffix}.png")
    fig.savefig(outp, dpi=150, bbox_inches="tight")
    print("wrote", outp)
