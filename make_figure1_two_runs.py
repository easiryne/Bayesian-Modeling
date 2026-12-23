import os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import Level_1_project as l1p

RUNS = [("Exp. 1", "G10_level_01_experiment_results.csv"), ("Exp. 2", "G10_run2_level_01_experiment_results.csv")]
VARS, REFS, VR = [0.25, 0.5, 1, 2, 4], [-4, -2, 0, 2, 4, 0.75], 0.01
XLIM = {-4: (-37, -2), -2: (-23, 0), 0: (-10, 3), 0.75: (-5, 6.5), 2: (0, 14.5), 4: (2, 28)}
os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 10.5,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
colors = dict(zip(VARS, plt.cm.Blues(np.linspace(0.4, 1.0, len(VARS)))))

fig, axes = plt.subplots(2, 6, figsize=(7.6, 3.15), sharex="col", sharey=True, layout="constrained")
for row, (name, path) in zip(axes, RUNS):
    (var0, mu0), *_ = l1p.optimize_parameters(path)
    df = pd.read_csv(path)
    df["y"] = 1 - df["Decision (S1>S2)"]
    print(f"{name}: mu0={mu0:.3f} var0={var0:.3f} trials={len(df)}")
    for ax, xr in zip(row, REFS):
        ax.set_xlim(XLIM[xr]); ax.set_ylim(-0.05, 1.05); ax.set_yticks([0, .5, 1])
        ax.xaxis.set_major_locator(plt.MaxNLocator(3, integer=True))
        d = df[df.S1_val == xr]
        if d.empty:
            ax.axis("off")
            continue
        ax.axvline(xr, color="0.6", lw=.8, ls=":"); ax.axhline(.5, color="0.6", lw=.8, ls=":")
        xs = np.linspace(*XLIM[xr], 600)
        for vt in VARS:
            g = d[d.S2_var == vt].groupby("S2_val").y.mean()
            ax.plot(xs, l1p.psi_i(var0, mu0, xr, VR, xs, vt), color=colors[vt], lw=1.1)
            ax.plot(g.index, g, "o", ms=2.6, color=colors[vt], label=f"{vt:g}")
    row[0].set_ylabel(f"$\\bf{{{name.replace(' ', '~')}}}$\nP(test right)")
for ax, xr in zip([*axes[0, :5], axes[1, 5]], REFS):
    ax.set_title(rf"$x_\mathrm{{ref}}={xr:g}$", fontsize=10.5)
fig.supxlabel(r"test position $x_\mathrm{test}$", fontsize=10.5)
h, lab = axes[1, 0].get_legend_handles_labels()
axes[0, 5].legend(h, lab, title=r"$\sigma^2_\mathrm{test}$", loc="center", frameon=False, handletextpad=.1, markerscale=1.8, labelspacing=.25, borderpad=0)
fig.savefig("figures/fig1_two_experiments.pdf"); fig.savefig("figures/fig1_two_experiments.png", dpi=200)
