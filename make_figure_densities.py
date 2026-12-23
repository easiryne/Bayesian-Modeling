import os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
MU0, VAR0, M = 0.74, 0.68, 2
os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3), sharey=True, layout="constrained")
x = np.linspace(-4, 7, 800)
for ax, v, name in [(axes[0], 0.25, "Precise statement"), (axes[1], 4, "Noisy statement")]:
    w = VAR0 / (VAR0 + v)
    mean, var = w * M + (1 - w) * MU0, w * v
    for mu, s2, c, lab in [(MU0, VAR0, "0.5", "prior"), (M, v, "#2a78d6", "likelihood"), (mean, var, "#b3261e", "posterior")]:
        y = norm.pdf(x, mu, s2 ** .5)
        ax.plot(x, y, color=c, lw=2, label=lab)
        if lab == "posterior": ax.fill_between(x, y, color=c, alpha=.15)
    ax.plot([M, M], [0, 1.0], ":", color="#2a78d6", lw=1.2)
    ax.plot([mean, mean], [0, 1.0], ":", color="#b3261e", lw=1.2)
    ax.annotate("", (mean, 1.0), (M, 1.0), arrowprops=dict(arrowstyle="->", color="#b3261e", lw=2, shrinkA=0, shrinkB=0))
    ax.text(M + .2, 1.0, rf"estimate: {M} $\to$ {mean:.1f}", color="#b3261e", va="center")
    ax.set_title(rf"{name} ($\sigma^2={v:g}$)", loc="left", fontsize=12)
    ax.set_yticks([]); ax.set_ylim(0, 1.12); ax.set_xlim(-4, 7); ax.set_xlabel("political position (left – right)")
    print(v, round(w, 3), round(mean, 3), round(var, 3))
axes[0].legend(frameon=False, loc="upper left")
fig.savefig("figures/fig_densities.pdf"); fig.savefig("figures/fig_densities.png", dpi=170)
