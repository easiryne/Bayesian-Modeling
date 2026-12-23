import os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import norm
import Level_1_project as l1p
CSV, VR = "G10_run2_level_01_experiment_results.csv", 0.01
os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
(var0, mu0), *_ = l1p.optimize_parameters(CSV)
df = pd.read_csv(CSV); df["y"] = 1 - df["Decision (S1>S2)"]
shift = lambda xr, vt: (vt - VR) / (var0 + VR) * (xr - mu0)
colors = {-4: "#1c5cab", -2: "#5598e7", 0: "#555555", 0.75: "#111111", 2: "#e66767", 4: "#b3261e"}
label_dy = {0: -1.6, 0.75: 1.6}
fig, ax = plt.subplots(figsize=(4.3, 2.75), layout="constrained")
v = np.linspace(VR, 4.15, 50)
for xr, c in colors.items():
    ax.plot(v, shift(xr, v), color=c, lw=1.4)
    for vt, s in df[df.S1_val == xr].groupby("S2_var"):
        x, sign = s.S2_val.values, np.where(s.y == 1, 1, -1)
        nll = lambda p: -np.sum(norm.logcdf(sign * (x - p[0]) / np.exp(p[1])))
        pse = minimize(nll, [xr + shift(xr, vt), np.log(vt) / 2], method="Nelder-Mead").x[0]
        ax.plot(vt, pse - xr, "o", ms=4.5, color=c, mec="white", mew=.5)
    ax.text(4.25, shift(xr, 4.15) + label_dy.get(xr, 0), rf"$x_\mathrm{{ref}}={xr:g}$", color=c, va="center", fontsize=10.5)
ax.set(xlim=(0, 4.2), xticks=range(5), xlabel=r"test variance $\sigma^2_\mathrm{test}$", ylabel=r"PSE shift (PSE $-\ x_\mathrm{ref}$)")
fig.savefig("figures/fig2_pse_shift_exp2.pdf"); fig.savefig("figures/fig2_pse_shift_exp2.png", dpi=170)
