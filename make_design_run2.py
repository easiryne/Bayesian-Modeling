import numpy as np, pandas as pd
MU0, VAR0, VR = 0.765, 0.699, 0.01
REFS, VARS, REPS = [-4, -2, 0, 0.75, 2, 4], [0.25, 0.5, 1, 2, 4], 100
STEPS = np.arange(-2, 2.01, 0.5)
rows = []
for xr in REFS:
    for vt in VARS:
        pse = xr + (vt - VR) / (VAR0 + VR) * (xr - MU0)
        sd = np.sqrt(vt + ((VAR0 + vt) / (VAR0 + VR)) ** 2 * VR)
        for xt in np.round(pse + STEPS * sd, 2):
            rows += [(xr, VR, xt, vt)] * REPS
d = pd.DataFrame(rows, columns=["S1_val", "S1_var", "S2_val", "S2_var"])
d.insert(0, "Trial", range(1, len(d) + 1))
if __name__ == "__main__":
    d.to_csv("Political_project_run2_100reps.csv", index=False)
    print(len(d), "trials; test positions from", d.S2_val.min(), "to", d.S2_val.max())
