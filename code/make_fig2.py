import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ET = json.load(open("res_ET.json")); E4 = json.load(open("res_E4.json"))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
Ts = [1000, 2500, 5000, 10000, 20000]
for name, lab in [("ETC tau=1", "ETC ($\\tau$=1)"), ("Adaptive c=0", "Adaptive ($c$=0)"), ("Adaptive c=1", "Adaptive ($c$=1)")]:
    m = np.array([ET[f"{name}|{T}"]["mean"] for T in Ts]); se = np.array([ET[f"{name}|{T}"]["se"] for T in Ts])
    ax[0].errorbar(Ts, m, yerr=2 * se, marker="o", ms=3, capsize=2, label=lab)
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("horizon $T$"); ax[0].set_ylabel("final cumulative regret")
ax[0].legend(fontsize=6.5, frameon=False); ax[0].set_title("Regret vs. horizon (setting A, $\\delta$=0.5)", fontsize=8)
ds = [0.4, 0.6, 0.799, 1.0, 1.5]
for name, lab in [("ETC tau=10", "ETC ($\\tau$=10)"), ("Adaptive c=0", "Adaptive ($c$=0)"), ("Adaptive c=1", "Adaptive ($c$=1)")]:
    m = np.array([E4[f"{name}|{d}"]["mean"] for d in ds]); se = np.array([E4[f"{name}|{d}"]["se"] for d in ds])
    ax[1].errorbar(ds, m, yerr=2 * se, marker="o", ms=3, capsize=2, label=lab)
ax[1].axvline(0.8, color="gray", ls="--", lw=0.8); ax[1].text(0.82, 700, "$C_0$=0.8", fontsize=7, color="gray")
ax[1].set_yscale("log"); ax[1].set_xlabel("fairness tolerance $\\delta$"); ax[1].set_ylabel("cumulative regret, $T$=5000")
ax[1].legend(fontsize=6.5, frameon=False); ax[1].set_title("Strategic buyers (setting B)", fontsize=8)
plt.tight_layout(); plt.savefig("../figs/results2.pdf"); plt.savefig("../figs/results2.png", dpi=150)
# slopes between T=5000 and 20000
for name in ["ETC tau=1", "Adaptive c=0", "Adaptive c=1"]:
    a, b = ET[f"{name}|5000"]["mean"], ET[f"{name}|20000"]["mean"]; print(name, "slope 5000->20000:", round(np.log(b / a) / np.log(4), 2))
