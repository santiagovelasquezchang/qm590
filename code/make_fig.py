import sim, numpy as np, json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
T, delta, S = 5000, 0.5, 40
cfg = {"ETC ($\\tau$=2)": ("etc", dict(tau=2.0)), "ETC ($\\tau$=1)": ("etc", dict(tau=1.0)),
       "Adaptive ($c$=1)": ("adaptive", dict(c_explore=1.0)), "Adaptive ($c$=0, greedy)": ("adaptive", dict(c_explore=0.0))}
res = {}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
for name, (pol, kw) in cfg.items():
    R = np.array([np.cumsum(sim.run(T, delta, pol, s, **kw)[0]) for s in range(S)])
    m, se = R.mean(0), R.std(0, ddof=1) / np.sqrt(S)
    ax[0].plot(m, label=name); ax[0].fill_between(range(T), m - 2 * se, m + 2 * se, alpha=.2)
    res[name] = dict(final=float(m[-1]), se=float(se[-1]), at1000=float(m[999]), at2500=float(m[2499]))
ax[0].set_xlabel("round $t$"); ax[0].set_ylabel("cumulative regret"); ax[0].legend(fontsize=6.5, frameon=False)
ax[0].set_title("Regret vs. fair benchmark ($\\delta$=0.5)", fontsize=8)
# price of fairness: revenue of fair benchmark / unfair oracle vs delta
ds = [0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5]
pof = []
for d in ds:
    fr = np.mean([sim.run(2000, d, "oracle_unfair", s)[3] for s in range(1)])  # placeholder to get bench quickly
    vals = []
    for s in range(10):
        r, g, rv, b = sim.run(2000, d, "oracle_unfair", s)
        # bench revenue per round = unfair revenue + regret (regret = bench - unfair rev)
        vals.append((rv.sum() + r.sum(), rv.sum()))
    v = np.mean(vals, 0); pof.append(100 * (1 - v[0] / v[1]))
ax[1].plot(ds, pof, "o-", ms=3); ax[1].set_xlabel("fairness tolerance $\\delta$"); ax[1].set_ylabel("revenue loss vs. unfair (%)")
ax[1].set_title("Price of fairness (clairvoyant)", fontsize=8)
plt.tight_layout(); plt.savefig("../figs/results.pdf"); plt.savefig("../figs/results.png", dpi=150)
res["pof"] = dict(zip(map(str, ds), pof)); json.dump(res, open("results2.json", "w"), indent=1); print(json.dumps(res, indent=1))
