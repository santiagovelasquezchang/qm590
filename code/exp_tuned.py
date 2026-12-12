"""Warm-up tuning for both policies (Section 4.7, Table 8).

Part 1: sweep the ETC warm-up constant tau at T=5000, so the baseline is tuned too.
Part 2: tuned-vs-tuned comparison across horizons (ETC tau=0.25 vs adaptive n0=10).

Writes res3_etc_tau.json and res3_tuned.json.
"""
import numpy as np, json
from multiprocessing import Pool
from sim3 import Env, run3

ENV_A = dict(d=3, alpha=(-1.2, -0.8), q=0.5, sigma=0.5, B=10.0)
SEEDS_TAU, SEEDS_H = 40, 30


def _etc_tau(a):
    tau, s = a
    return run3(Env(**ENV_A), 5000, 0.5, "etc", s, tau=tau)["regret"].sum()


def _tuned(a):
    T, kind, s = a
    env = Env(**ENV_A)
    if kind == "etc":
        return run3(env, T, 0.5, "etc", s, tau=0.25)["regret"].sum()
    return run3(env, T, 0.5, "adaptive", s, n_init=10, c_explore=0.0)["regret"].sum()


def summarize(x):
    x = np.asarray(x)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


if __name__ == "__main__":
    with Pool(2) as P:
        out = {}
        for tau in [0.1, 0.25, 0.5, 1.0]:
            out[str(tau)] = summarize(P.map(_etc_tau, [(tau, s) for s in range(SEEDS_TAU)]))
            print(f"ETC tau={tau:<5} warm-up={int(np.ceil(tau * 5000 ** .5)):>3} rounds  "
                  f"regret={out[str(tau)][0]:8.1f} +- {out[str(tau)][1]:.1f}")
        json.dump(out, open("res3_etc_tau.json", "w"), indent=1)

        tuned = {}
        for T in [1000, 2500, 5000, 20000, 50000]:
            for kind in ["etc", "ad"]:
                tuned[f"{T}|{kind}"] = summarize(P.map(_tuned, [(T, kind, s) for s in range(SEEDS_H)]))
            print(f"T={T:<6} ETC tau=0.25 {tuned[f'{T}|etc'][0]:8.1f}   "
                  f"adaptive n0=10 {tuned[f'{T}|ad'][0]:8.1f}")
        json.dump(tuned, open("res3_tuned.json", "w"), indent=1)
