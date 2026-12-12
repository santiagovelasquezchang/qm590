"""Extra experiments that address the limitations: horizons to 50000, tuned warm-up, random configurations,
misspecified demand, and strategic buyers that learn the gap. Results -> res3_*.json"""
import numpy as np, json, sys
from multiprocessing import Pool
from sim3 import Env, run3

POL = {"ETC tau=1": dict(policy="etc", tau=1.0), "ETC tau=2": dict(policy="etc", tau=2.0),
       "Adaptive c=0": dict(policy="adaptive", c_explore=0.0), "Adaptive c=1": dict(policy="adaptive", c_explore=1.0)}
def job(a):
    kind, cfg, pol, seed = a
    env = Env(**cfg["env"]); kw = dict(cfg.get("run", {})); kw.update(pol if isinstance(pol, dict) else POL.get(pol, {}))
    r = run3(env, cfg["T"], cfg["delta"], seed=seed, **kw)
    return dict(kind=kind, key=cfg["key"], pol=pol if isinstance(pol, str) else cfg.get("name", str(pol)), seed=seed,
                regret=float(r["regret"].sum()), rev=float(r["rev"].sum()), mis=float(r["mis"].mean()), maxgap=float(r["gap"].max()))
def agg(rows, keys):
    out = {}
    for r in rows:
        out.setdefault((r["key"], r["pol"]), []).append(r)
    res = {}
    for (k, p), v in out.items():
        x = np.array([i["regret"] for i in v]); res.setdefault(str(k), {})[p] = dict(
            mean=float(x.mean()), se=float(x.std(ddof=1) / np.sqrt(len(x))), n=len(x),
            mis=float(np.mean([i["mis"] for i in v])), rev=float(np.mean([i["rev"] for i in v])), maxgap=float(max(i["maxgap"] for i in v)))
    return res
if __name__ == "__main__":
    which = sys.argv[1]; jobs = []
    envA = dict(d=3, alpha=(-1.2, -0.8), q=0.5, sigma=0.5, B=10.0)
    if which == "horizon":
        for T in [1000, 2500, 5000, 10000, 20000, 50000]:
            for pol in POL:
                for s in range(30): jobs.append(("h", dict(key=T, env=envA, T=T, delta=0.5), pol, s))
    if which == "n0":
        for n0 in [10, 20, 40, 60, 100, 200]:
            for c in [0.0, 1.0]:
                pol = dict(policy="adaptive", c_explore=c, n_init=n0)
                for s in range(40): jobs.append(("n", dict(key=n0, env=envA, T=5000, delta=0.5, name=f"Adaptive c={c:g}"), pol, s))
    if which == "configs":
        rng = np.random.default_rng(2026); cfgs = []
        for i in range(30):
            a = rng.uniform(-1.6, -0.6, 2); b0 = np.r_[rng.uniform(1, 4), rng.uniform(0.3, 1.5, 3)]
            b1 = b0 + np.r_[rng.uniform(0.2, 2.0), rng.uniform(-0.3, 0.5, 3)]
            cfgs.append(dict(key=i, env=dict(d=3, alpha=tuple(a), beta=[b0.tolist(), b1.tolist()], q=float(rng.uniform(0.3, 0.7)),
                                              sigma=float(rng.uniform(0.25, 1.0)), B=10.0), T=5000, delta=0.5))
        json.dump(cfgs, open("res3_configs_spec.json", "w"))
        for c in cfgs:
            for pol in POL:
                for s in range(10): jobs.append(("c", c, pol, s))
    if which == "misspec":
        for g in [0.0, 0.03, 0.06, 0.10]:
            for pol in POL:
                for s in range(20): jobs.append(("m", dict(key=g, env=envA, T=3000, delta=0.5, run=dict(gamma=g)), pol, s))
    if which == "learn":
        envB = dict(d=3, alpha=(-1.0, -1.0), beta=[[2, .5, 1, 1], [1, .25, .5, .5]], q=0.5, sigma=1.0, B=3.0, feat="unif22")
        for d in [0.4, 0.799, 1.0, 1.5]:
            for mode in ["knows gap", "learns gap", "never learns"]:
                run = dict(C0=0.8, learners=(mode == "learns gap"), never_learn=(mode == "never learns"))
                for pol, p in [("ETC tau=10", dict(policy="etc", tau=10.0, cdelta=1.0)), ("Adaptive c=0", dict(policy="adaptive", c_explore=0.0))]:
                    for s in range(30):
                        jobs.append(("l", dict(key=f"{d}|{mode}", env=envB, T=5000, delta=d, run=dict(run, **p), name=pol), pol, s))
    with Pool(2) as P: rows = P.map(job, jobs, chunksize=8)
    json.dump(agg(rows, None), open(f"res3_{which}.json", "w"), indent=1); print(which, "done", len(rows))
