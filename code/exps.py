import sim2, numpy as np, json, sys
from multiprocessing import Pool
def one(args):
    envkw, T, delta, pol, kw, seed = args
    env = sim2.Env(**envkw); r = sim2.run(env, T, delta, pol, seed, **kw)
    c = np.cumsum(r["regret"]); idx = [min(i, T) - 1 for i in (1000, 2500, 5000, 10000, 20000)]
    return dict(cum=[float(c[i]) for i in idx if i < T], final=float(c[-1]), maxgap=float(r["gap"].max()), mis=float(r["mis"].sum() / T), rev=float(r["rev"].sum()))
def agg(rows):
    f = np.array([r["final"] for r in rows]); n = len(f)
    return dict(mean=float(f.mean()), se=float(f.std(ddof=1) / np.sqrt(n)), maxgap=max(r["maxgap"] for r in rows),
                mis=float(np.mean([r["mis"] for r in rows])), rev=float(np.mean([r["rev"] for r in rows])), n=n)
def sweep(pool, jobs, S):
    out = {}
    for name, (envkw, T, delta, pol, kw) in jobs.items():
        rows = pool.map(one, [(envkw, T, delta, pol, kw, s) for s in range(S)]); out[name] = agg(rows); print(name, out[name], flush=True)
    return out
SB = dict(d=3, alpha=(-1, -1), beta=[[2, .5, 1, 1], [1, .25, .5, .5]], q=0.5, sigma=1.0, B=3.0, feat="unif22")
if __name__ == "__main__":
    which = sys.argv[1]; S = int(sys.argv[2]); res = {}
    with Pool() as pool:
        if which == "E1":   # replication of Liu&Sun simulation settings, T=5000
            C0, d = 0.8, 0.799; T = 5000
            jobs = {"LS policy (ETC tau=10, truthful buyers)": (SB, T, d, "etc", dict(tau=10, C0=C0, cdelta=1.0)),
                    "LS benchmark (buyers never learn, always misreport)": (SB, T, d, "etc", dict(tau=10, C0=C0, cdelta=1.0, never_learn=True)),
                    "ETC tau=2": (SB, T, d, "etc", dict(tau=2, C0=C0, cdelta=1.0)),
                    "Adaptive c=0": (SB, T, d, "adaptive", dict(c_explore=0.0, C0=C0)),
                    "Adaptive c=1": (SB, T, d, "adaptive", dict(c_explore=1.0, C0=C0))}
        elif which == "E4":  # delta vs C0
            jobs = {}
            for d in [0.4, 0.6, 0.799, 1.0, 1.5]:
                jobs[f"ETC tau=10|{d}"] = (SB, 5000, d, "etc", dict(tau=10, C0=0.8, cdelta=1.0))
                jobs[f"Adaptive c=0|{d}"] = (SB, 5000, d, "adaptive", dict(c_explore=0.0, C0=0.8))
                jobs[f"Adaptive c=1|{d}"] = (SB, 5000, d, "adaptive", dict(c_explore=1.0, C0=0.8))
        elif which == "E2":  # low context diversity (setting A)
            jobs = {}
            for w in [0.5, 0.1, 0.02]:
                ek = dict(feat="narrow", width=w)
                jobs[f"ETC tau=1|{w}"] = (ek, 5000, 0.5, "etc", dict(tau=1.0))
                jobs[f"Adaptive c=0|{w}"] = (ek, 5000, 0.5, "adaptive", dict(c_explore=0.0))
                jobs[f"Adaptive c=1|{w}"] = (ek, 5000, 0.5, "adaptive", dict(c_explore=1.0))
        elif which == "E3":  # robustness one-at-a-time
            jobs = {}
            for nm, ek in [("sigma=0.25", dict(sigma=.25)), ("sigma=1", dict(sigma=1.)), ("sigma=2", dict(sigma=2.)), ("d=10", dict(d=10)), ("q=0.8", dict(q=.8))]:
                jobs[f"ETC tau=1|{nm}"] = (ek, 5000, 0.5, "etc", dict(tau=1.0))
                jobs[f"Adaptive c=0|{nm}"] = (ek, 5000, 0.5, "adaptive", dict(c_explore=0.0))
                jobs[f"Adaptive c=1|{nm}"] = (ek, 5000, 0.5, "adaptive", dict(c_explore=1.0))
        elif which == "ET":  # horizon sweep
            jobs = {}
            for T in [1000, 2500, 5000, 10000, 20000]:
                jobs[f"ETC tau=1|{T}"] = ({}, T, 0.5, "etc", dict(tau=1.0))
                jobs[f"Adaptive c=0|{T}"] = ({}, T, 0.5, "adaptive", dict(c_explore=0.0))
                jobs[f"Adaptive c=1|{T}"] = ({}, T, 0.5, "adaptive", dict(c_explore=1.0))
        res = sweep(pool, jobs, S)
    json.dump(res, open(f"res_{which}.json", "w"), indent=1)
