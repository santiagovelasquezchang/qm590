import exps, json
from multiprocessing import Pool
if __name__ == "__main__":
    jobs = {}
    for w in [0.5, 0.02, 0.0]:
        ek = dict(feat="narrow", width=w, sigma=2.0)
        jobs[f"ETC tau=1|{w}"] = (ek, 5000, 0.5, "etc", dict(tau=1.0))
        jobs[f"Adaptive c=0 n0=10|{w}"] = (ek, 5000, 0.5, "adaptive", dict(c_explore=0.0, n_init=10))
        jobs[f"Adaptive c=1 n0=10|{w}"] = (ek, 5000, 0.5, "adaptive", dict(c_explore=1.0, n_init=10))
    with Pool() as p: res = exps.sweep(p, jobs, 30)
    json.dump(res, open("res_E2b.json", "w"), indent=1)
