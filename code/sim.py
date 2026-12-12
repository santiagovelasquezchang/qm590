"""Fairness-constrained contextual dynamic pricing: ETC baseline (Liu & Sun style) vs adaptive extension.
Two groups, linear demand y = alpha_g * p + beta_g^T [1,x] + noise, price-gap constraint |p0 - p1| <= delta.
Group labels observed (regime delta < C0 where buyers report truthfully)."""
import numpy as np, json, sys
D = 3                       # feature dim (plus intercept)
B = 10.0                    # price upper bound
ALPHA = np.array([-1.2, -0.8])
BETA = np.array([[3.0, 1.0, 0.5, 0.5],
                 [4.5, 1.0, 0.8, 0.5]])
Q = 0.5                     # share of group 0
SIGMA = 0.5

def fair_prices(a, b, q, delta, bmax=B):
    """a: (2,) price coefs (<0), b: (2,) feature index b_g = beta_g^T [1,x]. Returns (p0, p1) maximising
    q*p0*(a0 p0+b0)+(1-q)*p1*(a1 p1+b1) s.t. |p0-p1|<=delta (closed form, concave problem)."""
    p0 = -b[0] / (2 * a[0]); p1 = -b[1] / (2 * a[1])
    if abs(p0 - p1) > delta:
        d = np.sign(p0 - p1) * delta            # p0 - p1 = d on the boundary
        den = 2 * (q * a[0] + (1 - q) * a[1])
        p1 = -(q * (2 * a[0] * d + b[0]) + (1 - q) * b[1]) / den
        p0 = p1 + d
    return np.clip(p0, 0.01, bmax), np.clip(p1, 0.01, bmax)

def exp_rev(g, p, b):
    return p * (ALPHA[g] * p + b[g])

def run(T, delta, policy, seed, tau=2.0, c_explore=1.0, n_init=60, lam=1e-3):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, size=(T, D)); Z = np.hstack([np.ones((T, 1)), X])
    G = (rng.uniform(size=T) > Q).astype(int)            # group 0 w.p. Q
    noise = rng.normal(0, SIGMA, size=T)
    regret = np.zeros(T); gap = np.zeros(T); rev = np.zeros(T)
    A = [lam * np.eye(D + 2) for _ in range(2)]; bvec = [np.zeros(D + 2) for _ in range(2)]
    theta = [None, None]; T0 = int(np.ceil(tau * np.sqrt(T)))
    for t in range(T):
        z = Z[t]; g = G[t]
        bt = BETA @ z
        # clairvoyant fair benchmark
        c0, c1 = fair_prices(ALPHA, bt, Q, delta)
        bench = exp_rev(g, (c0, c1)[g], bt)
        explore = False
        if policy == "etc":
            explore = t < T0
        elif policy == "adaptive":
            explore = t < n_init
        if policy == "oracle_unfair":
            p0, p1 = -bt[0] / (2 * ALPHA[0]), -bt[1] / (2 * ALPHA[1])
            p0, p1 = np.clip(p0, .01, B), np.clip(p1, .01, B)
        elif explore:
            p0 = p1 = rng.uniform(0.01, B)                # same price to both groups => gap 0
        else:
            if policy == "etc" and t == T0:
                pass
            est = []
            for k in range(2):
                th = theta[k]
                est.append(th)
            a_hat = np.array([min(est[0][0], -0.05), min(est[1][0], -0.05)])
            b_hat = np.array([est[0][1:] @ z, est[1][1:] @ z])
            p0, p1 = fair_prices(a_hat, b_hat, Q, delta)
            if policy == "adaptive":
                eta = c_explore * (t + 1) ** (-0.25) * rng.choice([-1.0, 1.0])
                p0 = float(np.clip(p0 + eta, 0.01, B)); p1 = float(np.clip(p1 + eta, 0.01, B))
        p = (p0, p1)[g]
        y = ALPHA[g] * p + bt[g] + noise[t]
        regret[t] = bench - exp_rev(g, p, bt); gap[t] = abs(p0 - p1); rev[t] = exp_rev(g, p, bt)
        if policy in ("etc", "adaptive"):
            u = np.concatenate([[p], z]); A[g] += np.outer(u, u); bvec[g] += u * y
            if policy == "adaptive" or t == T0 - 1:
                for k in range(2):
                    theta[k] = np.linalg.solve(A[k], bvec[k])
                if policy == "etc":
                    pass
            if policy == "adaptive" and t == n_init - 1:
                for k in range(2): theta[k] = np.linalg.solve(A[k], bvec[k])
    return regret, gap, rev, bench

if __name__ == "__main__":
    out = {}
    T = 5000; seeds = range(40)
    for delta in [0.25, 0.5, 1.0, 2.0]:
        for pol in ["etc", "adaptive", "oracle_unfair"]:
            R, Gp, Rv = [], [], []
            for s in seeds:
                r, g, rv, _ = run(T, delta, pol, s)
                R.append(np.cumsum(r)); Gp.append(g.max()); Rv.append(rv.sum())
            R = np.array(R)
            out[f"{pol}|{delta}"] = dict(mean=R.mean(0)[::50].tolist(), se=(R.std(0, ddof=1) / np.sqrt(len(R)))[::50].tolist(),
                                          final_mean=float(R[:, -1].mean()), final_se=float(R[:, -1].std(ddof=1) / np.sqrt(len(R))),
                                          max_gap=float(np.max(Gp)), revenue=float(np.mean(Rv)))
            print(pol, delta, round(out[f"{pol}|{delta}"]["final_mean"], 1), round(out[f"{pol}|{delta}"]["final_se"], 1),
                  "maxgap", round(out[f"{pol}|{delta}"]["max_gap"], 3), "rev", round(out[f"{pol}|{delta}"]["revenue"], 0), flush=True)
    json.dump(out, open("results.json", "w"))
