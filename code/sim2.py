"""General simulator for fairness-constrained contextual pricing (two groups, linear demand), with optional
strategic buyers (group 0 pays more and may misreport as group 1). Prices live in [EPS, B]; the fair
price pair is found by an exact 1-D grid search (the problem is concave), so box constraints are handled."""
import numpy as np
EPS = 0.01

class Env:
    def __init__(self, d=3, alpha=(-1.2, -0.8), beta=None, q=0.5, sigma=0.5, B=10.0, feat="unif01", width=0.5):
        self.d, self.q, self.sigma, self.B = d, q, sigma, B
        self.alpha = np.array(alpha, float)
        if beta is None:
            b0 = np.array([3.0, 1.0, 0.5, 0.5] + [0.3] * max(d - 3, 0)); b1 = np.array([4.5, 1.0, 0.8, 0.5] + [0.3] * max(d - 3, 0))
            beta = np.vstack([b0[:d + 1], b1[:d + 1]])
        self.beta = np.array(beta, float); self.feat, self.width = feat, width
    def draw(self, T, rng):
        if self.feat == "unif01": X = rng.uniform(0, 1, (T, self.d))
        elif self.feat == "unif22": X = rng.uniform(-2, 2, (T, self.d))
        elif self.feat == "narrow": X = 0.5 + rng.uniform(-self.width, self.width, (T, self.d))
        Z = np.hstack([np.ones((T, 1)), X]); G = (rng.uniform(size=T) > self.q).astype(int)
        return Z, G, rng.normal(0, self.sigma, T)

def solve_fair(a0, a1, b0, b1, q, delta, B, G=240):
    """Vectorised over leading dims of b0,b1 (arrays). Maximise q*r0(p0)+(1-q)*r1(p1) s.t. |p0-p1|<=delta, p in [EPS,B]."""
    b0 = np.atleast_1d(b0)[:, None]; b1 = np.atleast_1d(b1)[:, None]
    p1 = np.linspace(EPS, B, G)[None, :]
    u0 = np.clip(-b0 / (2 * a0), EPS, B)
    p0 = np.clip(u0, np.maximum(EPS, p1 - delta), np.minimum(B, p1 + delta))
    val = q * p0 * (a0 * p0 + b0) + (1 - q) * p1 * (a1 * p1 + b1)
    k = np.argmax(val, axis=1); r = np.arange(len(k))
    return p0[r, k], np.broadcast_to(p1, val.shape)[r, k], val[r, k]

def run(env, T, delta, policy, seed, tau=2.0, c_explore=0.0, n_init=60, lam=1e-3, C0=None, cdelta=0.0, never_learn=False, ridge_floor=-0.05):
    rng = np.random.default_rng(seed); Z, G, noise = env.draw(T, rng)
    b_true = Z @ env.beta.T                                   # (T,2)
    bp0, bp1, bval = solve_fair(env.alpha[0], env.alpha[1], b_true[:, 0], b_true[:, 1], env.q, delta, env.B)
    bench = np.where(G == 0, bp0 * (env.alpha[0] * bp0 + b_true[:, 0]), bp1 * (env.alpha[1] * bp1 + b_true[:, 1]))
    regret = np.zeros(T); gap = np.zeros(T); mis = np.zeros(T, bool); rev = np.zeros(T)
    D = env.d + 2; A = [lam * np.eye(D) for _ in range(2)]; bv = [np.zeros(D) for _ in range(2)]; th = [None, None]
    T0 = int(np.ceil(tau * np.sqrt(T))); stop = T0 if policy == "etc" else n_init
    delta_eff = max(delta - cdelta * np.sqrt(np.log(max(T0, 2)) / max(T0, 1)), 0.0) if policy == "etc" else delta
    for t in range(T):
        g = G[t]; z = Z[t]; bt = b_true[t]
        explore = t < stop
        if policy == "oracle_fair": p0, p1 = bp0[t], bp1[t]
        elif explore: p0 = p1 = rng.uniform(EPS, env.B)
        else:
            ah = np.array([min(th[0][0], ridge_floor), min(th[1][0], ridge_floor)]); bh = [th[0][1:] @ z, th[1][1:] @ z]
            P0, P1, _ = solve_fair(ah[0], ah[1], bh[0], bh[1], env.q, delta_eff, env.B)
            p0, p1 = float(P0[0]), float(P1[0])
            if policy == "adaptive" and c_explore > 0:
                eta = c_explore * (t + 1) ** (-0.25) * rng.choice([-1.0, 1.0])
                p0 = float(np.clip(p0 + eta, EPS, env.B)); p1 = float(np.clip(p1 + eta, EPS, env.B))
        reported = g
        if (not explore) and policy != "oracle_fair" and g == 0 and C0 is not None:
            if never_learn or (p0 - p1) > C0: reported = 1; mis[t] = True
        p = p0 if reported == 0 else p1
        y = env.alpha[g] * p + bt[g] + noise[t]
        er = p * (env.alpha[g] * p + bt[g]); regret[t] = bench[t] - er; rev[t] = er; gap[t] = abs(p0 - p1)
        if policy in ("etc", "adaptive"):
            u = np.concatenate([[p], z]); k = reported if not explore else g   # learner uses the *reported* label
            A[k] += np.outer(u, u); bv[k] += u * y
            if policy == "adaptive" and t >= stop - 1 or policy == "etc" and t == stop - 1:
                if policy == "adaptive" or t == stop - 1:
                    th = [np.linalg.solve(A[0], bv[0]), np.linalg.solve(A[1], bv[1])]
    return dict(regret=regret, gap=gap, mis=mis, rev=rev)
