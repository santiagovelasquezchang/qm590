"""Extended simulator: (a) misspecified demand (quadratic term gamma*p^2 that the linear learner ignores),
(b) strategic buyers that LEARN the posted gap from public history with a regression tree (the H(T) regime),
(c) random parameter configurations. Builds on sim2.Env / solve_fair."""
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sim2 import Env, solve_fair, EPS

def bench_misspec(env, Z, G, delta, gamma, n=90):
    """Clairvoyant fair benchmark when true expected demand is alpha*p + b + gamma*p^2 (2-D grid)."""
    grid = np.linspace(EPS, env.B, n); P0, P1 = np.meshgrid(grid, grid, indexing="ij")
    mask = np.abs(P0 - P1) <= delta
    b = Z @ env.beta.T; out = np.zeros(len(Z)); a0, a1 = env.alpha
    for t in range(len(Z)):
        v = env.q * P0 * (a0 * P0 + b[t, 0] + gamma * P0 ** 2) + (1 - env.q) * P1 * (a1 * P1 + b[t, 1] + gamma * P1 ** 2)
        v = np.where(mask, v, -np.inf); i = np.unravel_index(np.argmax(v), v.shape)
        p0, p1 = P0[i], P1[i]
        out[t] = p0 * (a0 * p0 + b[t, 0] + gamma * p0 ** 2) if G[t] == 0 else p1 * (a1 * p1 + b[t, 1] + gamma * p1 ** 2)
    return out

def run3(env, T, delta, policy, seed, tau=2.0, c_explore=0.0, n_init=60, lam=1e-3, C0=None, cdelta=0.0,
         gamma=0.0, learners=False, ridge_floor=-0.05, refit=100, never_learn=False):
    rng = np.random.default_rng(seed); Z, G, noise = env.draw(T, rng); b_true = Z @ env.beta.T
    if gamma == 0.0:
        bp0, bp1, _ = solve_fair(env.alpha[0], env.alpha[1], b_true[:, 0], b_true[:, 1], env.q, delta, env.B)
        bench = np.where(G == 0, bp0 * (env.alpha[0] * bp0 + b_true[:, 0]), bp1 * (env.alpha[1] * bp1 + b_true[:, 1]))
    else:
        bench = bench_misspec(env, Z, G, delta, gamma)
    regret = np.zeros(T); gap = np.zeros(T); mis = np.zeros(T, bool); rev = np.zeros(T); sgap = np.zeros(T)
    D = env.d + 2; A = [lam * np.eye(D) for _ in range(2)]; bv = [np.zeros(D) for _ in range(2)]; th = [None, None]
    T0 = int(np.ceil(tau * np.sqrt(T))); stop = T0 if policy == "etc" else n_init
    delta_eff = max(delta - cdelta * np.sqrt(np.log(max(T0, 2)) / max(T0, 1)), 0.0) if policy == "etc" else delta
    tree = None
    for t in range(T):
        g = G[t]; z = Z[t]; bt = b_true[t]; explore = t < stop
        if explore: p0 = p1 = rng.uniform(EPS, env.B)
        else:
            ah = np.array([min(th[0][0], ridge_floor), min(th[1][0], ridge_floor)]); bh = [th[0][1:] @ z, th[1][1:] @ z]
            P0, P1, _ = solve_fair(ah[0], ah[1], bh[0], bh[1], env.q, delta_eff, env.B); p0, p1 = float(P0[0]), float(P1[0])
            if policy == "adaptive" and c_explore > 0:
                eta = c_explore * (t + 1) ** (-0.25) * rng.choice([-1.0, 1.0])
                p0 = float(np.clip(p0 + eta, EPS, env.B)); p1 = float(np.clip(p1 + eta, EPS, env.B))
        reported = g
        if (not explore) and g == 0 and C0 is not None:
            if never_learn: reported = 1; mis[t] = True
            elif learners:   # buyers predict today's gap from public past gaps with a regression tree
                n_hist = t - stop
                if n_hist >= 30 and (n_hist % refit == 0 or tree is None):
                    tree = DecisionTreeRegressor(max_depth=4).fit(Z[stop:t, 1:], sgap[stop:t])
                if tree is not None and tree.predict(z[1:][None])[0] > C0: reported = 1; mis[t] = True
            elif (p0 - p1) > C0: reported = 1; mis[t] = True
        p = p0 if reported == 0 else p1
        mean = env.alpha[g] * p + bt[g] + gamma * p ** 2
        y = mean + noise[t]; er = p * mean
        regret[t] = bench[t] - er; rev[t] = er; gap[t] = abs(p0 - p1); sgap[t] = p0 - p1 if not explore else 0.0
        u = np.concatenate([[p], z]); k = reported if not explore else g
        A[k] += np.outer(u, u); bv[k] += u * y
        if (policy == "adaptive" and t >= stop - 1) or (policy == "etc" and t == stop - 1):
            th = [np.linalg.solve(A[0], bv[0]), np.linalg.solve(A[1], bv[1])]
    return dict(regret=regret, gap=gap, mis=mis, rev=rev)
