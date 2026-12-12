"""Illustrative 'football-shirt store' reading of setting A (sim.py).
NOTHING here is real data or calibrated to any company. The shop story only gives names to the invented numbers:
  features x = (rarity, condition, era appeal), each in [0,1]
  group 0 = buyers in the UK, group 1 = buyers abroad (they pay more: larger beta_1)
  price units are arbitrary (cap B = 10); delta = largest allowed price gap for the same shirt.
Outputs: tables/t_shirt.tex (worked pricing example) and example_shirt.json (revenue story over T sales)."""
import numpy as np, json
from sim import fair_prices, ALPHA, BETA, Q, run

DELTA, T, SEEDS = 0.5, 5000, range(40)
shirts = {"Common recent replica": [0.1, 0.7, 0.2],
          "Mid-range vintage": [0.5, 0.6, 0.5],
          "Rare mint 1990s shirt": [0.9, 0.95, 0.9]}
rows = []
for name, x in shirts.items():
    z = np.array([1.0] + x); b = BETA @ z
    u0, u1 = -b[0] / (2 * ALPHA[0]), -b[1] / (2 * ALPHA[1])
    f0, f1 = fair_prices(ALPHA, b, Q, DELTA)
    rows.append((name, u0, u1, abs(u0 - u1), f0, f1, abs(f0 - f1)))
    print(f"{name:24s} unconstrained UK {u0:.2f} abroad {u1:.2f} (gap {abs(u0-u1):.2f}) | fair UK {f0:.2f} abroad {f1:.2f} (gap {abs(f0-f1):.2f})")

with open("../tables/t_shirt.tex", "w") as f:
    f.write("\\begin{tabular}{lccccc}\n\\toprule\n"
            "Shirt & Best UK & Best abroad & Gap & Fair UK & Fair abroad \\\\\n\\midrule\n")
    for n, u0, u1, g, f0, f1, g2 in rows:
        f.write(f"{n} & {u0:.2f} & {u1:.2f} & {g:.2f} & {f0:.2f} & {f1:.2f} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

story = {}
for label, pol, kw in [("Fair seller, knows demand (benchmark)", "etc", None),
                       ("Stops after trial (ETC, tau=2)", "etc", dict(tau=2.0)),
                       ("Keeps learning (adaptive, c=1)", "adaptive", dict(c_explore=1.0)),
                       ("Ignores fairness, knows demand", "oracle_unfair", None)]:
    revs, regs = [], []
    for s in SEEDS:
        if kw is None and label.startswith("Fair"):
            r, g, rv, bench = run(T, DELTA, "adaptive", s)   # bench is the fair clairvoyant expected revenue per round
            # rebuild benchmark revenue = revenue + regret of adaptive run
            revs.append((rv + r).sum()); regs.append(0.0)
        else:
            r, g, rv, _ = run(T, DELTA, pol, s, **(kw or {}))
            revs.append(rv.sum()); regs.append(r.sum())
    story[label] = dict(revenue=float(np.mean(revs)), regret=float(np.mean(regs)))
    print(label, round(np.mean(revs)), round(np.mean(regs)))
json.dump(dict(delta=DELTA, T=T, seeds=len(SEEDS), story=story), open("example_shirt.json", "w"), indent=1)
