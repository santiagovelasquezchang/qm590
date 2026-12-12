import json
L = lambda f: json.load(open(f))
E1, E2, E2b, E3, E4, ET = L("res_E1.json"), L("res_E2.json"), L("res_E2b.json"), L("res_E3.json"), L("res_E4.json"), L("res_ET.json")
pm = lambda r: f"${r['mean']:.0f}\\pm{r['se']:.0f}$"
def w(name, s): open(f"../tables/{name}.tex", "w").write(s)
# T1: replication setting B
rows = [("Liu--Sun benchmark (buyers never learn)", "LS benchmark (buyers never learn, always misreport)"), ("ETC $\\tau=10$ (Liu--Sun policy, our implementation)", "LS policy (ETC tau=10, truthful buyers)"),
        ("ETC $\\tau=2$", "ETC tau=2"), ("Adaptive $c=1$", "Adaptive c=1"), ("Adaptive $c=0$", "Adaptive c=0")]
s = "\\begin{tabular}{lccc}\n\\toprule\nPolicy & Regret & Revenue & Misreport rate \\\\\n\\midrule\n"
for lab, k in rows: s += f"{lab} & {pm(E1[k])} & {E1[k]['rev']:.0f} & {100*E1[k]['mis']:.0f}\\% \\\\\n"
w("t_repl", s + "\\bottomrule\n\\end{tabular}\n")
# T2: delta vs C0
s = "\\begin{tabular}{lccccc}\n\\toprule\n$\\delta$ & 0.4 & 0.6 & 0.799 & 1.0 & 1.5 \\\\\n\\midrule\n"
for lab, k in [("ETC $\\tau=10$", "ETC tau=10"), ("Adaptive $c=0$", "Adaptive c=0"), ("Adaptive $c=1$", "Adaptive c=1")]:
    s += lab + " & " + " & ".join(pm(E4[f"{k}|{d}"]) for d in [0.4, 0.6, 0.799, 1.0, 1.5]) + " \\\\\n"
s += "\\midrule\nMisreport rate, ETC & " + " & ".join(f"{100*E4[f'ETC tau=10|{d}']['mis']:.1f}\\%" for d in [0.4, 0.6, 0.799, 1.0, 1.5]) + " \\\\\n"
s += "Misreport rate, Adaptive $c=0$ & " + " & ".join(f"{100*E4[f'Adaptive c=0|{d}']['mis']:.1f}\\%" for d in [0.4, 0.6, 0.799, 1.0, 1.5]) + " \\\\\n"
w("t_strat", s + "\\bottomrule\n\\end{tabular}\n")
# T3: robustness (setting A, T=5000, delta=.5). base from E2 (width .5 == unif[0,1])
base = {k: E2[f"{k}|0.5"] for k in ["ETC tau=1", "Adaptive c=0", "Adaptive c=1"]}
s = "\\begin{tabular}{lccc}\n\\toprule\nVariation & ETC $\\tau=1$ & Adaptive $c=0$ & Adaptive $c=1$ \\\\\n\\midrule\n"
s += "Base ($\\sigma=0.5$, $d=3$, $q=0.5$) & " + " & ".join(pm(base[k]) for k in ["ETC tau=1", "Adaptive c=0", "Adaptive c=1"]) + " \\\\\n"
for nm, lab in [("sigma=0.25", "$\\sigma=0.25$"), ("sigma=1", "$\\sigma=1$"), ("sigma=2", "$\\sigma=2$"), ("d=10", "$d=10$"), ("q=0.8", "$q=0.8$")]:
    s += lab + " & " + " & ".join(pm(E3[f"{k}|{nm}"]) for k in ["ETC tau=1", "Adaptive c=0", "Adaptive c=1"]) + " \\\\\n"
w("t_robust", s + "\\bottomrule\n\\end{tabular}\n")
# T4: diversity
s = "\\begin{tabular}{llccc}\n\\toprule\nSetting & Feature half-width & ETC $\\tau=1$ & Adaptive $c=0$ & Adaptive $c=1$ \\\\\n\\midrule\n"
for wd in ["0.5", "0.1", "0.02"]:
    s += f"$\\sigma=0.5$, $n_0=60$ & {wd} & " + " & ".join(pm(E2[f"{k}|{wd}"]) for k in ["ETC tau=1", "Adaptive c=0", "Adaptive c=1"]) + " \\\\\n"
s += "\\midrule\n"
for wd in ["0.5", "0.02", "0.0"]:
    s += f"$\\sigma=2$, $n_0=10$ & {wd} & " + pm(E2b[f"ETC tau=1|{wd}"]) + " & " + pm(E2b[f"Adaptive c=0 n0=10|{wd}"]) + " & " + pm(E2b[f"Adaptive c=1 n0=10|{wd}"]) + " \\\\\n"
w("t_div", s + "\\bottomrule\n\\end{tabular}\n")
# T5: horizon
s = "\\begin{tabular}{lccccc}\n\\toprule\n$T$ & 1000 & 2500 & 5000 & 10000 & 20000 \\\\\n\\midrule\n"
for lab, k in [("ETC $\\tau=1$", "ETC tau=1"), ("Adaptive $c=0$", "Adaptive c=0"), ("Adaptive $c=1$", "Adaptive c=1")]:
    s += lab + " & " + " & ".join(pm(ET[f"{k}|{T}"]) for T in [1000, 2500, 5000, 10000, 20000]) + " \\\\\n"
w("t_horizon", s + "\\bottomrule\n\\end{tabular}\n")
