# Exploration Schedules for Fairness-Constrained Contextual Dynamic Pricing

Code and results for the QM 590 final team project (Fall 2026).

**Authors:** Santiago Velasquez, Nicolas Tovar — Purdue University
**Base paper:** Liu & Sun (2026), *Fairness-Aware Contextual Dynamic Pricing with Strategic Buyers*, [arXiv:2501.15338](https://arxiv.org/abs/2501.15338)

## What this is

Liu and Sun's policy explores random prices for a fixed `ceil(tau*sqrt(T))` rounds and then commits.
We ask whether a short warm-up plus re-estimation in every round loses less revenue while keeping
the price gap between the two groups within the tolerance `delta`.

Everything here is simulation. We use no real data, and we did not have access to the authors' code.

## Setup

```bash
pip install -r requirements.txt     # numpy, scikit-learn, matplotlib
```

Python 3.11+. The experiments run on 2 CPU cores in a few minutes each.

## Layout

| Path | What it is |
|---|---|
| `code/sim.py` | Setting A simulator, closed-form fair prices |
| `code/sim2.py` | General simulator: configurable `Env`, grid-search fair prices, strategic buyers |
| `code/sim3.py` | Extends `sim2` with misspecified demand (`gamma*p^2`) and buyers that learn the gap with a regression tree |
| `code/exps.py` | Main experiments (Sections 4.1–4.3) |
| `code/exp_e2b.py` | Setting B replication and the strategic-buyer sweep over `delta` (Section 4.4) |
| `code/sensitivity.py` | Robustness to noise, dimension and group share |
| `code/exps3.py` | Stress tests (Section 4.7): horizons, `n0` sweep, 30 random configurations, misspecification, learning buyers |
| `code/exp_tuned.py` | Warm-up tuning for **both** policies and the tuned-vs-tuned comparison (Table 8) |
| `code/example_shirt.py` | Worked shirt-store pricing example (Section 4.6) |
| `code/make_fig.py`, `code/make_fig2.py` | Figures 1 and 2 |
| `code/gen_tables.py` | Writes the LaTeX tables into `tables/` |
| `code/res*.json`, `code/results*.json` | Saved results, so the tables and figures can be rebuilt without re-running |
| `main.tex`, `refs.bib`, `tables/`, `figs/` | The paper |

`neurips_2026.sty` in this repo is a **stand-in**, not the official NeurIPS style file.

## Reproducing the paper

```bash
cd code
python exps.py          # Sections 4.1-4.3   -> results.json, results2.json, sensitivity.json
python exp_e2b.py       # Section 4.4        -> res_E2b.json
python exps3.py horizon # Section 4.7        -> res3_horizon.json
python exps3.py n0      #                    -> res3_n0.json
python exps3.py configs #                    -> res3_configs.json
python exps3.py misspec #                    -> res3_misspec.json
python exps3.py learn   #                    -> res3_learn.json
python exp_tuned.py     # Table 8            -> res3_etc_tau.json, res3_tuned.json
python example_shirt.py # Section 4.6        -> tables/t_shirt.tex
python gen_tables.py && python make_fig.py && python make_fig2.py
cd .. && latexmk -pdf main.tex
```

Every run is seeded, so the numbers reported in the paper come out exactly.

## The two policies

**ETC (baseline, following Liu & Sun).** Post one common uniform random price for
`T0 = ceil(tau*sqrt(T))` rounds, fit least squares per group, then post fair prices from those
estimates for the rest of the horizon. In setting B the fairness threshold is tightened by
`c_delta*sqrt(log(T0)/T0)`.

**Adaptive (ours).** Warm up for `n0` rounds, then re-estimate both groups by ridge regression
every round and post the fair prices implied by the current estimates. Optionally add a common
perturbation `eta_t = c*t^(-1/4)*xi_t` to both prices, which leaves the gap unchanged. `c = 0` is
greedy. Estimated price coefficients are clipped to stay negative.

Both policies compute prices from the same closed form, so the realized gap never exceeds `delta`
whatever the estimates are.

## Main results

| | |
|---|---|
| Setting A, T = 5000, default warm-ups | adaptive `c=0` 932 ± 26 vs ETC `tau=2` 2227 ± 37 |
| Horizon T = 50000 | adaptive 958 vs ETC `tau=1` 3485 |
| Warm-up `n0` 10 → 200 | adaptive regret 184 → 3121, so `n0` matters a lot |
| Tuned vs tuned | adaptive 2.6–4.4x lower at every horizon tried |
| 30 random configurations | adaptive better in 27/30, median regret ratio 0.94 |
| Setting B, Liu–Sun settings | our ETC cuts regret 34.9% vs the never-learning-buyers benchmark |
| Price of fairness | 6.7% of revenue at `delta = 0.5`, 0 at `delta >= 2` |

The tuned comparison uses the true simulator for tuning, which a real seller does not have.

## Known limits

- No real data. Liu and Sun calibrate on 2022 HMDA loan records; the site hosting them was not
  reachable from our environment, so that experiment is not reproduced here.
- No public code was found for Liu & Sun (2026), so the baseline is our own reading of the paper
  and our numbers may differ from theirs.
- The buyers that learn the gap are our construction (a depth-4 regression tree), not the decision
  tree or neural network the authors use.
- All configurations sit inside one linear model family, plus one quadratic misspecification test.

## Note on AI assistance

This project was prepared with substantial help from Claude (Anthropic): writing the simulation
code, running the experiments, checking sources, and drafting and revising the text. Every number
reported comes from a run of the code in this repository. The authors chose the research question,
reviewed the output, and are responsible for the content.
