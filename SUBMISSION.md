# HW7 submission — Blackjack

## AI-use declaration
Claude Code (Claude Sonnet 5.5) was used to write the learning code, run the experiments, and draft the typed paper answers and this
write-up. **Student must still:** add their own scan/photo of handwritten Part B work (committed before the learner code), and review
the text. Typed work in `docs/` is not a substitute for a handwritten original.

## Setup and reproduction
Python 3.15.2, gymnasium 1.4.0, numpy 2.5.4, matplotlib 3.11.2 (`requirements.txt`).
```
pip install -r requirements.txt
python -m hw7.replay      # Part C: fixed histories -> outputs/paper-replay/
python -m hw7.simulate    # Part D: ~2 min -> outputs/fixed-policy/, outputs/q-learning/
```
Environment: `gym.make("Blackjack-v1", natural=False, sab=False)`; seeded at the first reset of each run only.

## Part A — Count states and actions
See [docs/part_a_counting.md](docs/part_a_counting.md) (formulas, example legal actions, hidden information, comparison table).

## Part B — Paper calculations
Typed step-by-step working: [docs/part_b_paper_calculations.md](docs/part_b_paper_calculations.md). Handwritten scan: **to be added by student** (`docs/scans/`).

## Part C — Reproduce the calculations
Output: `outputs/paper-replay/replay_log.txt` (every update), `paper_exact_log.txt`, `comparison.csv`.
"Paper result" = the same hand-checked formulas evaluated in exact fractions (they match my typed working in Part B); "program" = floats.
All 45 compared values agree to ≤ 3e-17; no discrepancies beyond float rounding.

| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference | Explanation |
|---|---|---|---|---|---|---|
| Model-based | A | sweep 1 | -0.3333333333 | -0.3333333333 | 0.0e+00 | float rounding only |
| Model-based | B | sweep 1 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Model-based | C | sweep 1 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Model-based | D | sweep 1 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Model-based | E | sweep 1 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Model-based | A | sweep 2 | -0.3333333333 | -0.3333333333 | 0.0e+00 | float rounding only |
| Model-based | B | sweep 2 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Model-based | C | sweep 2 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Model-based | D | sweep 2 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Model-based | E | sweep 2 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Monte Carlo | A | final | -0.3333333333 | -0.3333333333 | 0.0e+00 | float rounding only |
| Monte Carlo | B | final | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Monte Carlo | C | final | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Monte Carlo | D | final | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Monte Carlo | E | final | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| TD(0) | A | pass 1 | -0.0800000000 | -0.0800000000 | 0.0e+00 | float rounding only |
| TD(0) | B | pass 1 | -0.0100000000 | -0.0100000000 | -8.7e-18 | float rounding only |
| TD(0) | C | pass 1 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| TD(0) | D | pass 1 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| TD(0) | E | pass 1 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| TD(0) | A | pass 2 | -0.1400300000 | -0.1400300000 | -2.8e-17 | float rounding only |
| TD(0) | B | pass 2 | -0.0181000000 | -0.0181000000 | -3.5e-18 | float rounding only |
| TD(0) | C | pass 2 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| TD(0) | D | pass 2 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| TD(0) | E | pass 2 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Q-learning | A,stick | pass 1 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Q-learning | A,hit | pass 1 | -0.0800000000 | -0.0800000000 | 0.0e+00 | float rounding only |
| Q-learning | B,stick | pass 1 | -0.0100000000 | -0.0100000000 | -8.7e-18 | float rounding only |
| Q-learning | B,hit | pass 1 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Q-learning | C,stick | pass 1 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Q-learning | C,hit | pass 1 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Q-learning | D,stick | pass 1 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Q-learning | D,hit | pass 1 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Q-learning | E,stick | pass 1 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Q-learning | E,hit | pass 1 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Q-learning | A,stick | pass 2 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Q-learning | A,hit | pass 2 | -0.1392200000 | -0.1392200000 | 0.0e+00 | float rounding only |
| Q-learning | B,stick | pass 2 | -0.0181000000 | -0.0181000000 | -3.5e-18 | float rounding only |
| Q-learning | B,hit | pass 2 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Q-learning | C,stick | pass 2 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Q-learning | C,hit | pass 2 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Q-learning | D,stick | pass 2 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Q-learning | D,hit | pass 2 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Q-learning | E,stick | pass 2 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |
| Q-learning | E,hit | pass 2 | 0.0000000000 | 0.0000000000 | 0.0e+00 | float rounding only |

### Conclusions for Part C
- The program reproduced the paper calculations for all four methods: 45 values compared (model V1 and V2, Monte Carlo returns, TD(0) values after two passes, Q-learning values after two passes).
- The largest difference is 3e-17, which is floating-point rounding, not an algorithm error. The formulas and the update order are therefore implemented correctly.
- The final tables of the methods differ (for A: -0.33 for the model and Monte Carlo, -0.14 for TD, Q(A,hit) = -0.139) because there are only 4 games, and TD and Q-learning move an estimate by only 10% per step, so after two passes they still carry the zero initialization.
- Replaying the supplied games checks the update arithmetic; it does not test action selection or exploration.

**Final values (summary table).**

| Method | Final result | A | B | C | D | E |
|---|---|---|---|---|---|---|
| Model-based (sweep 2) | V | -0.33333 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| Monte Carlo (final) | V | -0.33333 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| TD(0) (pass 2) | V | -0.14003 | -0.01810 | 0.00000 | 0.00000 | 0.00000 |
| Q-learning (pass 2) | Q(stick) / Q(hit) | 0.00000 / -0.13922 | -0.01810 / 0.00000 | 0.00000 / 0.00000 | 0.00000 / 0.00000 | 0.00000 / 0.00000 |
| Q-learning greedy action | | stick | hit | tie | tie | tie |

Paper and program agree on every row (max difference 3e-17); counts for Monte Carlo: A 3, B 2, C/D/E 1.

## Part D — Simulated games

### Fixed-policy value estimates
Logs: `outputs/fixed-policy/games_seed{11,22,33}.csv.gz` (seed, game, step, obs, action, reward, next obs, terminal; terminal next-obs = END).
Tables for checkpoints 100/1,000/10,000 games, per method, seed and ace flag: `V_{model,mc,td}_seed*_games*_{ace,noace}.csv`
(rows = player sum 4–21, cols = dealer 1–10, cell = value (n = visits), `NA` = never visited). Model-based sweeps converged
(tolerance 1e-6) in 5–12 sweeps in every run (`summary.json`). Under a fixed policy every visited state has its policy action observed and
every successor is itself visited or END, so no value was affected by missing successor information; unvisited states are left `NA`, never filled with 0.
No cut-offs. Baseline win/loss/draw over collected games (seed 11): 2991 / 6415 / 594, mean −0.342.

Selected states (seed 11; model / MC / TD):
| State (sum, dealer, ace) | 100 games | 1,000 games | 10,000 games |
|---|---|---|---|
| (20,6,no) frequent, n=157 | 0.00 / 0.00 / 0.00 (n=1) | 0.54 / 0.54 / 0.47 (n=13) | 0.66 / 0.66 / 0.72 |
| (18,10,no) frequent, n=415 | −0.18 / 0.00 / −0.16 (n=6) | −0.65 / −0.58 / −0.82 | −0.76 / −0.74 / −0.94 |
| (6,3,no) rare, n=15 | NA | −0.43 / −0.33 / −0.01 (n=3) | −0.53 / −0.47 / −0.35 |
| (16,2,ace) rare, n=14 | −1.0 / −1.0 / 0.0 (n=1) | −0.58 / −0.33 / −0.01 (n=3) | −0.63 / −0.21 / −0.36 |

Model-based and MC are almost identical at frequent states (same data; both estimate the mean return, differences come from the
model's sample-mean rewards and the convergence tolerance). TD differs: with α = 0.1 it is a recency-weighted bootstrap — after few visits it is pulled toward its zero
initialization (e.g. 0.47 vs 0.54 at 13 visits) and in states with variable returns it keeps noise (e.g. (18,10): −0.94 vs −0.74 after 415 visits, where successor values
are themselves noisy and the constant step size doesn't average). Rare states have few visits, so all three are unreliable and disagree more; they converge slowly as n grows. No ground-truth reference is supplied, so I make no accuracy claim.

### Q-learning and baseline evaluation
Training: 50,000 games per seed, α=0.1, γ=1, ε ∈ {0.2, 0}; evaluation: 10,000 new games, frozen greedy table (random seeded tie-break), no updates; seeds restarted per policy.
Cut-offs: 0 anywhere (training or evaluation); no games excluded.

| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |
|---|---|---|---|---|---|---|---|
| 11 | Q-learning eps=0.2 | 1011 | 4204 | 4894 | 902 | 0 | -0.0690 |
| 11 | Q-learning eps=0.0 | 1011 | 4102 | 4900 | 998 | 0 | -0.0798 |
| 11 | baseline hit<20 | 1011 | 2962 | 6462 | 576 | 0 | -0.3500 |
| 22 | Q-learning eps=0.2 | 1022 | 4209 | 4847 | 944 | 0 | -0.0638 |
| 22 | Q-learning eps=0.0 | 1022 | 4161 | 4909 | 930 | 0 | -0.0748 |
| 22 | baseline hit<20 | 1022 | 2935 | 6481 | 584 | 0 | -0.3546 |
| 33 | Q-learning eps=0.2 | 1033 | 4178 | 4941 | 881 | 0 | -0.0763 |
| 33 | Q-learning eps=0.0 | 1033 | 4227 | 4877 | 896 | 0 | -0.0650 |
| 33 | baseline hit<20 | 1033 | 2950 | 6496 | 554 | 0 | -0.3546 |

### Plots and learned policies
`outputs/q-learning/training_curves.png` (solid = training mean reward per 1,000 games, with exploration for ε=0.2; dashed/dotted horizontal lines = frozen evaluation).
`Q_seed*_eps*_{ace,noace}.csv`: Q(stick), Q(hit), visit counts and greedy action per visited state (`tie` when equal). Unvisited states are omitted.

### Explain your results
- **Model/values/actions.** Model-based learns T and R, then evaluates a *supplied* policy. MC and TD(0) learn state values for a supplied policy.
  Q-learning learns action values and *chooses actions* (control).
- **Terminal transitions.** Terminal updates use continuation 0 (target = r); for MC the return ends at the game end. A game is never cut off mid-way in these runs, so no truncated returns arose.
- **Usable aces.** Soft totals have different values and policies: the greedy tables show more hitting at soft 13–19 than at the same hard sums (e.g. seed 11, ε=0: soft 17 hits against every dealer card, hard 17 sticks against most).
- **Exploration and coverage.** ε=0.2 visits rare state-actions more; ε=0 still explores through random tie-breaking and noise, and some entries remain at a single sample, so rare-state decisions are noisy
  (policy tables differ between seeds and ε). Q-values for few visits are unreliable.
- **Seeds and improvement.** In all three seeds both Q-learners beat the hit-below-20 baseline on the same evaluation games: mean reward about −0.065 to −0.080 against −0.350 to −0.355.
  ε=0.2 was better in seeds 11 and 22 and ε=0 in seed 33, with differences (~0.01) comparable to the sampling noise of 10,000 games (s.e. ≈ 0.01), so I do not claim either ε is better. All values are negative:
  Blackjack favours the dealer, and finite training guarantees nothing — here it improved, but it was not tested beyond these 3 seeds.

### Conclusions for Part D

**Summary table: fixed-policy evaluation.**

| Seed | Baseline W / L / D (10,000 games) | Mean reward | Model sweeps to converge (100 / 1,000 / 10,000 games) | States seen at 10,000 games | Cut-offs |
|---|---|---|---|---|---|
| 11 | 2991 / 6415 / 594 | -0.3424 | 6/12/11 (all converged) | 280 | 0 |
| 22 | 2940 / 6447 / 613 | -0.3507 | 6/10/11 (all converged) | 280 | 0 |
| 33 | 2904 / 6489 / 607 | -0.3585 | 5/11/11 (all converged) | 280 | 0 |

**Summary table: Q-learning versus baseline (mean reward over 10,000 evaluation games).**

| Seed | Baseline | Q-learning eps 0.2 | Improvement | Q-learning eps 0 | Improvement |
|---|---|---|---|---|---|
| 11 | -0.3500 | -0.0690 | +0.2810 | -0.0798 | +0.2702 |
| 22 | -0.3546 | -0.0638 | +0.2908 | -0.0748 | +0.2798 |
| 33 | -0.3546 | -0.0763 | +0.2783 | -0.0650 | +0.2896 |

**Fixed policy (hit below 20):**
- The model converged in 5-12 sweeps; no values were affected by missing successor information; unvisited states are marked NA, not filled with zeros.
- Model-based and Monte Carlo nearly agree at frequent states ((20,6,no ace), 10,000 games: 0.662 and 0.662): both average the same data.
- TD(0) differs: the constant step size alpha = 0.1 pulls estimates toward zero on little data and keeps noise ((18,10,no ace): -0.94 for TD versus -0.74 for Monte Carlo).
- Rare states (1-3 visits) are estimated poorly by all methods; estimates converge as games accumulate. No exact reference values are supplied, so accuracy of the methods is not ranked.
- The baseline itself loses: mean reward about -0.35.

**Q-learning:**
- On all three seeds and for both epsilon values, Q-learning improved the mean reward from about -0.35 (baseline) to about -0.07. There were no failed seeds.
- The result is still negative: the dealer has the advantage.
- Epsilon 0.2 and epsilon 0 are statistically indistinguishable (a difference of about 0.01 is comparable to the +/-0.01 noise of 10,000 games); epsilon 0.2 is slightly better on seeds 11 and 22, epsilon 0 on seed 33.
- The usable ace affects decisions: with a soft hand it pays to hit at higher totals (seed 11, epsilon 0: soft 17 hits against every dealer card, hard 17 mostly sticks).
- Rare state-action pairs have few samples and noisy Q-values; a zero estimate for an untried action does not show that it is good.
- No games hit the 100-action safety limit; no games were excluded.
- Finite training does not guarantee improvement: here it improved on three seeds, and nothing beyond that was tested.
