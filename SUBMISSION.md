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

### Выводы по Части C
- Программа воспроизвела бумажные расчёты по всем четырём методам: сравнено 45 значений (V1 и V2 модели, возвраты Monte Carlo, V после двух проходов TD(0), Q после двух проходов Q-learning).
- Наибольшая разность — 3·10⁻¹⁷: это округление чисел с плавающей точкой, а не ошибка алгоритма. Значит, формулы и порядок обновлений реализованы верно.
- Итоговые таблицы методов различаются (для A: −0.33 у модели и Monte Carlo, −0.14 у TD, Q(A,hit) = −0.139), потому что данных всего 4 игры, а TD и Q-learning сдвигают оценку на 10% за шаг и после двух проходов ещё «помнят» нулевое начало.
- Повтор заданных игр проверяет арифметику обновлений, но не выбор ходов и не исследование.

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

### Выводы по Части D
**Фиксированная политика (hit до 20):**
- Модель сходилась за 5–12 кругов пересчёта; пропусков из-за недостающих следующих состояний нет; не посещённые ситуации помечены NA, а не нулями.
- Model-based и Monte Carlo почти совпадают на частых ситуациях ((20,6,без туза), 10 000 игр: 0.662 и 0.662): оба усредняют одни и те же данные.
- TD(0) отличается: постоянный шаг α = 0.1 тянет оценку к нулю на малых данных и оставляет шум ((18,10,без туза): −0.94 у TD против −0.74 у Monte Carlo).
- Редкие ситуации (1–3 посещения) оцениваются плохо всеми методами; с ростом числа игр оценки сближаются. Эталонных значений в задании нет, поэтому точность методов не ранжируется.
- Сам эталон проигрывает: средняя награда около −0.35.

**Q-learning:**
- На всех трёх сидах и при обоих значениях ε Q-learning улучшил результат с примерно −0.35 (эталон) до примерно −0.07. Неудачных сидов нет.
- Результат всё равно отрицательный: у дилера преимущество.
- ε = 0.2 и ε = 0 статистически неразличимы (разница около 0.01 сравнима с шумом ±0.01 на 10 000 игр); в сидах 11 и 22 чуть лучше ε = 0.2, в сиде 33 чуть лучше ε = 0.
- Туз влияет на решения: с «мягкой» рукой выгодно брать карту при больших суммах (сид 11, ε = 0: 17 с тузом — hit против всех карт дилера, 17 без туза — в основном stick).
- Редкие пары «ситуация + ход» имеют мало проб, их Q шумные; нулевая оценка непробованного хода не доказывает, что он хорош.
- Обрывов по лимиту 100 действий не было; исключённых игр нет.
- Конечное обучение улучшение не гарантирует: здесь оно получилось на трёх сидах, дальше не проверялось.
