# Part B — Four methods on the supplied histories (typed working)

States: A=(18,6,no) B=(20,6,no) C=(17,6,yes) D=(17,6,no) E=(21,6,no). Policy: hit A, C, D; stick B, E. γ = 1, α = 0.1.
Histories: G1: A -hit,0-> B -stick,+1-> END · G2: A -hit,-1-> END · G3: C -hit,0-> D -hit,0-> E -stick,0-> END · G4: A -hit,0-> B -stick,-1-> END.
> The scan of my *handwritten* original must be added by the student (see SUBMISSION.md). This file is the typed, step-by-step version.

## 1. Model-based
Counts: N(A,hit)=3 (→B twice, →END once), N(B,stick)=2 (→END twice), N(C,hit)=1, N(D,hit)=1, N(E,stick)=1. All other pairs unobserved.

| (s,a,s') | count | T = count/N(s,a) | mean R |
|---|---|---|---|
| A,hit,B | 2 | 2/3 | 0 |
| A,hit,END | 1 | 1/3 | −1 |
| B,stick,END | 2 | 2/2 = 1 | (+1 + −1)/2 = 0 |
| C,hit,D | 1 | 1 | 0 |
| D,hit,E | 1 | 1 | 0 |
| E,stick,END | 1 | 1 | 0 |

Sweep rule: V_{k+1}(s) = Σ T(s,π(s),s')·[R + V_k(s')], V(END)=0, V0=0.
- V1: A = 2/3·(0+0) + 1/3·(−1+0) = −1/3; B = 1·(0+0) = 0; C = 1·(0+V0(D)) = 0; D = 0; E = 0.
- V2: A = 2/3·(0+V1(B)=0) + 1/3·(−1) = −1/3; B = 0; C = V1(D) = 0; D = V1(E) = 0; E = 0.

| | A | B | C | D | E |
|---|---|---|---|---|---|
| V1 | −0.3333 | 0 | 0 | 0 | 0 |
| V2 | −0.3333 | 0 | 0 | 0 | 0 |

Sample probabilities (2/3, 1/3 from 3 samples) are only frequencies in 4 constructed games, not true dealing probabilities.

## 2. Direct evaluation (every-visit MC, γ=1)
Returns: G1: A +1, B +1. G2: A −1. G3: C 0, D 0, E 0. G4: A −1 (0 + −1), B −1.

| State | returns | n | average |
|---|---|---|---|
| A | +1, −1, −1 | 3 | −1/3 = −0.3333 |
| B | +1, −1 | 2 | 0 |
| C | 0 | 1 | 0 |
| D | 0 | 1 | 0 |
| E | 0 | 1 | 0 |

## 3. TD(0): V ← V + 0.1·(r + V(s') − V). Terminal V(END)=0.
| Pass | Game | State | Old | r | V(s') | Target | New |
|---|---|---|---|---|---|---|---|
| 1 | 1 | A | 0 | 0 | 0 | 0 | 0 |
| 1 | 1 | B | 0 | +1 | 0 | 1 | 0.1 |
| 1 | 2 | A | 0 | −1 | 0 | −1 | −0.1 |
| 1 | 3 | C | 0 | 0 | 0 | 0 | 0 |
| 1 | 3 | D | 0 | 0 | 0 | 0 | 0 |
| 1 | 3 | E | 0 | 0 | 0 | 0 | 0 |
| 1 | 4 | A | −0.1 | 0 | 0.1 | 0.1 | −0.1+0.1·0.2 = −0.08 |
| 1 | 4 | B | 0.1 | −1 | 0 | −1 | 0.1+0.1·(−1.1) = −0.01 |
| 2 | 1 | A | −0.08 | 0 | −0.01 | −0.01 | −0.08+0.1·0.07 = −0.073 |
| 2 | 1 | B | −0.01 | +1 | 0 | 1 | −0.01+0.1·1.01 = 0.091 |
| 2 | 2 | A | −0.073 | −1 | 0 | −1 | −0.073+0.1·(−0.927) = −0.1657 |
| 2 | 3 | C, D, E | 0 | 0 | 0 | 0 | 0 |
| 2 | 4 | A | −0.1657 | 0 | 0.091 | 0.091 | −0.1657+0.1·0.2567 = −0.14003 |
| 2 | 4 | B | 0.091 | −1 | 0 | −1 | 0.091+0.1·(−1.091) = −0.0181 |

Final: A −0.14003, B −0.0181, C 0, D 0, E 0 (after pass 1: A −0.08, B −0.01).

## 4. Q-learning: Q ← Q + 0.1·(r + max_a' Q(s',a') − Q), max over hit AND stick, END → 0.
| Pass | Game | (s,a) | Old | r | max Q(s') | Target | New |
|---|---|---|---|---|---|---|---|
| 1 | 1 | A,hit | 0 | 0 | 0 | 0 | 0 |
| 1 | 1 | B,stick | 0 | +1 | 0 | 1 | 0.1 |
| 1 | 2 | A,hit | 0 | −1 | 0 | −1 | −0.1 |
| 1 | 3 | C,hit / D,hit / E,stick | 0 | 0 | 0 | 0 | 0 |
| 1 | 4 | A,hit | −0.1 | 0 | max(0.1, 0)=0.1 | 0.1 | −0.08 |
| 1 | 4 | B,stick | 0.1 | −1 | 0 | −1 | −0.01 |
| 2 | 1 | A,hit | −0.08 | 0 | max(Q(B,stick)=−0.01, Q(B,hit)=0)=**0** | 0 | −0.072 |
| 2 | 1 | B,stick | −0.01 | +1 | 0 | 1 | 0.091 |
| 2 | 2 | A,hit | −0.072 | −1 | 0 | −1 | −0.1648 |
| 2 | 3 | C,hit / D,hit / E,stick | 0 | 0 | 0 | 0 | 0 |
| 2 | 4 | A,hit | −0.1648 | 0 | max(0.091, 0)=0.091 | 0.091 | −0.13922 |
| 2 | 4 | B,stick | 0.091 | −1 | 0 | −1 | −0.0181 |

Final Q (stick / hit): A 0 / −0.13922 · B −0.0181 / 0 · C 0 / 0 · D 0 / 0 · E 0 / 0.
Greedy: A → stick (untried), B → hit (untried, 0 > −0.0181), C, D, E → ties. An untried action's 0 is only the initialization,
not evidence: B's "hit" looks best purely because the tried action got negative samples.

## Why the tables differ
Model-based uses all games at once with a learned model; MC averages full returns (A −1/3, B 0); TD bootstraps one transition at a time
with α=0.1, so after two passes it is still biased toward its zero initialization (A −0.14, B −0.018) and depends on update order;
Q-learning is action-valued. Differing amounts of processing and tiny data → the tables need not agree. Replay checks update arithmetic only; it does not test action selection or exploration.
