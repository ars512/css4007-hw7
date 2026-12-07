# Part A — States and actions (typed paper answers)

## First: the Blackjack MDP in my own words
*State* = what the player sees: (player sum, dealer's showing card, usable-ace flag). *Actions* = stick (0) or hit (1).
*Reward* = 0 for every non-terminal hit; at the end +1 win, −1 loss, 0 draw. *Termination* = stick, or bust (sum > 21).
The usable-ace flag must be in the state because the same sum behaves differently: soft 17 (A+6) can hit
safely (a ten turns the ace into 1 and leaves 17), hard 17 busts on any card ≥ 5. Without the flag the state is not Markov.

## 1. Blackjack
- Observation entries: 10 sums (12..21) × 10 dealer cards (1..10) × 2 flags = **200** (exact for this representation).
- Action labels: 2 (stick, hit). Q-table entries: 200 × 2 = **400**.
- It does **not** include sums < 12 (always hit-safe decisions, sums 4–11), nor the terminal marker, nor the dealer's hidden card,
  the deck composition (drawing with replacement, so no deck), or whose turn it is. So it counts only the restricted decision
  table, not the environment's state space (the real observation space also has sums 4–31, dealer 1–10, flag).
- Same observation, different situations: player {10,8} vs {9,9} (hard 18), or dealer showing 6 with hidden 10 (dealer has 16)
  vs hidden 5 (dealer has 11). A learner given the hidden card would learn a policy that cannot be executed by a real player.

## 2. Durak (2 players, 36 cards, non-transfer)
- Hands: C(36,6) = 36!/(6!·30!) = **1,947,792**. Order is ignored because a hand is a set. A hand alone is not a game state:
  trump, stock, discard, table, phase, turn and the opponent's cards are also needed.
- Known: own 6 + exposed trump = 7 cards; 29 unknown; candidate opponent hands = C(29,6) = **475,020**. These are not the
  full hidden states: the remaining 23 stock cards have an order (up to 23! orders) that affects future draws.
- Opening with 6 distinct cards on an empty table (no pass allowed): **6** actions.
- Defense vs 10♣, hearts trump, hand 6♣ 9♣ A♣ 7♥ Q♥ 8♠: same suit higher → A♣ (6♣, 9♣ are lower); trumps → 7♥, Q♥; 8♠ is
  neither. Legal: A♣, 7♥, Q♥, pick up = **4** legal actions.
- Simulator state: both hands, table attack/defense pairs, trump suit/card, ordered stock, discard, phase (attack/defend/
  throw-in), whose turn, attacker role. Player observes: own hand, table, trump, stock *size*, discard (if public), opponent hand
  *size*. The same visible table can hide different opponent hands and thus different futures. No single reachable-state number is claimed.

## 3. Tic-tac-toe
- Encodings: 3^9 = **19,683**. This is **not** the number of legal reachable positions (5,478 including terminals), because
  (1) many encodings have impossible counts (O > X, or X − O > 1), and (2) others have both players winning or play continuing
  after a win, which the rules forbid.
- Action labels: 9 (one per square). Position `X O X / . O . / . . .`: X = 2, O = 2 → equal counts, so **X to move**.
  Legal placements: squares (2,1), (2,3), (3,1), (3,2), (3,3) = **5** (O threatens the middle column).
- Board contents determine the turn in a legal game (X = O → X; X = O + 1 → O). Multiplying every encoding by 2 therefore
  would add impossible (board, turn) pairs and not count legal states.

## 4. Nim (2,3,4)
- Pile configurations: 3 × 4 × 5 = **60**. With player to move: 60 × 2 = **120 encodings**, including (0,0,0). It is an
  encoding count: e.g. (2,3,4) with the *second* player to move is unreachable from the stated start.
- Actions (pile, number): at (2,3,4): pile 1: (1,1),(1,2); pile 2: (2,1),(2,2),(2,3); pile 3: (3,1)…(3,4) → 2+3+4 = **9**.
  At (0,1,2): (2,1),(3,1),(3,2) = **3**. Terminal: **0** (game over).
- "Choose a pile" is incomplete: the quantity removed changes the result. With unlabeled piles, positions that differ only by
  pile permutation merge (and actions on equal piles merge), so counts fall; here they are not merged because the labeled encoding is used.

## Comparison table
| Game | Representation | State-count formula | Type of count | Action representation | Legal actions in example | Hidden info |
|---|---|---|---|---|---|---|
| Blackjack | (sum 12–21, dealer 1–10, ace) | 10·10·2 = 200 | exact for restricted table | 2 labels (stick/hit); Q = 400 | 2 | dealer's hole card |
| Durak | own hand only (6 of 36) / opponent hands | C(36,6) = 1,947,792; C(29,6) = 475,020 | component only (not full state) | play 1 card / pick up / end attack | 6 opening; 4 defense example | opponent hand, stock order |
| Tic-tac-toe | 3×3 board | 3^9 = 19,683 | encoding upper bound (5,478 reachable) | 9 square labels | 5 | none |
| Nim (2,3,4) | pile triple + player | 3·4·5·2 = 120 | encoding count | (pile, count): 9 labels at start | 9 at (2,3,4); 3 at (0,1,2); 0 terminal | none |

Largest Q-table: **Durak** (hand/hidden-card combinations, with ~36 card labels per action and unobservable stock); tic-tac-toe is
mid-sized (≤ 19,683 × 9); Blackjack and Nim are small. The count of action labels is a fixed size of the action space, whereas legal
actions depend on the current position (e.g. 9 labels in tic-tac-toe, only 5 legal here; 36 card labels in Durak, only 4 legal).
