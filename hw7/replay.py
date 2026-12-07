"""Part C: replay the supplied histories. One command: python -m hw7.replay

Paper results are computed by hand-style exact arithmetic (fractions.Fraction); the program
results use floats. Both are produced by the same learner classes, so the comparison checks
arithmetic/bookkeeping, and the typed worked solution is in docs/paper_work.md.
"""
import csv, os, sys
from fractions import Fraction as F
from .learners import *

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", "paper-replay")
LABELS = ["A", "B", "C", "D", "E"]


def load_games():
    games = {}
    with open(os.path.join(ROOT, "data", "paper-games.csv")) as f:
        for r in csv.DictReader(f):
            games.setdefault(int(r["game"]), []).append(
                (r["state"], int(r["action"]), r["next_state"], int(r["reward"])))
    return [games[k] for k in sorted(games)]


def policy(label):  # fixed policy on labelled states A-E (sums 18,20,17,17,21)
    return 1 if label in ("A", "C", "D") else 0


def run(num):
    """Run all four methods with number type num (float or Fraction). Returns results + text log."""
    one, alpha = num(1), num(1) / 10 if num is F else 0.1
    zero = num(0)
    games = load_games()
    res, lines = {}, []
    p = lines.append

    # 1. model-based
    mb = ModelBased()
    for g in games:
        for s, a, s2, r in g:
            mb.observe(s, a, s2, num(r))
    p("== MODEL-BASED ==")
    for (s, a), tr in sorted(mb.model().items()):
        p(f"N({s},{'hit' if a else 'stick'}) = {mb.n_sa[(s, a)]}")
        for s2, pr, rr, c in sorted(tr):
            p(f"   T({s},{'hit' if a else 'stick'},{s2}) = {c}/{mb.n_sa[(s, a)]} = {float(pr):.6f}   R = {float(rr):.6f}")
    hist, *_ = mb.evaluate(policy, LABELS, sweeps=2, zero=zero)
    for k, V in enumerate(hist, 1):
        p(f"V{k}: " + ", ".join(f"{s}={float(V[s]):.6f}" for s in LABELS))
        for s in LABELS:
            res[("Model-based", s, f"sweep {k}")] = V[s]

    # 2. Monte Carlo
    mc = MonteCarlo()
    p("== MONTE CARLO (every visit) ==")
    for gi, g in enumerate(games, 1):
        log = []
        mc.process_game([(s, a, s2, num(r)) for s, a, s2, r in g], log)
        for s, ret, n, avg in log:
            p(f"game {gi} {s}: return {float(ret):+.1f}  -> count {n}, running avg {float(avg):.6f}")
    for s in LABELS:
        res[("Monte Carlo", s, "final")] = mc.value(s)
        p(f"MC {s}: n={mc.n[s]} avg={float(mc.value(s)):.6f}")

    # 3. TD(0), two passes
    td = TD0(alpha, 1, zero)
    p("== TD(0) alpha=0.1 ==")
    for ps in (1, 2):
        for gi, g in enumerate(games, 1):
            log = []
            for s, a, s2, r in g:
                td.update(s, s2, num(r), log)
            for s, old, r, nxt, tgt, new in log:
                p(f"pass {ps} game {gi} {s}: old={float(old):.6f} r={float(r):+.0f} V(s')={float(nxt):.6f} target={float(tgt):.6f} new={float(new):.6f}")
        for s in LABELS:
            res[("TD(0)", s, f"pass {ps}")] = td.V[s]
        p(f"after pass {ps}: " + ", ".join(f"{s}={float(td.V[s]):.6f}" for s in LABELS))

    # 4. Q-learning, two passes
    q = QLearning(alpha, 1, zero)
    p("== Q-LEARNING alpha=0.1 ==")
    for ps in (1, 2):
        for gi, g in enumerate(games, 1):
            log = []
            for s, a, s2, r in g:
                q.update(s, a, s2, num(r), log)
            for s, a, old, r, best, tgt, new in log:
                p(f"pass {ps} game {gi} Q({s},{'hit' if a else 'stick'}): old={float(old):.6f} r={float(r):+.0f} maxQ(s')={float(best):.6f} target={float(tgt):.6f} new={float(new):.6f}")
        for s in LABELS:
            for a in ACTIONS:
                res[("Q-learning", f"{s},{'hit' if a else 'stick'}", f"pass {ps}")] = q.Q[(s, a)]
        p(f"after pass {ps}: " + ", ".join(f"Q({s},{'h' if a else 's'})={float(q.Q[(s, a)]):.6f}" for s in LABELS for a in ACTIONS))
    p("greedy after pass 2: " + ", ".join(
        f"{s}:" + ("tie" if q.Q[(s, 0)] == q.Q[(s, 1)] else "hit" if q.Q[(s, 1)] > q.Q[(s, 0)] else "stick") for s in LABELS))
    return res, lines


def main():
    os.makedirs(OUT, exist_ok=True)
    paper, plines = run(F)
    prog, lines = run(float)
    with open(os.path.join(OUT, "replay_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(OUT, "paper_exact_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(plines) + "\n")
    rows, worst = [], 0.0
    for key in paper:
        pv, gv = paper[key], prog[key]
        d = float(gv) - float(pv)
        worst = max(worst, abs(d))
        rows.append([key[0], key[1], key[2], str(pv), f"{float(pv):.10f}", repr(gv), f"{d:.3e}"])
    with open(os.path.join(OUT, "comparison.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "state_or_state_action", "sweep_pass", "paper_exact", "paper_decimal", "program", "difference"])
        w.writerows(rows)
    print("\n".join(lines))
    print(f"\nCompared {len(rows)} values; max |program - exact paper| = {worst:.3e}")
    print(f"Outputs written to {OUT}")


if __name__ == "__main__":
    main()
