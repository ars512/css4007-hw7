"""Part D: simulated Blackjack-v1 games. Run: python -m hw7.simulate"""
import csv, gzip, json, os
import numpy as np
import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .learners import *

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
SEEDS = {11: 1011, 22: 1022, 33: 1033}
CHECKPOINTS = (100, 1000, 10000)
MAX_ACTIONS = 100
ALPHA, GAMMA = 0.1, 1.0


def make_env():
    return gym.make("Blackjack-v1", natural=False, sab=False)


def obs_t(o):
    return (int(o[0]), int(o[1]), int(bool(o[2])))


def play(env, choose, first_seed=None, n_games=0, on_step=None, on_game=None):
    """Play n_games; learners only see (obs, action, reward, next obs, terminal flag).
    choose(obs) -> action. Returns per-game results [(reward, n_actions, cutoff)]."""
    results = []
    for g in range(1, n_games + 1):
        o, _ = env.reset(seed=first_seed) if (g == 1 and first_seed is not None) else env.reset()
        o = obs_t(o)
        ep, cut = [], False
        for step in range(1, MAX_ACTIONS + 1):
            a = choose(o)
            o2, r, term, trunc, _ = env.step(a)
            done = term or trunc
            o2 = END if done else obs_t(o2)   # terminal -> END for learners
            tr = (o, a, o2, float(r))
            ep.append(tr)
            if on_step:
                on_step(g, step, tr, done)
            if done:
                break
            o = o2
        else:
            cut = True
        results.append((ep[-1][3] if not cut else 0.0, len(ep), cut))
        if on_game:
            on_game(g, ep, cut)
    return results


def table_dir(name):
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    return d


def write_grid(path, values, counts, fmt="{:.3f}"):
    """CSV grid, rows = player sum 4..21, cols = dealer 1..10 (cell 'value (n)' or NA)."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["player_sum"] + [f"dealer_{d}" for d in range(1, 11)])
        for s in range(4, 22):
            row = [s]
            for d in range(1, 11):
                v, n = values.get((s, d)), counts.get((s, d), 0)
                row.append("NA" if v is None else f"{fmt.format(v)} (n={n})")
            w.writerow(row)


def fixed_policy_part():
    d = table_dir("fixed-policy")
    summary = {}
    for seed in SEEDS:
        env = make_env()
        rows, games = [], []
        def on_step(g, step, tr, done):
            rows.append([seed, g, step, *tr[0], tr[1], tr[3], tr[2] if tr[2] == END else "|".join(map(str, tr[2])), int(done)])
        def on_game(g, ep, cut):
            games.append(ep)
        res = play(env, fixed_policy, first_seed=seed, n_games=10000, on_step=on_step, on_game=on_game)
        cuts = sum(c for *_, c in res)
        with gzip.open(os.path.join(d, f"games_seed{seed}.csv.gz"), "wt", newline="") as f:
            w = csv.writer(f)
            w.writerow(["seed", "game", "step", "player_sum", "dealer_showing", "usable_ace", "action", "reward", "next_obs", "terminal"])
            w.writerows(rows)
        # all three learners consume the same saved games in the same order
        mb, mc, td = ModelBased(), MonteCarlo(GAMMA), TD0(ALPHA, GAMMA)
        for gi, ep in enumerate(games, 1):
            for tr in ep:
                mb.observe(*tr)
                td.update(tr[0], tr[2], tr[3])
            mc.process_game(ep)
            if gi in CHECKPOINTS:
                states = sorted({s for (s, a) in mb.n_sa})
                hist, conv, k, missing, affected = mb.evaluate(fixed_policy, states, tol=1e-6, max_sweeps=10000)
                V = hist[-1]
                summary[f"seed{seed}_games{gi}"] = {"model_sweeps": k, "converged": conv, "states_seen": len(states),
                    "missing_policy_pairs": [list(s) for s in missing], "affected_by_missing_successor": [list(s) for s in affected]}
                for ace in (0, 1):
                    for name, val, cnt in (
                        ("model", lambda s: V.get(s), lambda s: mb.n_sa.get((s, fixed_policy(s)), 0)),
                        ("mc", mc.value, lambda s: mc.n.get(s, 0)),
                        ("td", lambda s: td.V[s] if td.n.get(s, 0) else None, lambda s: td.n.get(s, 0))):
                        vals = {(sm, dl): val((sm, dl, ace)) for sm in range(4, 22) for dl in range(1, 11)}
                        cnts = {(sm, dl): cnt((sm, dl, ace)) for sm in range(4, 22) for dl in range(1, 11)}
                        vals = {k_: (v if cnts[k_] else None) for k_, v in vals.items()}
                        write_grid(os.path.join(d, f"V_{name}_seed{seed}_games{gi}_{'ace' if ace else 'noace'}.csv"), vals, cnts)
        summary[f"seed{seed}_cutoffs"] = cuts
        wins = sum(1 for r, *_ in res if r > 0); losses = sum(1 for r, *_ in res if r < 0)
        summary[f"seed{seed}_baseline_collection"] = {"wins": wins, "losses": losses, "draws": 10000 - wins - losses - cuts,
                                                      "mean_reward": float(np.mean([r for r, *_ in res]))}
    json.dump(summary, open(os.path.join(d, "summary.json"), "w"), indent=1)
    return summary


def train_q(seed, eps, log_rows):
    env = make_env()
    rng = np.random.default_rng(seed)       # action generator: exploration + tie breaking
    q = QLearning(ALPHA, GAMMA)
    def choose(o):
        if eps > 0 and rng.random() < eps:
            return int(rng.integers(2))
        return q.greedy(o, rng)
    def on_step(g, step, tr, done):
        q.update(tr[0], tr[1], tr[2], tr[3])
    res = play(env, choose, first_seed=seed, n_games=50000, on_step=on_step)
    return q, res


def evaluate(policy_fn, eval_seed, n=10000):
    env = make_env()
    res = play(env, policy_fn, first_seed=eval_seed, n_games=n)
    ok = [r for r, _, c in res if not c]
    return {"wins": sum(r > 0 for r in ok), "losses": sum(r < 0 for r in ok), "draws": sum(r == 0 for r in ok),
            "cutoffs": sum(c for *_, c in res), "mean_reward": float(np.mean(ok)) if ok else None, "games": len(ok)}


def q_part():
    d = table_dir("q-learning")
    rows, curves = [], {}
    for seed, eseed in SEEDS.items():
        for eps in (0.2, 0.0):
            q, res = train_q(seed, eps, None)
            tag = f"seed{seed}_eps{eps}"
            curves[(seed, eps)] = [np.mean([r for r, _, c in res[i:i + 1000] if not c]) for i in range(0, 50000, 1000)]
            cuts_tr = sum(c for *_, c in res)
            for ace in (0, 1):
                with open(os.path.join(d, f"Q_{tag}_{'ace' if ace else 'noace'}.csv"), "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["player_sum", "dealer", "Q_stick", "Q_hit", "n_stick", "n_hit", "greedy"])
                    for sm in range(4, 22):
                        for dl in range(1, 11):
                            s = (sm, dl, ace)
                            n0, n1 = q.n.get((s, 0), 0), q.n.get((s, 1), 0)
                            if n0 + n1 == 0:
                                continue
                            q0, q1 = q.Q[(s, 0)], q.Q[(s, 1)]
                            g = "tie" if q0 == q1 else ("hit" if q1 > q0 else "stick")
                            w.writerow([sm, dl, q0, q1, n0, n1, g])
            # frozen greedy evaluation (random tie-break with a seeded generator), no updates
            erng = np.random.default_rng(eseed)
            ev = evaluate(lambda o: q.greedy(o, erng), eseed)
            rows.append([seed, f"Q-learning eps={eps}", eseed, ev["wins"], ev["losses"], ev["draws"], ev["cutoffs"] + cuts_tr, ev["mean_reward"], cuts_tr])
        base = evaluate(fixed_policy, eseed)
        rows.append([seed, "baseline hit<20", eseed, base["wins"], base["losses"], base["draws"], base["cutoffs"], base["mean_reward"], 0])
    with open(os.path.join(d, "evaluation.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["training_seed", "policy", "evaluation_seed", "wins", "losses", "draws", "cutoffs(eval+train)", "mean_reward", "train_cutoffs"])
        w.writerows(rows)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4), sharey=True)
    for ax, seed in zip(axs, SEEDS):
        for eps, c in ((0.2, "tab:blue"), (0.0, "tab:orange")):
            ax.plot(range(1, 51), curves[(seed, eps)], label=f"training, eps={eps}", color=c)
            e = [r for r in rows if r[0] == seed and r[1] == f"Q-learning eps={eps}"][0][7]
            ax.axhline(e, color=c, ls="--", label=f"evaluation (frozen, greedy), eps={eps}")
        b = [r for r in rows if r[0] == seed and r[1].startswith("baseline")][0][7]
        ax.axhline(b, color="k", ls=":", label="evaluation baseline hit<20")
        ax.set_title(f"training seed {seed}"); ax.set_xlabel("block of 1,000 training games")
    axs[0].set_ylabel("mean reward"); axs[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(d, "training_curves.png"), dpi=130)
    return rows


if __name__ == "__main__":
    import gymnasium
    print("gymnasium", gymnasium.__version__, "numpy", np.__version__)
    s = fixed_policy_part()
    print(json.dumps({k: v for k, v in s.items() if "baseline" in k or "cutoffs" in k}, indent=1))
    for r in q_part():
        print(r)
