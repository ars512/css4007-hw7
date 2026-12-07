"""Hand-written learners: model-based evaluation, every-visit Monte Carlo, TD(0), Q-learning.

Episodes are lists of transitions (state, action, next_state, reward); next_state == END at
termination. Arithmetic is generic, so the same code runs with float and with fractions.Fraction.
Actions: 0 = stick, 1 = hit.
"""
from collections import defaultdict

END = "END"
ACTIONS = (0, 1)


def fixed_policy(state):
    """Hit below 20, stick at 20 or 21. State = (player_sum, dealer_showing, usable_ace)."""
    return 1 if state[0] < 20 else 0


class ModelBased:
    """Counts outcomes per (s, a), estimates T and mean R, then evaluates a fixed policy."""

    def __init__(self):
        self.n_sa = defaultdict(int)
        self.n_sas = defaultdict(int)
        self.r_sum = defaultdict(float)  # sum of rewards per (s, a, s')
        self.order = []

    def observe(self, s, a, s2, r):
        if (s, a) not in self.n_sa:
            self.order.append((s, a))
        self.n_sa[(s, a)] += 1
        self.n_sas[(s, a, s2)] += 1
        self.r_sum[(s, a, s2)] = self.r_sum[(s, a, s2)] + r

    def model(self):
        """{(s,a): [(s2, prob, mean_reward, count)]} — only observed triples."""
        out = defaultdict(list)
        for (s, a, s2), c in self.n_sas.items():
            n = self.n_sa[(s, a)]
            out[(s, a)].append((s2, self.__div(c, n), self.__div(self.r_sum[(s, a, s2)], c), c))
        return out

    @staticmethod
    def __div(x, y):
        return x / y

    def evaluate(self, policy, states, sweeps=None, tol=None, max_sweeps=10000, zero=0.0):
        """Synchronous sweeps V_{k+1}(s) = sum_s' T(s,pi(s),s')[R + V_k(s')].

        States whose (s, pi(s)) pair was never observed are returned as None (missing) and are
        treated as value 0 when they appear as successors; `affected` lists states that use such
        a successor. Either a fixed number of sweeps or tolerance/max_sweeps is used.
        Returns (history [V1, V2, ...], converged, n_sweeps, missing, affected).
        """
        m = self.model()
        V = {s: zero for s in states}
        missing = {s for s in states if (s, policy(s)) not in m}
        affected = {s for s in states if s not in missing
                    and any(s2 != END and s2 in missing or (s2 != END and s2 not in V)
                            for s2, *_ in m[(s, policy(s))])}
        history, converged = [], False
        k = 0
        while True:
            if sweeps is not None and k >= sweeps:
                break
            if sweeps is None and k >= max_sweeps:
                break
            new = {}
            for s in states:
                if s in missing:
                    new[s] = zero
                    continue
                tot = zero
                for s2, p, r, _ in m[(s, policy(s))]:
                    tot = tot + p * (r + (zero if s2 == END else V.get(s2, zero)))
                new[s] = tot
            k += 1
            delta = max((abs(new[s] - V[s]) for s in states), default=0)
            V = new
            history.append(dict(V))
            if tol is not None and sweeps is None and delta < tol:
                converged = True
                break
        return history, converged, k, missing, affected


class MonteCarlo:
    """Every-visit Monte Carlo (gamma 1): average return from each nonterminal visit."""

    def __init__(self, gamma=1):
        self.gamma = gamma
        self.sum = defaultdict(float)
        self.n = defaultdict(int)

    def process_game(self, episode, log=None):
        g = 0
        returns = []
        for (s, a, s2, r) in reversed(episode):
            g = r + self.gamma * g
            returns.append((s, g))
        returns.reverse()
        for s, g in returns:
            self.sum[s] = self.sum[s] + g
            self.n[s] += 1
            if log is not None:
                log.append((s, g, self.n[s], self.sum[s] / self.n[s]))

    def value(self, s):
        return self.sum[s] / self.n[s] if self.n[s] else None


class TD0:
    def __init__(self, alpha, gamma=1, zero=0.0):
        self.alpha, self.gamma, self.zero = alpha, gamma, zero
        self.V = defaultdict(lambda: zero)
        self.n = defaultdict(int)

    def update(self, s, s2, r, log=None):
        old = self.V[s]
        nxt = self.zero if s2 == END else self.V[s2]
        target = r + self.gamma * nxt
        self.V[s] = old + self.alpha * (target - old)
        self.n[s] += 1
        if log is not None:
            log.append((s, old, r, nxt, target, self.V[s]))


class QLearning:
    def __init__(self, alpha, gamma=1, zero=0.0):
        self.alpha, self.gamma, self.zero = alpha, gamma, zero
        self.Q = defaultdict(lambda: zero)
        self.n = defaultdict(int)

    def update(self, s, a, s2, r, log=None):
        old = self.Q[(s, a)]
        best = self.zero if s2 == END else max(self.Q[(s2, b)] for b in ACTIONS)
        target = r + self.gamma * best
        self.Q[(s, a)] = old + self.alpha * (target - old)
        self.n[(s, a)] += 1
        if log is not None:
            log.append((s, a, old, r, best, target, self.Q[(s, a)]))

    def greedy(self, s, rng):
        q = [self.Q[(s, a)] for a in ACTIONS]
        if q[0] == q[1]:
            return int(rng.integers(2))
        return 0 if q[0] > q[1] else 1
