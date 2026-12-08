"""
Exact optimal policy by dynamic programming (backward induction).

This is NOT reinforcement learning: it uses full knowledge of the model (fill probabilities,
price dynamics). It gives the true best policy for the discrete problem, so we can check how
close (a) the Avellaneda-Stoikov formula and (b) the model-free Q-learning agent get to the optimum.

Bellman equation, solved from the last step backwards:
    V[i, q] = max over actions  E[ reward + V[i+1, q_next] ],    V[n_steps, q] = 0
Each step has four outcomes: (bid filled?, ask filled?). Their probabilities and the expected
reward of each are known exactly, so the expectation is a sum of four terms.
"""
import numpy as np
from env import fill_prob
from policies import DELTAS, N_D


def solve(p):
    """Returns V (n_steps+1, n_q) and the optimal action table (n_steps, n_q)."""
    qs = np.arange(-p.q_max, p.q_max + 1)
    n_q = len(qs)
    db = np.repeat(DELTAS, N_D)[None, :]              # (1, n_actions) bid distance of each action
    da = np.tile(DELTAS, N_D)[None, :]                # (1, n_actions) ask distance of each action
    pb = np.where(qs[:, None] >= p.q_max, 0.0, fill_prob(db, p))   # (n_q, n_actions)
    pa = np.where(qs[:, None] <= -p.q_max, 0.0, fill_prob(da, p))

    V = np.zeros((p.n_steps + 1, n_q))
    best = np.zeros((p.n_steps, n_q), dtype=np.int64)
    for i in range(p.n_steps - 1, -1, -1):
        total = np.zeros_like(pb)
        for fb in (0, 1):
            for fa in (0, 1):
                prob = (pb if fb else 1 - pb) * (pa if fa else 1 - pa)
                q2 = qs[:, None] + fb - fa
                # expected reward: spread captured + q_next * (expected jump) - inventory penalty
                r = fb * db + fa * da + q2 * p.eta * (fa - fb) - p.phi * q2**2 * p.dt
                v_next = V[i + 1, np.clip(q2, -p.q_max, p.q_max) + p.q_max]
                total += prob * (r + v_next)
        best[i] = total.argmax(axis=1)
        V[i] = total.max(axis=1)
    return V, best
