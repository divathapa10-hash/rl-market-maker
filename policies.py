"""
Quoting policies. Every policy is a function policy(i, q) -> (delta_b, delta_a):
  i = time step, q = inventory (array), deltas = distance of bid/ask from the mid price.
"""
import numpy as np

# Discrete quote distances the table-based agents can choose from (for bid and ask separately)
DELTAS = np.round(np.arange(0.0, 2.51, 0.25), 2)      # 0.00, 0.25, ..., 2.50  -> 11 choices
N_D = len(DELTAS)
N_ACTIONS = N_D * N_D                                 # 121 (bid choice, ask choice) pairs


def action_to_deltas(a):
    """Action index -> (delta_b, delta_a)."""
    return DELTAS[a // N_D], DELTAS[a % N_D]


def as_policy(p, sigma=None):
    """
    Avellaneda-Stoikov (2008) closed-form quotes.
      reservation price r = s - q * gamma * sigma^2 * (T - t)
      total spread        = gamma * sigma^2 * (T - t) + (2/gamma) * ln(1 + gamma/k)
    Quotes are r -/+ spread/2, written here as distances from the mid s.
    sigma can be overridden (e.g. with a volatility estimated from data).
    """
    sig = p.sigma if sigma is None else sigma

    def policy(i, q):
        tau = p.T - i * p.dt
        half = 0.5 * (p.gamma * sig**2 * tau + (2 / p.gamma) * np.log(1 + p.gamma / p.k))
        skew = q * p.gamma * sig**2 * tau
        return skew + half, -skew + half
    return policy


def symmetric_policy(p, half_spread):
    """Naive baseline: same distance on both sides, ignores inventory."""
    def policy(i, q):
        return np.full(q.shape, half_spread), np.full(q.shape, half_spread)
    return policy


def as_average_half_spread(p, sigma=None):
    """Average AS half-spread over a session; used to give the symmetric baseline the same width."""
    sig = p.sigma if sigma is None else sigma
    tau = p.T - np.arange(p.n_steps) * p.dt
    return 0.5 * np.mean(p.gamma * sig**2 * tau + (2 / p.gamma) * np.log(1 + p.gamma / p.k))


def table_policy(p, actions, n_buckets=None):
    """
    Policy stored as a lookup table: actions[time_index, q + q_max] = action index.
    If n_buckets is given, time is grouped into that many buckets (used by Q-learning).
    """
    def policy(i, q):
        t = i if n_buckets is None else i * n_buckets // p.n_steps
        a = actions[t, np.clip(q, -p.q_max, p.q_max) + p.q_max]
        return action_to_deltas(a)
    return policy
