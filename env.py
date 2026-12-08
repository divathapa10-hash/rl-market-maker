"""
Market-making environment (the Avellaneda-Stoikov world), vectorized over many sessions at once.

One session = n_steps time steps. At each step the market maker posts a bid at distance
delta_b below the mid price and an ask at distance delta_a above it. Then:
  1. Each quote is filled with probability 1 - exp(-lambda(delta) * dt), lambda(delta) = A * exp(-k * delta)
  2. The mid price moves:  dS = sigma * sqrt(dt) * Z   (+ an adverse-selection jump if eta > 0)

Adverse selection (eta > 0): after someone sells to us (bid filled) the price drops by eta, and after
someone buys from us (ask filled) it rises by eta. The counterparty "knew something". The original
Avellaneda-Stoikov model has eta = 0, so its formula does not account for this.

Reward per step (what the RL agent maximizes):
    reward = change in mark-to-market wealth  -  phi * q^2 * dt
where phi = gamma * sigma^2 / 2 is a running inventory penalty. Summed over a session this is
    objective = final PnL - phi * sum(q^2 dt),
a mean-variance version of the Avellaneda-Stoikov goal (more PnL, less inventory risk).
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class Params:
    S0: float = 100.0      # starting mid price
    sigma: float = 2.0     # volatility of the mid price (per sqrt of one session)
    T: float = 1.0         # session length
    n_steps: int = 200     # time steps per session
    A: float = 140.0       # order arrival rate when quoting at the mid
    k: float = 1.5         # how fast fill probability decays with distance from mid
    gamma: float = 0.1     # risk aversion
    q_max: int = 10        # inventory limit: stop buying at +q_max, stop selling at -q_max
    eta: float = 0.0       # adverse-selection jump per fill (0 = original model)

    @property
    def dt(self):
        return self.T / self.n_steps

    @property
    def phi(self):
        """Running inventory penalty coefficient."""
        return 0.5 * self.gamma * self.sigma**2


def fill_prob(delta, p):
    """Probability a quote at distance delta from the mid is filled within one step."""
    lam = p.A * np.exp(-p.k * np.maximum(delta, 0.0))
    return 1.0 - np.exp(-lam * p.dt)


class MarketEnv:
    """n parallel market-making sessions."""

    def __init__(self, p: Params, n: int, rng: np.random.Generator):
        self.p, self.n, self.rng = p, n, rng
        self.reset()

    def reset(self):
        self.i = 0                                   # current time step
        self.q = np.zeros(self.n, dtype=np.int64)    # inventory
        self.s = np.full(self.n, self.p.S0)          # mid price
        self.pnl = np.zeros(self.n)                  # mark-to-market PnL so far
        self.penalty = np.zeros(self.n)              # accumulated inventory penalty
        return self.q.copy()

    def step(self, delta_b, delta_a):
        """Post quotes, draw fills, move the price. Returns the reward for this step (array of length n)."""
        p, rng = self.p, self.rng
        pb = fill_prob(delta_b, p)
        pa = fill_prob(delta_a, p)
        pb = np.where(self.q >= p.q_max, 0.0, pb)    # at the inventory limit, the bid is not posted
        pa = np.where(self.q <= -p.q_max, 0.0, pa)
        fb = rng.random(self.n) < pb                  # someone sold to us at s - delta_b
        fa = rng.random(self.n) < pa                  # someone bought from us at s + delta_a
        self.q = self.q + fb - fa

        # Spread captured, measured against the current mid
        spread_gain = fb * delta_b + fa * delta_a
        # Price move: random noise plus adverse-selection jumps against us
        ds = p.sigma * np.sqrt(p.dt) * rng.standard_normal(self.n) + p.eta * (fa.astype(float) - fb)
        self.s = self.s + ds

        d_wealth = spread_gain + self.q * ds          # change in cash + inventory * price
        pen = p.phi * self.q**2 * p.dt
        self.pnl += d_wealth
        self.penalty += pen
        self.i += 1
        return d_wealth - pen

    @property
    def done(self):
        return self.i >= self.p.n_steps


def run_sessions(policy, p: Params, n: int, seed: int):
    """
    Evaluate a policy on n sessions. policy(i, q) -> (delta_b, delta_a) arrays.
    The same seed gives the same random numbers for every policy (common random numbers),
    so differences between policies are measured precisely.
    """
    env = MarketEnv(p, n, np.random.default_rng(seed))
    max_abs_q = np.zeros(n, dtype=np.int64)
    while not env.done:
        db, da = policy(env.i, env.q)
        env.step(np.broadcast_to(db, (n,)), np.broadcast_to(da, (n,)))
        max_abs_q = np.maximum(max_abs_q, np.abs(env.q))
    return {
        "pnl": env.pnl,
        "objective": env.pnl - env.penalty,
        "final_q": env.q,
        "max_abs_q": max_abs_q,
    }
