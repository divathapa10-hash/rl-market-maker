"""
Model-free reinforcement learning: tabular SARSA.

The agent does NOT know the fill probabilities, the volatility or the adverse-selection jump.
It only sees its state, picks quotes, and observes the reward. From experience it learns
    Q[state, action] = expected (discounted) future reward if it takes `action` in `state`
                       and then keeps following its policy.

State  = (time bucket, inventory). The session's 200 steps are grouped into n_buckets buckets.
Action = (bid distance, ask distance) from DELTAS x DELTAS (121 choices).

SARSA update (named after State, Action, Reward, next State, next Action):
    target = reward + beta * Q[next_state, next_action]      (just reward at the end of the session)
    Q[state, action] += alpha * (target - Q[state, action])
next_action is the action the agent ACTUALLY takes next; beta < 1 is a discount factor.

Design choices (each one fixed a problem we hit; see README, "What did not work"):
  1. SARSA, not Q-learning. Q-learning's target uses max over 121 noisy action values, which mostly picks
     actions that got lucky; the error compounded over 200 steps and it valued the start state at ~106
     when the true optimum is ~59. SARSA's target has no max, so no maximization bias.
  2. Coarse time buckets + discount. With one table row per time step there are 200 x 21 x 121 = 508k
     values to learn and most see little data; the agent plateaued well below the optimum. The exact
     solution (dp.py) shows the optimal quotes barely change with time, so grouping time into a few
     buckets loses little and gives each value hundreds of times more data. Within a bucket the state
     repeats, so a discount beta < 1 keeps the values finite: the agent looks ~1/(1-beta) steps ahead.
  3. Updates applied backwards in time after each batch of sessions is played, so information from the
     end of a session reaches earlier steps in one pass instead of one step per pass.

alpha = max(alpha_min, 1 / updates^0.6): shrinks as a table entry gets updated more often (each update
averages the TD errors of every parallel session that visited that entry at that step), with a floor.

Exploration: epsilon-greedy. With probability epsilon take a random action, otherwise the best known one.
epsilon decays linearly from 1 (pure exploration) to eps_end over the first 60% of training.
"""
import numpy as np
from env import MarketEnv
from policies import N_ACTIONS, action_to_deltas


def train(p, n_iters=1000, n_envs=1000, n_buckets=10, beta=0.97, eps_end=0.01, alpha_min=0.005,
          seed=0, log_every=0):
    rng = np.random.default_rng(seed)
    n_q = 2 * p.q_max + 1
    Q = np.zeros((n_buckets, n_q, N_ACTIONS))
    upd = np.zeros_like(Q)                             # update counts, for the learning rate
    env = MarketEnv(p, n_envs, rng)
    bucket = np.arange(p.n_steps) * n_buckets // p.n_steps   # time step -> bucket
    history = []

    def update(b, s, a, target):
        """Move Q[b, s, a] toward target, averaging sessions that share the same (s, a)."""
        local = s * N_ACTIONS + a
        Qb, ub = Q[b].reshape(-1), upd[b].reshape(-1)  # views into bucket b
        td = target - Qb[local]
        sum_td = np.bincount(local, weights=td, minlength=n_q * N_ACTIONS)
        cnt = np.bincount(local, minlength=n_q * N_ACTIONS)
        hit = np.nonzero(cnt)[0]
        ub[hit] += 1
        Qb[hit] += sum_td[hit] / cnt[hit] * np.maximum(alpha_min, 1.0 / ub[hit] ** 0.6)

    for it in range(n_iters):
        eps = max(eps_end, 1.0 - it / (0.6 * n_iters))

        # 1) Play one session in every parallel environment, storing what happened
        env.reset()
        S = np.empty((p.n_steps, n_envs), dtype=np.int64)
        A = np.empty((p.n_steps, n_envs), dtype=np.int64)
        R = np.empty((p.n_steps, n_envs))
        while not env.done:
            i = env.i
            S[i] = env.q + p.q_max
            greedy = Q[bucket[i], S[i]].argmax(axis=1)
            explore = rng.random(n_envs) < eps
            A[i] = np.where(explore, rng.integers(0, N_ACTIONS, n_envs), greedy)
            R[i] = env.step(*action_to_deltas(A[i]))

        # 2) SARSA updates from the last step back to the first
        for i in range(p.n_steps - 1, -1, -1):
            if i == p.n_steps - 1:
                target = R[i]
            else:
                target = R[i] + beta * Q[bucket[i + 1], S[i + 1], A[i + 1]]
            update(bucket[i], S[i], A[i], target)

        history.append(R.sum(axis=0).mean())
        if log_every and (it + 1) % log_every == 0:
            print(f"  iter {it + 1:5d}  epsilon {eps:.2f}  mean training return {np.mean(history[-log_every:]):7.2f}")

    greedy_table = Q.argmax(axis=2)                    # (n_buckets, n_q) best action per state
    return Q, greedy_table, np.array(history)
