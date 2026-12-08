# Reinforcement Learning Market Maker vs. Avellaneda-Stoikov

A model-free reinforcement learning agent (SARSA) that learns to quote bid and ask prices from experience,
compared against the Avellaneda-Stoikov (2008) formula, a fixed-spread baseline and the exact optimal
policy computed by dynamic programming.

Two questions:
1. **Standard model.** Can an agent that never sees the model learn quotes as good as the formula?
2. **Adverse selection.** When the formula's assumptions are wrong (prices jump against you after each fill),
   does the learning agent adapt where the formula cannot?

## Results

Objective per session = final PnL − φ·Σq²dt (profit minus an inventory-risk penalty; higher is better).
All strategies are evaluated on the same 20,000 simulated sessions. The agent was trained with 5 random seeds.

| Strategy | Standard model (η = 0) | Adverse selection (η = 0.3) |
|---|---|---|
| Symmetric fixed spread | 55.4 | 40.8 |
| Avellaneda-Stoikov formula | 56.8 | 45.2 |
| AS with σ re-estimated from data | — | 41.0 |
| **SARSA agent (mean of 5 seeds)** | **57.4** | **46.4** |
| Optimal policy (dynamic programming, knows the model) | 58.9 | 49.0 |

| | η = 0 | η = 0.3 |
|---|---|---|
| SARSA minus AS (paired std. error) | +0.59 (0.03) | +1.21 (0.03) |
| Range across the 5 training seeds | +0.47 to +0.64 | +1.13 to +1.34 |
| Share of the AS-to-optimal gap closed by SARSA | 28% | 31% |
| Std of final inventory: AS / SARSA / optimal | 2.97 / 2.73 / 3.41 | 2.97 / 1.34 / 1.40 |

![objective comparison](objective_comparison.png)

**How to read this**
- Learning only from rewards, the agent beat the formula in both settings and on every training seed,
  but captured only about 30% of the possible improvement. It does not reach the optimum.
- Under adverse selection the formula's shortfall nearly doubles (2.1 → 3.9). The agent learned on its own to
  hold much less inventory (std 1.34, close to the optimal 1.40, vs 2.97 for AS): when fills are toxic,
  carrying inventory is costly.
- The "obvious fix" for AS, re-estimating σ from the observed prices, made it **worse** (45.2 → 41.0). The jumps
  inflate measured volatility (2.0 → 3.2), so AS skews its quotes far too hard. Adverse selection is not
  volatility, and a model that conflates them mis-prices it.
- The exact optimum skews quotes much less than the AS formula at large inventory (see below). The AS
  closed form is an approximation, and it targets a slightly different objective (see Limitations).

![quotes vs inventory](quotes_vs_inventory.png)

The agent's quotes at large inventory (|q| ≥ 4) are noisy because it rarely visits those states.

## How it works

| File | What it does |
|---|---|
| `env.py` | The market simulator: exponential fill probabilities, random-walk mid price, optional adverse-selection jump η. Vectorized over thousands of sessions. |
| `policies.py` | The Avellaneda-Stoikov formula, the symmetric baseline, and lookup-table policies. The quote grid is 0 to 2.5 in steps of 0.25, for bid and ask separately (121 actions). |
| `dp.py` | Exact optimal policy by backward induction on the Bellman equation. Uses the true model; serves as the benchmark. |
| `sarsa.py` | The reinforcement learning agent. Never sees the model. |
| `run_experiments.py` | Trains 5 agents per setting, evaluates everything, writes `results.json` and the plots. |

Run: `pip install -r requirements.txt`, then `python run_experiments.py` (about 5 minutes on 2 cores).

**The agent.** State = (time bucket, inventory); action = (bid distance, ask distance).
It learns Q(state, action), the expected future reward, with the SARSA update
`Q ← Q + α·(r + β·Q(next state, next action) − Q)`, exploring with ε-greedy actions.
Reward per step = change in mark-to-market wealth − φ·q²·dt, with φ = γσ²/2.

**Check that the simulator and benchmark agree.** The dynamic-programming value of the start state (58.80)
matches the simulated objective of the DP policy (58.89 ± 0.05), so the benchmark is trustworthy.

## What did not work (and why the final design looks the way it does)

1. **Q-learning overestimated values.** Its target uses the max over 121 noisy action values, which mostly picks
   actions that got lucky; the error compounded over 200 steps. It valued the start state at ~106 (truth: 59)
   and its policy scored 22–34.
2. **Double Q-learning went the other way.** It removes the upward bias, but with a sparse table the second
   estimate was often barely trained: the start value fell to ~2–7 (truth: 59) and the policy scored ~52.
3. **One table row per time step learned too slowly.** 200 × 21 × 121 = 508,000 values; most saw little data and
   the agent plateaued around 50–52. The exact solution showed the optimal quotes barely change with time,
   so grouping time into 10 buckets (with a discount β = 0.97 to keep values finite) gave each value far more data.
4. **Monte Carlo returns were too noisy** to tell neighboring actions apart (policy scored ~34).
5. **Updating forward in time was too slow** to pass information back through 200 steps; updating
   backwards after each batch of sessions fixed it.

Hyperparameters (buckets, β, learning-rate floor) were tuned on evaluation seed 123. The results above use a
fresh evaluation seed (2026) that was never used during development.

## Limitations

- **Simulation only.** The agent learns in a simulated market; nothing here shows it would work on real data.
- **Objective mismatch.** AS (2008) maximizes exponential utility of terminal wealth and uses an approximation;
  this project scores everyone on a running inventory-penalty objective. Part of AS's shortfall in the standard
  model reflects that mismatch, not a flaw in the formula. The adverse-selection comparison is the more
  meaningful one, since the gap there grows because of η.
- **Coarse quote grid.** The agent and the DP optimum choose from steps of 0.25; AS is continuous.
- **Tabular learning does not scale.** It works because the state is tiny (time, inventory). Richer states
  (order book features, recent fills) need function approximation, such as a neural network.
- **The learning curve mostly tracks the exploration schedule.** Training return rises as ε decays, then plateaus.
- **η is constant and known to exist.** Real adverse selection varies with conditions and must be detected.

## Next steps

- Neural-network agent (DQN or PPO) with richer state, e.g. the side of the last fill, to detect toxic flow
- Train in a simulator calibrated to the real Binance data from the companion project
- Finer quote grid and full time resolution, to close the remaining gap to the optimum

## Related project

[Avellaneda-Stoikov market maker](https://github.com/divathapa10-hash/-avellaneda-stoikov-market-maker):
implementation of the formula, calibration on real crypto data, out-of-sample tests and a placebo test.

## Author
Diva Thapa Chhetri
