# Learning guide

This guide takes you from "I built an Avellaneda-Stoikov simulator" to being able to explain every line of
this project in an interview. Work through it in order. Plan on roughly 2–3 weeks at a few hours a week.

**Rule for yourself:** do not put this on your resume until you can do the "Explain it" checks below
without looking at the code. Interviewers will push on details.

---

## Week 1: The ideas

### 1. Reinforcement learning in one paragraph
An **agent** sees a **state**, takes an **action**, gets a **reward**, and lands in a new state. It wants to
maximize total reward over time. It does not know the rules of the world; it learns from trying things.

Here: state = (time, inventory), action = (how far below the mid to bid, how far above to ask),
reward = change in wealth minus an inventory penalty.

### 2. The value of an action: Q
`Q(s, a)` = expected total future reward if you take action `a` in state `s` and then keep acting well.
If you knew Q, the best policy is simply: in each state, pick the action with the highest Q.
All the work is estimating Q.

### 3. The Bellman equation (the key idea)
The value now = reward now + value of where you end up:

    Q(s, a) = E[ r + Q(s', a') ]

Two ways to use it:
- **Dynamic programming** (`dp.py`): you know the probabilities, so you compute the expectation exactly,
  starting from the last time step and working backwards. Gives the true optimum.
- **Reinforcement learning** (`sarsa.py`): you don't know the probabilities, so you sample. Each time you
  see `(s, a, r, s', a')`, nudge Q(s, a) toward `r + Q(s', a')`:

      Q(s, a) ← Q(s, a) + α · (r + Q(s', a') − Q(s, a))

  The bracket is the **TD error** (temporal difference): how surprised you were.

### 4. Exploration vs. exploitation
If the agent always picks its current best action, it never discovers better ones. **ε-greedy**: with
probability ε pick a random action, otherwise the best. Start with ε = 1 (all random), shrink to ~0.01.

### 5. SARSA vs. Q-learning (you will be asked this)
- **Q-learning** target: `r + max over a' of Q(s', a')`. Learns the greedy policy directly.
- **SARSA** target: `r + Q(s', a')` where `a'` is the action actually taken next. Learns the policy it follows.
- Q-learning's `max` over noisy estimates is biased upward (it picks lucky ones). With 121 actions and
  200 steps this bias compounded badly in this project. That is why SARSA is used here.

**Read:** Sutton & Barto, *Reinforcement Learning: An Introduction* (free online), chapter 6 sections 6.1–6.5.

**Explain it (out loud, no notes):**
- What is Q? What is a TD error?
- Why does Q-learning overestimate? Why doesn't SARSA?
- What is the difference between dynamic programming and reinforcement learning?

---

## Week 2: The code, in this order

### 1. `env.py` (you already know most of this)
It is your original simulator, rewritten to run thousands of sessions at once with numpy arrays.
New pieces:
- `eta`: adverse selection. After a fill, the price jumps against you by η.
- `step()` returns the reward: `spread_gain + q * ds − phi * q² * dt`.

**Exercise:** prove to yourself that `spread_gain + q_new * ds` equals the change in `cash + q * price`.
(Write out cash and inventory before and after one fill.)

### 2. `policies.py`
The AS formula (same as your project), the symmetric baseline, and `table_policy`, which looks up an action
in a table. Note `DELTAS`: the 11 allowed quote distances. 11 × 11 = 121 actions.

### 3. `dp.py`
Backward induction. For each time step from last to first, for each inventory, for each of the 121 actions,
sum over the 4 outcomes (bid filled or not × ask filled or not):
`probability × (reward + value of the next state)`. Keep the best action.

**Exercise:** change `n_steps` to 5 and print `V` and `best`. Check one entry by hand.

### 4. `sarsa.py` (the core)
Read the docstring first, then:
- Play 1,000 sessions in parallel, storing states `S`, actions `A`, rewards `R`.
- Go backwards through time and apply the SARSA update.
- `bincount` averages the updates of sessions that hit the same (state, action) at the same step.

Three design choices, each fixing a real problem (the README's "What did not work" has the numbers):
1. SARSA instead of Q-learning (overestimation).
2. 10 time buckets instead of 200 time steps (not enough data per table entry), with a discount β = 0.97.
   **Why β?** Inside a bucket, the state can repeat (time bucket 3, inventory 0 → time bucket 3, inventory 0).
   Without β < 1, `Q = r + Q` keeps growing. With β, the agent effectively looks about 1/(1 − β) ≈ 33 steps ahead.
3. Backward updates (information travels from the end of the session to the start in one pass).

**Exercise:** set `beta=1.0` and run a short training. What happens to the Q values? Why?

### 5. `run_experiments.py`
Trains 5 agents per setting, evaluates every strategy on the same 20,000 sessions, and plots.

**Explain it:**
- Why evaluate all strategies on the same random numbers? (Paired comparison: the noise cancels,
  so a 0.6 difference is measurable with a 0.03 standard error.)
- Why 5 training seeds? (To show the result is not one lucky run.)
- Why a separate evaluation seed from the one used for tuning? (Tuning on your test set overfits it.)

---

## Week 3: Own the results

Rerun `python run_experiments.py` and check you get the README's numbers. Then be ready to answer:

1. **"Your agent beats Avellaneda-Stoikov. So AS is wrong?"**
   No. AS optimizes a different objective (exponential utility of terminal wealth) and its closed form is an
   approximation. Part of the gap in the standard model is objective mismatch. The stronger evidence is the
   adverse-selection case: the gap grows from 2.1 to 3.9 because of η, which AS does not model.

2. **"Why does the agent only close 30% of the gap to the optimum?"**
   Coarse time buckets, a discount that only approximates the finite horizon, residual exploration noise,
   and poorly estimated values in rarely visited states (large inventory).

3. **"Why did re-estimating σ make AS worse?"**
   Jumps from adverse selection inflate measured volatility (2.0 → 3.2). AS then skews its quotes as if
   inventory were much riskier. The real problem is toxic fills, not volatility.

4. **"What did the agent learn under adverse selection?"**
   To keep inventory small (std 1.34 vs 2.97 for AS), close to the optimum (1.40).

5. **"Would this work on real markets?"**
   Not as is. It is trained in a simulator. Next steps: calibrate the simulator to real data
   (your first project), richer state, and a neural network instead of a table.

6. **"What would you do differently?"**
   Neural-network function approximation instead of a table, finer quote grid, put the side of the last fill
   into the state so the agent can detect toxic flow.

## Extensions to try yourself (best way to really learn it)
- Add the side of the last fill to the state. Does the agent beat AS by more under adverse selection?
- Try `n_buckets` = 5 and 20, and `beta` = 0.95 and 0.99. Plot the objective against each.
- Make η random per session (some sessions toxic, some not). Can the agent still adapt?
