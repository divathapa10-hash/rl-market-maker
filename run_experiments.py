"""
Run both experiments and make the plots.

  Experiment 1 - standard Avellaneda-Stoikov world (eta = 0).
      Question: can a model-free agent learn, from experience alone, quotes as good as the formula?
  Experiment 2 - adverse selection (eta = 0.3): after each fill the price jumps against us.
      Question: when the formula's assumptions are wrong, does the learning agent adapt?

In each experiment we compare four strategies on the same objective
    objective = final PnL - phi * sum(q^2 dt)        (higher is better)
  - Optimal (dynamic programming): the best possible policy on the same quote grid. Uses the true model.
  - Avellaneda-Stoikov formula.
  - Symmetric fixed spread (same average width as AS), ignores inventory.
  - SARSA agent (reinforcement learning): never sees the model, learns from rewards only.

Honest-evaluation rules:
  - The agent is trained with 5 different random seeds; we report the average and the spread across seeds.
  - Hyperparameters were tuned on evaluation seed 123. Final results use a fresh evaluation seed (2026)
    that was never used during development.
  - All strategies are evaluated on the same 20,000 simulated sessions (common random numbers),
    so differences between them are measured precisely (paired standard errors).

Usage: python run_experiments.py           (about 5 minutes on 2 CPU cores)
Needs: numpy, matplotlib
"""
import json
from multiprocessing import Pool
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env import Params, MarketEnv, run_sessions
from policies import as_policy, symmetric_policy, as_average_half_spread, table_policy, action_to_deltas
import dp
import sarsa

EVAL_SEED = 2026
N_EVAL = 20000
TRAIN_SEEDS = [1, 2, 3, 4, 5]
N_BUCKETS = 10


def realized_sigma(p, seed=7):
    """Volatility a trader would measure from mid-price changes while quoting (includes the jumps)."""
    env = MarketEnv(p, 2000, np.random.default_rng(seed))
    pol, moves = as_policy(p), []
    while not env.done:
        s0 = env.s.copy()
        env.step(*pol(env.i, env.q))
        moves.append(env.s - s0)
    return float(np.std(moves) / np.sqrt(p.dt))


def train_one(args):
    eta, seed = args
    p = Params(eta=eta)
    _, table, hist = sarsa.train(p, n_buckets=N_BUCKETS, seed=seed)
    return eta, seed, table, hist


def summarize(r):
    return {"objective": float(r["objective"].mean()), "pnl_mean": float(r["pnl"].mean()),
            "pnl_std": float(r["pnl"].std()), "final_inv_std": float(r["final_q"].std()),
            "max_abs_inv": float(r["max_abs_q"].mean())}


def main():
    etas = [0.0, 0.3]
    with Pool(2) as pool:
        trained = pool.map(train_one, [(eta, s) for eta in etas for s in TRAIN_SEEDS])

    results, curves, tables = {}, {}, {}
    for eta in etas:
        p = Params(eta=eta)
        sig_hat = realized_sigma(p)
        _, best = dp.solve(p)
        base = {
            "Optimal (DP)": table_policy(p, best),
            "Avellaneda-Stoikov": as_policy(p),
            "Symmetric": symmetric_policy(p, as_average_half_spread(p)),
        }
        if eta > 0:
            base["AS, recalibrated sigma"] = as_policy(p, sig_hat)
        runs = {name: run_sessions(pol, p, N_EVAL, EVAL_SEED) for name, pol in base.items()}

        agent_runs = []
        for e, seed, table, hist in trained:
            if e != eta:
                continue
            agent_runs.append(run_sessions(table_policy(p, table, N_BUCKETS), p, N_EVAL, EVAL_SEED))
            curves.setdefault(eta, []).append(hist)
            tables.setdefault(eta, []).append(table)

        res = {name: summarize(r) for name, r in runs.items()}
        objs = np.array([r["objective"].mean() for r in agent_runs])
        res["SARSA agent"] = {k: float(np.mean([summarize(r)[k] for r in agent_runs])) for k in res["Symmetric"]}
        res["SARSA agent"]["objective_by_seed"] = objs.round(2).tolist()

        # Paired comparison vs AS
        # per session: (average of the 5 agents) minus AS, on the same 20,000 sessions
        diff = np.mean([r["objective"] for r in agent_runs], axis=0) - runs["Avellaneda-Stoikov"]["objective"]
        res["SARSA minus AS"] = {"mean": float(diff.mean()), "std_error": float(diff.std() / np.sqrt(len(diff))),
                                 "worst_seed": float(min(objs) - res["Avellaneda-Stoikov"]["objective"]),
                                 "best_seed": float(max(objs) - res["Avellaneda-Stoikov"]["objective"])}
        gap = res["Optimal (DP)"]["objective"] - res["Avellaneda-Stoikov"]["objective"]
        res["share of AS-to-optimal gap closed by SARSA"] = float(diff.mean() / gap) if gap > 0 else None
        res["realized_sigma"] = sig_hat
        results[f"eta={eta}"] = res

        print(f"\n=== eta = {eta} ({'standard model' if eta == 0 else 'adverse selection'}) ===")
        print(f"{'strategy':<26}{'objective':>10}{'mean PnL':>10}{'std PnL':>9}{'std inv':>9}")
        for name in list(base) + ["SARSA agent"]:
            s = res[name]
            print(f"{name:<26}{s['objective']:>10.2f}{s['pnl_mean']:>10.2f}{s['pnl_std']:>9.2f}{s['final_inv_std']:>9.2f}")
        d = res["SARSA minus AS"]
        print(f"SARSA objective by training seed: {res['SARSA agent']['objective_by_seed']}")
        print(f"SARSA minus AS: {d['mean']:+.2f} (paired std error {d['std_error']:.2f}); "
              f"seeds range {d['worst_seed']:+.2f} to {d['best_seed']:+.2f}")
        print(f"share of the AS-to-optimal gap closed: {res['share of AS-to-optimal gap closed by SARSA']:.0%}")

        # store policies for the quote plot (mid-session, time step 100)
        results[f"eta={eta}"]["_policies"] = {"dp": best, "sig_hat": sig_hat}

    plot(results, curves, tables)
    for v in results.values():
        v.pop("_policies")
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved results.json, learning_curves.png, quotes_vs_inventory.png, objective_comparison.png")


def plot(results, curves, tables):
    # 1) Learning curves
    fig, ax = plt.subplots(figsize=(7, 4))
    for eta, color in [(0.0, "tab:blue"), (0.3, "tab:red")]:
        h = np.array(curves[eta])
        x = np.arange(1, h.shape[1] + 1)
        ax.plot(x, h.mean(0), color=color, label=f"eta = {eta}: SARSA training return (mean of 5 seeds)")
        ax.fill_between(x, h.min(0), h.max(0), color=color, alpha=0.2)
        opt = results[f"eta={eta}"]["Optimal (DP)"]["objective"]
        ax.axhline(opt, color=color, ls="--", lw=1, label=f"eta = {eta}: optimal policy")
    ax.set_xlabel("training iteration (1,000 sessions each)")
    ax.set_ylabel("objective per session")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Learning from experience")
    plt.tight_layout(); plt.savefig("learning_curves.png", dpi=150); plt.close()

    # 2) Quotes vs inventory at mid-session
    i_mid = 100
    qs = np.arange(-6, 7)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, eta in zip(axes, [0.0, 0.3]):
        p = Params(eta=eta)
        pol = results[f"eta={eta}"]["_policies"]
        db_as, da_as = as_policy(p)(i_mid, qs)
        db_dp, da_dp = table_policy(p, pol["dp"])(i_mid, qs)
        ax.plot(qs, db_as, "g-", label="AS bid distance")
        ax.plot(qs, da_as, "r-", label="AS ask distance")
        ax.plot(qs, db_dp, "g--", label="optimal bid")
        ax.plot(qs, da_dp, "r--", label="optimal ask")
        db_rl, da_rl = table_policy(p, tables[eta][0], N_BUCKETS)(i_mid, qs)
        ax.plot(qs, db_rl, "go", ms=5, label="SARSA bid (seed 1)")
        ax.plot(qs, da_rl, "ro", ms=5, label="SARSA ask (seed 1)")
        ax.set_xlabel("inventory q"); ax.set_title(f"eta = {eta}, mid-session")
        ax.set_ylim(-0.1, 3.0)
    axes[0].set_ylabel("quote distance from mid")
    axes[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig("quotes_vs_inventory.png", dpi=150); plt.close()

    # 3) Objective comparison
    names = ["Symmetric", "Avellaneda-Stoikov", "SARSA agent", "Optimal (DP)"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, eta in zip(axes, [0.0, 0.3]):
        res = results[f"eta={eta}"]
        vals = [res[n]["objective"] for n in names]
        colors = ["gray", "tab:orange", "tab:blue", "black"]
        ax.scatter(range(len(names)), vals, s=60, c=colors, zorder=3)
        seeds = res["SARSA agent"]["objective_by_seed"]
        ax.scatter([2] * len(seeds), seeds, s=12, c="tab:blue", alpha=0.5, zorder=2)   # each training seed
        for x, v in enumerate(vals):
            ax.text(x + 0.12, v, f"{v:.1f}", va="center", fontsize=9)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=8)
        ax.set_xlim(-0.5, len(names) - 0.3)
        ax.grid(axis="y", alpha=0.3)
        ax.set_title(f"eta = {eta}" + (" (standard model)" if eta == 0 else " (adverse selection)"))
    axes[0].set_ylabel("objective per session (higher is better)")
    plt.tight_layout(); plt.savefig("objective_comparison.png", dpi=150); plt.close()


if __name__ == "__main__":
    main()
