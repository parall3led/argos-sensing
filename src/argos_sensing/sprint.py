"""Reproduce the matched REINFORCE and covariance experiments."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .belief import EKFBelief
from .env import BatchedNavEnv, EnvConfig
from .train import _build_obs, _make_policy


def rollout(policy, seed, mode, *, training, events=None):
    batch = 64 if training else 256
    env = BatchedNavEnv(EnvConfig(), batch, np.random.default_rng(seed))
    if not training:
        env.noise_profile[:] = (.2, .3, 1.)
    belief = EKFBelief(batch)
    belief.mu[:] = env.agent
    completed = []

    def sink(step, kind, **event):
        if training or event["episode"] == 1:
            completed.append((event["success"], event["senses_used"], event["episode_return"]))
            if events:
                events.write(json.dumps(dict(step=step, kind=kind, **event)) + "\n")

    env.event_sink = sink
    counts = np.zeros(4, int)
    for step in range(1, (6000 if training else env.cfg.max_steps) + 1):
        obs = _build_obs(env, belief, mode)
        motion, sense = policy.act(obs)
        before = env.episode_id.copy()
        reward = env.step(motion, sense)
        finished = before != env.episode_id
        belief.predict(env.last_odom, process_std=env.noise_profile[:, 0])
        if env.sensed_this_step.any():
            lm = env.landmarks[np.arange(batch), env.reading_landmark]
            belief.update_from_reading(env.sensed_this_step, lm, env.reading,
                                       obs_std=env.noise_profile[:, 1])
        if finished.any():
            idx = np.flatnonzero(finished)
            belief.reset(idx, mu_init=env.agent[idx])
            policy.reset(idx)
        if training:
            obs["finished"] = finished
            policy.observe(obs, motion, sense, reward)
            counts += np.bincount(motion, minlength=4)
            if step % 200:
                continue
        elif step < env.cfg.max_steps:
            continue
        elif len(completed) != batch:
            raise RuntimeError("incomplete evaluation cohort")
        success, senses, score = np.mean(completed, axis=0)
        row = dict(step=step, episodes=len(completed), success=success,
                   senses=senses, score=score)
        if training:
            row.update(gradient=policy.last_gradient, entropy=policy.last_entropy,
                       **dict(zip("NSEW", counts.tolist())))
        yield row
        completed.clear()
        counts.fill(0)


def save(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot(folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (folder / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    labels = list(dict.fromkeys(r["arm"] for r in rows))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    colors = ["#435486", "#d27526", "#009488", "#a34067"]
    for i, label in enumerate(labels):
        subset = [r for r in rows if r["arm"] == label]
        steps = sorted(set(int(r["step"]) for r in subset))

        def series(key):
            return np.array([float(r[key]) for r in subset]).reshape(-1, len(steps))

        for ax, key, title in zip(axes.flat, ("success", "gradient", "entropy"),
                                  ("Training success", "Motion gradient norm", "Motion entropy (nats)")):
            values = series(key)
            ax.plot(steps, values.mean(0), label=label, color=colors[i],
                    linestyle="--" if i % 2 else "-")
            ax.fill_between(steps, values.min(0), values.max(0), alpha=.09, color=colors[i])
            ax.set(title=title, xlabel="Training step")
        freq = np.array([series(k)[:, -1].sum() for k in "NSEW"])
        width = .8 / len(labels)
        axes[1, 1].bar(np.arange(4) + (i - (len(labels)-1)/2)*width,
                       freq / freq.sum(), width, color=colors[i])
    axes[1, 1].set_xticks(range(4), list("NSEW"))
    axes[1, 1].set_title("Motion share in final 200 steps")
    axes[0, 0].legend(fontsize=8, loc="lower right")
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.18)
        ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle("Three training seeds  •  mean and range")
    fig.savefig(folder / "curves.png", dpi=150)
    plt.close(fig)


def run(root, name):
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    metrics, evaluation = [], []
    arms = ([(lr, h, "legacy") for lr in (.002, 3.) for h in (.01, 0.)]
            if name == "reinforce_fix" else
            [(3., 0., m) for m in ("legacy", "masked", "logdet")])
    with (folder / "events.jsonl").open("w") as events:
        for seed in range(3):
            for lr, entropy, mode in arms:
                label = f"lr={lr} H={entropy}" if name == "reinforce_fix" else mode
                agent = _make_policy("reinforce", 64, seed + 11)
                agent.cfg.lr_motion = lr
                agent.cfg.entropy_bonus = entropy
                # Group episode records by arm and seed in the stream.
                events.write(json.dumps(dict(arm=label, seed=seed, kind="start")) + "\n")
                for row in rollout(agent, seed, mode, training=True, events=events):
                    metrics.append(dict(arm=label, seed=seed, **row))
                agent.rng = np.random.default_rng(53 + seed)
                result = next(rollout(agent, 42 + seed, mode, training=False))
                evaluation.append(dict(arm=label, seed=seed, **result))
                print(evaluation[-1], flush=True)
            for baseline in ("fixed_rate", "uncertainty_threshold"):
                agent = _make_policy(baseline, 256, seed + 53)
                result = next(rollout(agent, 42 + seed, "legacy", training=False))
                evaluation.append(dict(arm=baseline, seed=seed, **result))
    save(folder / "metrics.csv", metrics)
    save(folder / "eval.csv", evaluation)
    plot(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/runs"))
    args = parser.parse_args()
    for name in ("reinforce_fix", "belief_inputs"):
        run(args.out, name)
