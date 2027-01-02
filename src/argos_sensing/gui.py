"""Interactive matplotlib tuner for the sensing env.

Opens a window showing:
  - Live world view (true agent, belief, landmarks, goal, 2-sigma ellipse,
    last reading).
  - Rolling success-rate + sensing-rate plot over the last 400 episodes.
  - Sliders for the knobs that matter: sensor noise, bias probability,
    drop probability, sense budget.
  - Policy picker: fixed-rate / uncertainty-threshold (live-settable k and
    threshold via sliders).
  - Pause / Resume / Reset buttons. Keyboard: `space` pause, `r` reset.

No extra deps beyond numpy + matplotlib. Needs an interactive backend
(TkAgg / MacOSX / Qt5Agg). On macOS defaults to TkAgg; on headless Agg we
skip with a message instead of crashing.
"""
from __future__ import annotations

import argparse
import numpy as np
import matplotlib

if matplotlib.get_backend().lower() == "agg":
    for backend in ("TkAgg", "MacOSX", "Qt5Agg"):
        try:
            matplotlib.use(backend, force=True)
            break
        except Exception:
            continue

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons
from matplotlib.patches import Ellipse

from .env import BatchedNavEnv, EnvConfig
from .belief import EKFBelief, BeliefConfig
from .policies import (
    FixedRateAgent, FixedRateConfig,
    UncertaintyThresholdAgent, UncertaintyThresholdConfig,
)


def _make_world(seed: int, overrides: dict | None = None) -> tuple[BatchedNavEnv, EKFBelief]:
    o = overrides or {}
    cfg = EnvConfig(
        odom_noise_std=o.get("odom_noise_std", 0.35),
        landmark_noise_std=o.get("landmark_noise_std", 0.50),
        bias_prob=o.get("bias_prob", 0.10),
        drop_prob=o.get("drop_prob", 0.05),
        sense_budget=int(o.get("sense_budget", 20)),
    )
    rng = np.random.default_rng(seed)
    env = BatchedNavEnv(cfg, batch_size=1, rng=rng)
    belief = EKFBelief(1, BeliefConfig(process_std=cfg.odom_noise_std,
                                        obs_std=cfg.landmark_noise_std))
    belief.mu[:] = env.agent
    return env, belief


def run_gui(seed: int = 0, steps_per_frame: int = 1) -> None:
    state = {"seed": seed, "running": True, "policy": "fixed_rate"}
    env, belief = _make_world(seed)
    state["env"] = env
    state["belief"] = belief
    state["fixed"] = FixedRateAgent(1, FixedRateConfig(period=4))
    state["unc"] = UncertaintyThresholdAgent(1, UncertaintyThresholdConfig(trace_threshold=1.5))

    fig = plt.figure(figsize=(11, 7))
    if hasattr(fig.canvas, "manager") and fig.canvas.manager:
        try:
            fig.canvas.manager.set_window_title("Argos Sensing — tuner")
        except Exception:
            pass

    # Main world axis.
    ax_world = fig.add_axes((0.04, 0.32, 0.50, 0.63))
    ax_world.set_facecolor("#0e1512")
    ax_world.set_aspect("equal", adjustable="box")
    ax_world.set_xlim(0, env.cfg.arena_size)
    ax_world.set_ylim(0, env.cfg.arena_size)
    ax_world.set_xticks([])
    ax_world.set_yticks([])
    goal_point = ax_world.scatter([], [], s=200, marker="o", c="#2b7a0b",
                                   edgecolors="white", linewidths=1.2, zorder=3)
    lm_scat = ax_world.scatter([], [], s=70, marker="s", c="#bfbfbf", alpha=0.8,
                                zorder=1)
    (true_line,) = ax_world.plot([], [], color="#ffd166", linewidth=2.0, zorder=2)
    (belief_line,) = ax_world.plot([], [], color="#4ea2ff", linewidth=1.2,
                                     linestyle="--", zorder=2)
    agent_marker = ax_world.scatter([], [], s=90, c="#ffd166",
                                     edgecolors="white", linewidths=1.0, zorder=4)
    belief_marker = ax_world.scatter([], [], s=60, c="#4ea2ff", marker="+", zorder=4)
    sense_marker = ax_world.scatter([], [], s=140, c="#ff6b6b", marker="*",
                                     edgecolors="white", linewidths=0.8, zorder=5)
    ellipse = Ellipse(xy=(0, 0), width=1.0, height=1.0, edgecolor="#4ea2ff",
                      facecolor="none", linewidth=1.0, alpha=0.6)
    ax_world.add_patch(ellipse)

    # Stats + rolling plot.
    ax_stats = fig.add_axes((0.58, 0.60, 0.38, 0.35))
    ax_stats.set_axis_off()
    stats_text = ax_stats.text(0.0, 1.0, "", ha="left", va="top", family="monospace",
                                fontsize=10)

    ax_rate = fig.add_axes((0.58, 0.33, 0.38, 0.22))
    (succ_line,) = ax_rate.plot([], [], color="#2b7a0b", label="success")
    (sense_line,) = ax_rate.plot([], [], color="#d95f02", label="sensing rate")
    ax_rate.set_title("Rolling (last 400 episodes)", fontsize=9)
    ax_rate.set_xticks([])
    ax_rate.set_ylim(0, 1.05)
    ax_rate.grid(alpha=0.3)
    ax_rate.legend(fontsize=8, loc="upper left")

    # Sliders.
    def add_slider(y, label, lo, hi, init, step=None):
        ax = fig.add_axes((0.08, y, 0.42, 0.025))
        return Slider(ax, label, lo, hi, valinit=init, valstep=step)

    s_odom = add_slider(0.24, "odom noise", 0.0, 1.5, env.cfg.odom_noise_std)
    s_lm = add_slider(0.20, "sensor noise", 0.0, 2.0, env.cfg.landmark_noise_std)
    s_bias = add_slider(0.16, "bias prob", 0.0, 0.5, env.cfg.bias_prob)
    s_drop = add_slider(0.12, "drop prob", 0.0, 0.5, env.cfg.drop_prob)
    s_budget = add_slider(0.08, "sense budget", 0.0, 60.0, env.cfg.sense_budget, step=1.0)
    s_thr = add_slider(0.04, "unc threshold", 0.1, 5.0, 1.5)

    # Policy radio.
    ax_radio = fig.add_axes((0.56, 0.08, 0.12, 0.20))
    radio = RadioButtons(ax_radio, ("fixed_rate", "unc_threshold"), active=0)

    # Buttons.
    ax_pause = fig.add_axes((0.72, 0.16, 0.10, 0.05))
    btn_pause = Button(ax_pause, "Pause")
    ax_reset = fig.add_axes((0.84, 0.16, 0.10, 0.05))
    btn_reset = Button(ax_reset, "Reset")

    succ_hist: list[int] = []
    sense_hist: list[int] = []
    true_path: list[tuple[float, float]] = []
    belief_path: list[tuple[float, float]] = []

    def apply_sliders():
        env = state["env"]
        env.cfg.odom_noise_std = float(s_odom.val)
        env.cfg.landmark_noise_std = float(s_lm.val)
        env.cfg.bias_prob = float(s_bias.val)
        env.cfg.drop_prob = float(s_drop.val)
        new_budget = int(s_budget.val)
        # A new budget applies to the episode in progress, less what it has spent.
        if new_budget != env.cfg.sense_budget:
            spent = env.cfg.sense_budget - env.sense_remaining
            env.cfg.sense_budget = new_budget
            env.sense_remaining[:] = np.maximum(new_budget - spent, 0)
        state["unc"].cfg.trace_threshold = float(s_thr.val)

    def chosen_policy():
        if state["policy"] == "fixed_rate":
            return state["fixed"]
        return state["unc"]

    def on_pause(_evt):
        state["running"] = not state["running"]
        btn_pause.label.set_text("Resume" if not state["running"] else "Pause")

    def on_reset(_evt):
        state["seed"] += 1
        env2, bel2 = _make_world(state["seed"], {
            "odom_noise_std": float(s_odom.val),
            "landmark_noise_std": float(s_lm.val),
            "bias_prob": float(s_bias.val),
            "drop_prob": float(s_drop.val),
            "sense_budget": int(s_budget.val),
        })
        env2.event_sink = sink       # or the rolling plot stops here
        state["env"] = env2
        state["belief"] = bel2
        state["fixed"] = FixedRateAgent(1, FixedRateConfig(period=4))
        state["unc"] = UncertaintyThresholdAgent(
            1, UncertaintyThresholdConfig(trace_threshold=float(s_thr.val))
        )
        succ_hist.clear(); sense_hist.clear()
        true_path.clear(); belief_path.clear()

    def on_radio(label):
        state["policy"] = "fixed_rate" if label == "fixed_rate" else "unc_threshold"

    btn_pause.on_clicked(on_pause)
    btn_reset.on_clicked(on_reset)
    radio.on_clicked(on_radio)

    def on_key(evt):
        if evt.key == " ":
            on_pause(evt)
        elif evt.key == "r":
            on_reset(evt)

    fig.canvas.mpl_connect("key_press_event", on_key)

    # Build an in-memory sink so we can update rolling plots.
    def sink(step, kind, **kw):
        if kind == "episode_end":
            succ_hist.append(1 if kw["success"] else 0)
            sense_hist.append(int(kw["senses_used"]))
            if len(succ_hist) > 400:
                succ_hist.pop(0); sense_hist.pop(0)

    state["env"].event_sink = sink

    def frame(_i):
        if state["running"]:
            apply_sliders()
            for _ in range(steps_per_frame):
                env = state["env"]
                belief = state["belief"]
                # Build obs dict for the policy.
                obs = {
                    "features": None,  # not used by baseline policies
                    "belief_mu": belief.mu,
                    "belief_cov_trace": belief.trace(),
                    "goal": env.goal,
                    "sense_remaining": env.sense_remaining,
                }
                motion, sense = chosen_policy().act(obs)
                prev_ep = env.episode_id.copy()
                env.step(motion, sense)
                finished = env.episode_id != prev_ep
                belief.predict(env.last_odom, process_std=env.noise_profile[:, 0])
                if env.sensed_this_step.any():
                    lm_pos = env.landmarks[np.arange(env.B), env.reading_landmark]
                    belief.update_from_reading(
                        env.sensed_this_step, lm_pos, env.reading,
                        obs_std=env.noise_profile[:, 1],
                    )
                if finished.any():
                    idx = np.where(finished)[0]
                    belief.reset(idx, mu_init=env.agent[idx])
                    chosen_policy().reset(idx)
                    true_path.clear(); belief_path.clear()
                true_path.append((float(env.agent[0, 1]), float(env.agent[0, 0])))
                belief_path.append((float(belief.mu[0, 1]), float(belief.mu[0, 0])))

        env = state["env"]
        belief = state["belief"]
        lm = env.landmarks[0]
        lm_scat.set_offsets(np.column_stack([lm[:, 1], lm[:, 0]]))
        goal_point.set_offsets(np.array([[env.goal[0, 1], env.goal[0, 0]]]))
        if true_path:
            tp = np.array(true_path)
            true_line.set_data(tp[:, 0], tp[:, 1])
            bp = np.array(belief_path)
            belief_line.set_data(bp[:, 0], bp[:, 1])
        agent_marker.set_offsets(np.array([[env.agent[0, 1], env.agent[0, 0]]]))
        belief_marker.set_offsets(np.array([[belief.mu[0, 1], belief.mu[0, 0]]]))
        if env.sensed_this_step[0]:
            sense_marker.set_offsets((env.agent[:1] + env.reading[:1])[:, ::-1])
        else:
            sense_marker.set_offsets(np.empty((0, 2)))
        # Belief ellipse.
        cov = belief.cov[0]
        vals, vecs = np.linalg.eigh(cov + np.eye(2) * 1e-6)
        vals = np.maximum(vals, 1e-6)
        angle = float(np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0])))
        ellipse.set_center((belief.mu[0, 1], belief.mu[0, 0]))
        ellipse.set_width(2 * 2 * np.sqrt(vals[0]))
        ellipse.set_height(2 * 2 * np.sqrt(vals[1]))
        ellipse.set_angle(angle)
        ax_world.set_xlim(0, env.cfg.arena_size)
        ax_world.set_ylim(0, env.cfg.arena_size)

        # Rolling plot.
        if succ_hist:
            xs = np.arange(len(succ_hist))
            succ_line.set_data(xs, np.cumsum(succ_hist) / np.maximum(1, xs + 1))
            sense_norm = np.cumsum(sense_hist) / np.maximum(1, (xs + 1) * env.cfg.sense_budget)
            sense_line.set_data(xs, sense_norm)
            ax_rate.set_xlim(0, max(10, len(succ_hist)))
        stats_text.set_text(
            f"policy        {state['policy']}\n"
            f"step          {env._global_step}\n"
            f"true dist     {float(np.linalg.norm(env.agent[0] - env.goal[0])):.2f}\n"
            f"belief err    {float(np.linalg.norm(belief.mu[0] - env.agent[0])):.2f}\n"
            f"belief trace  {float(belief.trace()[0]):.2f}\n"
            f"sense remain  {int(env.sense_remaining[0])} / {env.cfg.sense_budget}\n"
            f"last reward   {float(env.last_reward[0]):+.2f}\n"
            f"ep return     {float(env.episode_return[0]):+.2f}\n"
            f"\n"
            f"odom noise    {env.cfg.odom_noise_std:.2f}\n"
            f"sensor noise  {env.cfg.landmark_noise_std:.2f}\n"
            f"bias prob     {env.cfg.bias_prob:.2f}\n"
            f"drop prob     {env.cfg.drop_prob:.2f}\n"
            f"\n"
            f"[space] pause/resume   [r] reset"
        )
        return (true_line, belief_line, agent_marker, belief_marker,
                sense_marker, ellipse, lm_scat, goal_point, stats_text,
                succ_line, sense_line)

    from matplotlib.animation import FuncAnimation
    anim = FuncAnimation(fig, frame, interval=40, blit=False, cache_frame_data=False)
    fig._sensing_anim = anim  # keep alive
    plt.show()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps-per-frame", type=int, default=1)
    args = p.parse_args()
    run_gui(seed=args.seed, steps_per_frame=args.steps_per_frame)


if __name__ == "__main__":
    main()
