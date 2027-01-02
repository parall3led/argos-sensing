"""The two interactive windows, driven without a display."""
from unittest.mock import MagicMock
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backend_bases import KeyEvent
import numpy as np
import pytest


def press(fig, key):
    fig.canvas.callbacks.process("key_press_event", KeyEvent("key_press_event", fig.canvas, key))


def test_viewer_keys_drive_the_robot_and_nothing_else():
    pytest.importorskip("mujoco")
    from argos_sensing.spatial.viewer import Viewer
    viewer, toolbar = Viewer(100), MagicMock()
    viewer.fig.canvas.manager.toolbar = viewer.fig.canvas.toolbar = toolbar
    press(viewer.fig, "w")
    x = viewer.room.data.qpos[0]
    press(viewer.fig, "s")
    assert viewer.room.data.qpos[0] < x and not toolbar.save_figure.called
    press(viewer.fig, " ")
    assert viewer.room.left == 13
    press(viewer.fig, "n")
    assert viewer.seed == 101 and viewer.room.t == 0
    press(viewer.fig, "q")
    assert not plt.fignum_exists(viewer.fig.number)


def test_tuner_keeps_counting_after_a_reset(monkeypatch):
    from argos_sensing import gui
    worlds, make = [], gui._make_world
    monkeypatch.setattr(gui, "_make_world", lambda *a, **k: worlds.append(make(*a, **k)) or worlds[-1])
    monkeypatch.setattr(plt, "show", lambda: None)
    gui.run_gui(seed=0)
    fig = plt.gcf()
    fig._sensing_anim._draw_was_started = True
    press(fig, "r")
    assert len(worlds) == 2 and worlds[1][0].event_sink is not None
    for i in range(200):
        fig._sensing_anim._func(i)
    rate = next(a for a in fig.axes if "Rolling" in a.get_title())
    assert len(rate.lines[0].get_xdata()) >= 1
    assert np.isfinite(rate.lines[0].get_ydata()).all()
    plt.close(fig)
