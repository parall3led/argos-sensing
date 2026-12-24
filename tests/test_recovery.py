import inspect
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest

pytest.importorskip("mujoco")
from argos_sensing.spatial import particles as module
from argos_sensing.spatial.building import BUDGET, CONDITIONS, RADIUS, Building, clearance, layout_for
from argos_sensing.spatial.particles import Particles, clearance_map
from argos_sensing.spatial.pilot import Pilot, Policy
from argos_sensing.spatial.recovery import BEFORE, RECOVERY, TEST, TUNE
from argos_sensing.spatial.stress import TEST as STRESS_TEST, TRAIN, rollout


def packet(rolled=0., turned=0., bump=False, person=None):
    return SimpleNamespace(rolled=rolled, turned=turned, bump=bump, person=person)


def cloud(x, spread=(.4, .4, .02, .001, .01), seed=3):
    return Particles(layout_for(seed), np.array([*x, 0., 0.]), np.diag(spread)**2)


def test_clearance_map_matches_the_exact_distance():
    plan, grid = layout_for(3), clearance_map(layout_for(3))
    rng = np.random.default_rng(0)
    p = rng.uniform(.1, [19.9, 13.4], (400, 2))
    looked_up = grid[tuple((p/.05).astype(int).T)]
    assert np.abs(looked_up - clearance(p, plan.boxes)).max() < .04


def test_driving_freely_rules_out_the_far_side_of_a_wall():
    plan = layout_for(3)
    door = next(d for d in plan.doors if d[2] == 0)      # crossed along x
    guesses = cloud((door[0]-.6, door[1], 0.), (.05, .5, .01, .001, .01))
    before = np.std(guesses.s[:, 1])
    for _ in range(6):
        guesses.move(packet(rolled=.2), 0.)
    # Only guesses lined up with the opening could have come this far.
    x, _, share = guesses.best()
    assert x[0] > door[0] and abs(x[1]-door[1]) < .3 and share > .8
    assert np.std(guesses.s[:, 1]) < .5*before


def test_a_bump_puts_the_robot_next_to_something():
    guesses = cloud((1.4, 2.2, np.pi))
    near = lambda: float(guesses.w @ (guesses.gap < RADIUS+.12))
    before = near()
    for _ in range(3):
        guesses.move(packet(rolled=.2, bump=True), 0.)
    assert before < .2 and near() > .5
    # A person close by explains the bump, so it says nothing about walls.
    other = cloud((1.4, 2.2, np.pi))
    other.move(packet(rolled=.2, bump=True, person=(.45, 0.)), 0.)
    assert np.allclose(other.w, other.w[0])


def test_one_wrong_match_does_not_move_it_but_two_sightings_that_agree_do():
    plan = layout_for(3)
    i, j = 0, int(np.argmax(np.linalg.norm(plan.beacons[:, :2]-plan.beacons[0, :2], axis=1) > 2.))
    start = plan.beacons[i, :2] + (np.array([10., 6.75])-plan.beacons[i, :2])*.3

    def sighting(k, place):
        d = plan.beacons[k, :2]-place
        return k, float(np.hypot(*d)), float(np.arctan2(d[1], d[0]))
    guesses = cloud((*start, 0.), (.05, .05, .01, .001, .01))
    guesses.move(packet(), 0.)
    true = sighting(i, start)
    guesses.see(0, [(j, true[1], true[2])], plan.beacons)
    assert np.linalg.norm(guesses.best()[0][:2]-start) < .2
    moved = start + [1.2, .4]
    for _ in range(3):
        guesses.move(packet(), 0.)
        guesses.see(guesses.t-1, [sighting(i, moved), sighting(j, moved)], plan.beacons)
    assert np.linalg.norm(guesses.best()[0][:2]-moved) < .2


def test_late_sightings_apply_to_the_pose_at_capture():
    plan = layout_for(3)
    start = plan.start
    d = plan.beacons[:, :2]-start
    k = int(np.argmin(np.hypot(*d.T)))
    guesses = cloud((*start, 0.), (.3, .3, .01, .001, .01))
    guesses.move(packet(), 0.)
    for _ in range(4):
        guesses.move(packet(rolled=.1), 0.)
    guesses.see(0, [(k, float(np.hypot(*d[k])), float(np.arctan2(d[k, 1], d[k, 0])))], plan.beacons)
    assert np.linalg.norm(guesses.best()[0][:2]-(start+[.4, 0.])) < .15


def test_most_likely_place_is_never_the_middle_of_two():
    guesses = cloud((5., 5., 0.))
    guesses.s[:, :2] = [5., 5.]
    guesses.s[::3, 1] = 6.2
    x, _, share = guesses.best()
    assert abs(x[1]-5.) < .1 and share == pytest.approx(2/3, abs=.01)


def test_recovery_sees_packets_only_and_is_off_by_default():
    source = inspect.getsource(module)
    for name in ("Building", "world", ".lights", ".grip", ".pose", "qpos"):
        assert name not in source
    assert not Policy().walls and not Policy().feel and not Policy().look and not Policy().reserve
    world = Building(4, CONDITIONS["everything"])
    pilot = Pilot(world.layout, world.pose[2], replace(BEFORE, **RECOVERY))
    for _ in range(30):
        pilot.sense(world.step(*pilot.decide()))
        assert pilot.left == world.left and pilot.pan == pytest.approx(world.pan)


def test_saved_captures_are_only_spent_on_looking_around():
    world = Building(6, CONDITIONS["clean"])
    pilot = Pilot(world.layout, world.pose[2], Policy("fixed", 1, walls=True, reserve=6, pause=None))
    for _ in range(40):
        pilot.sense(world.step(*pilot.decide()))
    assert world.left == 6 == pilot.left
    pilot.policy = replace(pilot.policy, look=True)
    pilot.tries = 3
    for _ in range(40):
        pilot.sense(world.step(*pilot.decide()))
    assert pilot.looks >= 1 and world.left == pilot.left < 6


def test_recovery_rescues_a_run_that_was_stuck():
    lost = rollout(26, "everything", BEFORE)
    found = rollout(26, "everything", replace(BEFORE, **RECOVERY))
    assert not lost["arrived"] and found["arrived"]
    assert found["bumps"] < lost["bumps"] and found["captures"] <= BUDGET
    assert found == rollout(26, "everything", replace(BEFORE, **RECOVERY))


def test_final_maps_are_separate_from_every_other_set():
    used = set(TRAIN) | set(TUNE) | set(STRESS_TEST)
    assert not used & set(TEST) and not set(TUNE) & set(TRAIN)
