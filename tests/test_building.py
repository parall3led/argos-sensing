import inspect
import numpy as np
import pytest

mj = pytest.importorskip("mujoco")
from argos_sensing.spatial import pilot as pilot_module
from argos_sensing.spatial.building import (
    BEACON, BUDGET, CELL, CONDITIONS, COLS, GRID, LIMIT, RADIUS, ROWS, SIZE,
    Building, Conditions, Layout, clearance, detect_chance, range_std, room_of)
from argos_sensing.spatial.pilot import Pilot, Policy
from argos_sensing.spatial.stress import rollout
from argos_sensing.spatial.tracker import Tracker, Trust, sighting, wrap


# ---------- floor plans ----------

@pytest.mark.parametrize("seed", range(12))
def test_every_room_is_reachable_and_the_route_keeps_clear(seed):
    plan = Layout(seed)
    centres = (np.array([(c, r) for r in range(ROWS) for c in range(COLS)])+.5)*CELL
    for centre in centres:
        way = plan.path(centre)
        assert np.linalg.norm(way[-1]-plan.goal) < GRID
        # No step of a route from open floor passes within a robot radius of a wall.
        assert clearance(way, plan.boxes).min() >= RADIUS
    assert len(set(map(int, room_of(np.array([plan.start, plan.goal]))))) == 2
    assert clearance(plan.beacons[:, :2], plan.boxes[plan.tall]).min() > BEACON


def test_layout_is_fixed_by_its_seed():
    a, b = Layout(5), Layout(5)
    np.testing.assert_array_equal(a.boxes, b.boxes)
    np.testing.assert_array_equal(a.beacons, b.beacons)
    assert len(Layout(6).beacons) != len(a.beacons) or not np.allclose(Layout(6).beacons, a.beacons)


def test_floor_plan_sight_lines_agree_with_the_physics_rays():
    rng = np.random.default_rng(0)
    checked = 0
    for seed in range(4):
        world = Building(seed)
        plan, geom = world.layout, np.array([-1], np.int32)
        for _ in range(12):
            p = rng.uniform([.5, .5], SIZE-.5)
            if clearance(p[None], plan.boxes)[0] < .3:
                continue
            world.data.qpos[:2] = p
            mj.mj_forward(world.model, world.data)
            planned = plan.sees(p, plan.beacons)
            for i, b in enumerate(plan.beacons):
                d = b-world.eye
                mj.mj_ray(world.model, world.data, world.eye, d/np.linalg.norm(d), None, True, world.body, geom)
                # The plan is flat, so it may call a beacon above a cabinet hidden.
                if planned[i]:
                    assert geom[0] == world.first+i
                checked += 1
    assert checked > 200


# ---------- sensing ----------

def test_detection_gets_harder_with_blur_and_darkness():
    assert detect_chance(2., 0.) == pytest.approx(.97)
    assert detect_chance(2., 0., .12) < .4
    assert detect_chance(5., 2.8) < detect_chance(5., .5) < detect_chance(2., .5)+1e-9
    assert range_std(5.) == pytest.approx(.01 + 25*.1/(447*.095))


def test_noise_is_the_same_whatever_the_robot_does():
    a, b = Building(7, CONDITIONS["everything"]), Building(7, CONDITIONS["everything"])
    for _ in range(20):
        a.step(.5, 0, 0, False)
        b.step(0, 1., .3, True)
    for name in ("gyro_bias", "gyro_noise", "wheel_noise", "range_noise", "bearing_noise", "luck", "reported"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    # Switching a fault on leaves every other stream alone.
    clean = Building(7)
    np.testing.assert_array_equal(a.gyro_bias, clean.gyro_bias)
    np.testing.assert_array_equal(a.range_noise, clean.range_noise)
    assert (clean.reported == np.arange(len(clean.layout.beacons))).all() and (a.reported != clean.reported).any()


def test_wheels_turn_against_a_wall_but_the_robot_does_not():
    world = Building(3)
    world.data.qpos[:] = [1.2, 1.2, np.pi]
    mj.mj_forward(world.model, world.data)
    rolled, bumped = 0., False
    for _ in range(20):
        packet = world.step(.8, 0, 0, False)
        rolled += packet.rolled
        bumped |= packet.bump
    assert bumped and rolled > 3.5
    assert world.travel < 1.2 and world.data.qpos[0] > RADIUS


def test_late_results_arrive_late_and_captures_run_out():
    world = Building(2, Conditions(delay=4))
    arrivals = [world.step(0, 0, .2, t == 0).results for t in range(8)]
    assert [bool(r) for r in arrivals] == [False]*4 + [True] + [False]*3
    assert arrivals[4][0][0] == 0
    for _ in range(BUDGET+5):
        world.step(0, 0, 0, True)
    assert world.left == 0


def test_people_block_the_view_and_stop_the_robot():
    world = Building(1, Conditions(people=1))
    x, y, heading = world.pose
    world.data.mocap_pos[0] = [x+.7*np.cos(heading), y+.7*np.sin(heading), .85]
    assert world._proximity()[1]
    world.data.mocap_pos[0] = [x-.7*np.cos(heading), y-.7*np.sin(heading), .85]
    assert not world._proximity()[1]


# ---------- estimation ----------

def test_jacobian_matches_finite_differences():
    state, beacon = np.array([3., 2., .7, .01, .02]), np.array([6., 4.5, 1.2])
    _, h = sighting(state, beacon)
    for k in range(5):
        d = np.zeros(5)
        d[k] = 1e-6
        numeric = (sighting(state+d, beacon)[0]-sighting(state-d, beacon)[0])/2e-6
        np.testing.assert_allclose(h[:, k], numeric, atol=1e-6)


def driven(trust=Trust(), delay=0, bias=.02, steps=40):
    """Drive an arc past three beacons with a gyro bias. Captures every fourth
    decision and reports `delay` decisions late. Returns the tracker and the truth."""
    beacons = np.array([[4., 0., 1.], [0., 4., 1.], [4., 5., 1.]])
    pose, tracker, queue = np.array([0., 0., .2]), Tracker([0., 0.], .2, trust), []
    for t in range(steps):
        pose[2] += .02
        pose[:2] += .15*np.array([np.cos(pose[2]-.01), np.sin(pose[2]-.01)])
        tracker.predict(type("P", (), dict(rolled=.15, turned=.02+bias*.25, bump=False)), 0.)
        if t % 4 == 0:
            d = beacons[:, :2]-pose[:2]
            queue.append((t, [(i, np.hypot(*d[i]), wrap(np.arctan2(d[i, 1], d[i, 0])-pose[2])) for i in range(3)]))
        while queue and queue[0][0]+delay <= t:
            tracker.receive(*queue.pop(0), beacons)
    return tracker, pose


def test_filter_learns_the_gyro_bias():
    tracker, pose = driven()
    assert np.linalg.norm(tracker.x[:2]-pose[:2]) < .02
    assert tracker.x[3] == pytest.approx(.02, abs=.005)


def test_rewinding_makes_late_results_as_good_as_prompt_ones():
    late, pose = driven(delay=4)
    naive, _ = driven(trust=Trust(rewind=False), delay=4)
    error = lambda t: np.linalg.norm(t.x[:2]-pose[:2])
    assert error(late) < .03 and error(naive) > 5*error(late)
    # Every result before the last four decisions is in, so a filter that
    # waited for them differs from a prompt one only by the final capture.
    prompt, _ = driven()
    np.testing.assert_allclose(late.x[:3], prompt.x[:3], atol=.01)


def test_gate_drops_one_wrong_match_and_a_run_of_them_widens_the_estimate():
    beacons = np.array([[4., 0., 1.], [0., 4., 1.]])
    tracker = Tracker([0., 0.], 0.)
    tracker.predict(type("P", (), dict(rolled=0., turned=0., bump=False)), 0.)
    before = tracker.x.copy()
    assert tracker.receive(0, [(1, 4., 0.)], beacons) == [False]
    np.testing.assert_array_equal(tracker.x, before)
    # Now the robot really is 1 m from where it thinks: every sighting disagrees.
    for _ in range(12):
        tracker.predict(type("P", (), dict(rolled=0., turned=0., bump=False)), 0.)
        d = beacons[:, :2]-[1., 0.]
        tracker.receive(len(tracker.log)-1, [(i, np.hypot(*d[i]), np.arctan2(d[i, 1], d[i, 0])) for i in (0, 1)], beacons)
    assert tracker.doubts > 0 and tracker.sigma < 1
    assert np.linalg.norm(tracker.x[:2]-[1., 0.]) < .1


def test_a_filter_told_not_to_learn_never_does():
    # Self-doubt used to widen the wheel scale too, which let it learn again.
    learned = []
    def record(world, pilot, action, packet, used):
        learned.append((pilot.tracker.doubts, *pilot.tracker.x[3:]))
    for seed in (2000, 2001, 2002, 2003):
        rollout(seed, "slip", Policy("fixed", 12, trust=Trust(learn=False)), record)
    doubts, bias, scale = np.array(learned).T
    assert doubts.max() > 0 and not bias.any() and not scale.any()


# ---------- the pilot sees packets, never the building ----------

def test_pilot_has_no_route_to_the_truth():
    source = inspect.getsource(pilot_module)
    for name in ("Building", "world", ".lights", ".grip", ".pose", "qpos"):
        assert name not in source

    def decisions(tamper):
        world = Building(4, CONDITIONS["everything"])
        pilot = Pilot(world.layout, world.pose[2], Policy())
        for _ in range(12):
            pilot.sense(world.step(*pilot.decide()))
        if tamper:                      # change the truth without sensing it
            world.data.qpos[:] += 3
            world.lights[:] = 0
        assert not any(isinstance(v, Building) for v in vars(pilot).values())
        return pilot.decide()
    assert decisions(False) == decisions(True)


def test_pilot_and_building_agree_on_the_budget():
    world = Building(6, CONDITIONS["delay"])
    pilot = Pilot(world.layout, world.pose[2], Policy("always"))
    for _ in range(BUDGET+10):
        pilot.sense(world.step(*pilot.decide()))
        assert pilot.left == world.left and pilot.pan == pytest.approx(world.pan)
    assert world.left == 0


def test_rollouts_repeat_and_ablations_only_matter_under_their_fault():
    full = Policy("expected", 2.)
    a = rollout(1001, "clean", full)
    assert a == rollout(1001, "clean", full)
    assert a["arrived"] and a["rmse"] < .3 and a["steps"] < LIMIT
    # With no delay there is nothing to rewind.
    assert a == rollout(1001, "clean", Policy("expected", 2., trust=Trust(rewind=False)))
    lost = rollout(1001, "everything", Policy("never", pause=None))
    assert not lost["arrived"] and lost["captures"] == 0


def test_camera_sees_the_beacon_the_ray_hits():
    from argos_sensing.spatial.building_view import shoot
    world = Building(8)
    image, depth = shoot(world, 80, 48)
    assert depth.shape == (48, 80) and np.asarray(image).shape == (48, 80, 3)
    d = np.array([np.cos(world.heading), np.sin(world.heading), 0.])
    hit = mj.mj_ray(world.model, world.data, world.eye, d, None, True, world.body, np.array([-1], np.int32))
    assert depth[24, 40] == pytest.approx(hit)
