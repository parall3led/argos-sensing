"""Furniture that the robot's floor plan lacks, and the repairs to the pilot."""
import inspect
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest

pytest.importorskip("mujoco")
from argos_sensing.spatial import options, particles, pilot as pilot_module, unmapped
from argos_sensing.spatial.building import (
    CONDITIONS, RADIUS, SHIFTS, SIZE, GRID, Building, Conditions, along, clearance, crowd, layout_for, strangers)
from argos_sensing.spatial.diagnose import MAPS
from argos_sensing.spatial.pilot import Pilot, Policy
from argos_sensing.spatial.recovery import RECOVERY, TEST as RECOVERY_TEST, TUNE
from argos_sensing.spatial.stress import TEST as STRESS_TEST, TRAIN, TUNE as STRESS_TUNE, rollout

FULL = unmapped.SYSTEMS["all three"]
CROWDED = replace(CONDITIONS["everything"], unmapped=12)


def packet(rolled=0., bump=False, person=None, blocked=False, results=()):
    return SimpleNamespace(rolled=rolled, turned=0., bump=bump, person=person, blocked=blocked, results=results)


def pilot_at(place, heading=0., policy=FULL, seed=3):
    """A pilot that is sure it stands at `place`."""
    pilot = Pilot(layout_for(seed), heading, policy)
    pilot.tracker.x[:3] = [*place, heading]
    if pilot.particles:
        pilot.particles = particles.Particles(pilot.map, pilot.tracker.x, pilot.tracker.p)
    return pilot


def open_floor(seed=3, room=.9):
    """The clearest spot in a building."""
    plan = layout_for(seed)
    p = np.random.default_rng(0).uniform(1., SIZE-1., (4000, 2))
    best = p[np.argmax(clearance(p, plan.boxes))]
    assert clearance(best[None], plan.boxes)[0] > room
    return best


# ---------- the furniture ----------

@pytest.mark.parametrize("seed", range(8))
def test_there_is_always_a_way_past(seed):
    plan, (boxes, heights) = layout_for(seed), strangers(seed, 18)
    assert len(boxes) == len(heights) == 18
    for i, (x, y, w, h) in enumerate(boxes):
        others = np.vstack([plan.boxes, np.delete(boxes, i, 0)])
        gap = np.maximum(np.abs(others[:, :2]-[x, y]) - others[:, 2:] - [w, h], 0)
        assert np.linalg.norm(gap, axis=1).min() >= .7 > 2*RADIUS
    way = plan.around(boxes).path(plan.start)
    assert np.linalg.norm(way[-1]-plan.goal) < GRID
    assert clearance(way, np.vstack([plan.boxes, boxes])).min() >= RADIUS
    np.testing.assert_array_equal(boxes, strangers.__wrapped__(seed, 18)[0])


def test_the_robot_is_not_told_and_no_other_noise_moves():
    for module in (pilot_module, particles):
        assert "strangers" not in inspect.getsource(module)
    with_, without = Building(7, Conditions(unmapped=12)), Building(7)
    assert with_.layout is without.layout                     # the plan that the robot gets
    for name in ("lights", "grip", "gyro_bias", "gyro_noise", "wheel_noise", "range_noise", "luck", "reported"):
        np.testing.assert_array_equal(getattr(with_, name), getattr(without, name))
    a, b = [Pilot(w.layout, w.pose[2], FULL) for w in (with_, without)]
    assert a.decide() == b.decide()


def test_people_walk_round_the_furniture():
    boxes = strangers(5, 12)[0]
    for way, _, _, _ in crowd(5, 8, 12):
        assert clearance(np.array(way).T[1:-1], boxes).min() > .1


# ---------- the repairs ----------

def test_it_puts_an_unexplained_touch_on_its_own_map_and_goes_round():
    place = open_floor()
    pilot, plan = pilot_at(place), layout_for(3)
    before = plan.follow.copy()
    pilot.sense(packet(.2, bump=True))
    assert len(pilot.found) == 1 and pilot.reverse
    thing = np.array(pilot.found[0][:2])
    assert np.linalg.norm(thing-place) < .6
    way = pilot.way.path(place - [.6, 0.])
    assert np.linalg.norm(way-thing, axis=1).min() > RADIUS
    assert np.linalg.norm(way[-1]-plan.goal) < GRID
    # Every run on this map shares the floor plan, so it must not change.
    np.testing.assert_array_equal(plan.follow, before)
    assert pilot.map is plan


def test_it_leaves_its_map_alone_when_something_else_explains_the_touch():
    plan, place = layout_for(3), open_floor()
    person = pilot_at(place)
    person.sense(packet(.2, bump=True, person=(.45, 0.)))
    wall = pilot_at((.35, 2.2), np.pi)
    wall.sense(packet(.2, bump=True))
    door = plan.doors[plan.doors[:, 2] == 0][0]
    frame = pilot_at((door[0]-.5, door[1]), 0.)
    frame.sense(packet(.2, bump=True))
    assert not person.found and not wall.found and not frame.found
    off = pilot_at(place, policy=replace(FULL, mend=0.))
    off.sense(packet(.2, bump=True))
    assert not off.found and off.way is off.map


def test_it_forgets_what_it_added_when_it_turns_out_to_be_lost():
    place = open_floor()
    pilot = pilot_at(place)
    pilot.sense(packet(.2, bump=True))
    assert pilot.found
    pilot.tracker.x[:2] += 3.                                 # the filter wanders off, the guesses do not
    for _ in range(3):
        pilot.sense(packet())
    assert pilot.resets == 1 and not pilot.found and pilot.way is pilot.map


def test_a_bump_while_backing_up_is_behind():
    pilot = pilot_at(open_floor(), policy=replace(FULL, mend=0.))
    pilot.sense(packet(.2, bump=True))
    assert pilot.reverse == 3 and pilot.tries == 1
    pilot.sense(packet(-.09, bump=True))                      # still leaving what was in front
    assert pilot.reverse
    pilot.sense(packet(-.09, bump=True))                      # now something behind
    assert not pilot.reverse and pilot.tries == 1
    pilot.sense(packet(0., bump=True))                        # turning on the spot, still touching it
    pilot.sense(packet(.2, bump=True))                        # pulling away from it
    assert not pilot.reverse and pilot.tries == 1
    pilot.sense(packet(.2, bump=True))                        # a new one, in front
    assert pilot.reverse and pilot.tries == 2


def test_it_no_longer_backs_into_a_wall_until_time_runs_out():
    def longest(policy):
        spell = [0, 0]
        def record(world, pilot, action, packet, used):
            spell[0] = spell[0]+1 if packet.bump and action[0] < 0 else 0
            spell[1] = max(spell)
        rollout(84, "everything", policy, record)
        return spell[1]
    assert longest(unmapped.RECOVERED) > 200
    assert longest(unmapped.SINGLE["backing up"]) < 12


def test_it_looks_again_at_the_goal_but_not_for_ever():
    plan = layout_for(3)
    pilot = pilot_at(plan.goal)
    pilot.particles.s[::2, :2] += 2.                          # half of the guesses are elsewhere
    sure = pilot_at(plan.goal)
    sure.decide()
    assert sure.done and not sure.checks
    for _ in range(200):
        captured = pilot.decide()[3]
        if pilot.done:
            break
        pilot.sense(packet(results=[(pilot.t, [])] if captured else ()))      # nothing in view
    assert pilot.done and 1 <= pilot.checks <= 3 and pilot.left < sure.left


def test_settings_that_need_the_particle_filter_say_so():
    for change in (dict(mend=.1), dict(confirm=.9), dict(look=True)):
        with pytest.raises(ValueError, match="walls=True"):
            Policy(**change)
    assert not Policy().rear and not Policy().confirm and not Policy().mend


def test_map_repair_rescues_a_run_that_recovery_cannot():
    stuck = rollout(2, replace(CONDITIONS["clean"], unmapped=12), unmapped.RECOVERED)
    fixed = rollout(2, replace(CONDITIONS["clean"], unmapped=12), FULL)
    assert not stuck["arrived"] and fixed["arrived"]
    assert fixed == rollout(2, replace(CONDITIONS["clean"], unmapped=12), FULL)


def test_held_out_maps_are_fresh():
    used = [TRAIN, MAPS, TUNE, STRESS_TUNE, STRESS_TEST, RECOVERY_TEST]
    assert not set(unmapped.TEST) & set().union(*map(set, used))


# ---------- shortcuts that must not change a result ----------

def test_walking_routes_match_interpolation():
    way, length, _, _ = crowd(5, 8)[0]
    for s in [0., *np.random.default_rng(1).uniform(0, length[-1], 200), *length[1:5], length[-1]]:
        assert along(s, way, length) == [np.interp(s, length, c) for c in way]


def test_stored_stretches_of_route_match_a_fresh_walk():
    plan = layout_for(9)
    for p in np.random.default_rng(2).uniform(.3, SIZE-.3, (60, 2)):
        points, door, gap = plan.ahead(p)
        np.testing.assert_array_equal(points, plan.path(p)[:11])
        away = np.linalg.norm(points[:, None]-plan.doors[None, :, :2], axis=-1).min(0)
        assert door == np.argmin(away) and gap == away.min()
    assert len(SHIFTS) == 8


def test_the_results_folder_exists_before_anything_runs(tmp_path):
    args = options.parser("What it does.", "unused").parse_args(["--out", str(tmp_path/"new"/"folder")])
    assert args.out.is_dir() and args.workers >= 1
