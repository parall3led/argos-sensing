"""The numbers on the pages are the numbers in `results/`.

Each test writes the table rows that the saved results support and looks for
them on the page. If a result changes, its page has to change with it.
"""
import csv
import json
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
MINUS = "\u2212"


def data(path):
    return json.loads((ROOT/"results"/path).read_text())


def page(name):
    return " ".join((ROOT/name).read_text().replace("**", "").split())


def signed(v, digits=0):
    text = f"{abs(v):.{digits}f}"
    return text if float(text) == 0 else ("+" if v > 0 else MINUS) + text


def percent(v):
    return f"{100*v:.0f}%"


def span(comparison, digits=0):
    return " to ".join(signed(100*v, digits) for v in comparison["paired_bootstrap95"])


def has(text, *rows):
    missing = [r for r in rows if " ".join(r.split()) not in text]
    assert not missing, "not on the page:\n" + "\n".join(missing)


# ---------- building ----------

def test_stress_page():
    stress, text = data("building/stress.json"), page("BUILDING.md")
    names = {"no gate": "Outlier gate", "no rewind": "Rewinding", "no bias learning": "Bias learning",
             "nearest-beacon aim": "Wall-aware aim"}
    faults = {"clean": "None", "mismatch": "Wrong matches", "delay": "Late results", "slip": "Slippery floors",
              "people": "People"}
    for ability, fault in (("no gate", "mismatch"), ("no rewind", "delay"), ("no bias learning", "clean"),
                           ("no bias learning", "slip"), ("nearest-beacon aim", "slip"), ("nearest-beacon aim", "people")):
        row = stress["ablations"][fault][ability]
        has(text, f"| {names[ability]} | {faults[fault]} | {percent(stress['ablations'][fault]['full']['arrived'])} → "
                  f"{percent(row['arrived'])} | {span(row['versus_full'])} points |")
    full = {c: 100*stress["ablations"][c]["full"]["arrived"] for c in stress["conditions"]}
    costs = sorted(full["clean"]-v for c, v in full.items() if c not in ("clean", "everything"))
    has(text, "cost the full system " + ", ".join(f"{c:.0f}" for c in costs[:-1]) + f" and {costs[-1]:.0f} points",
        f"Those add up to {sum(costs):.0f}. Together they cost {full['clean']-full['everything']:.0f}, "
        f"leaving {full['everything']:.0f}% arrivals")
    everything = stress["ablations"]["everything"]["full"]
    has(text, f"{everything['out_of_time']} ran out of time and {everything['mistaken']} stopped at the wrong place",
        f"{percent(stress['ablations']['slip']['full']['coverage'])} with slippery floors",
        f"{percent(stress['ablations']['clean']['no bias learning']['coverage'])} even with no faults")


def test_price_table():
    frames, text = data("building/price.json")["frames"], page("BUILDING.md")
    for key, name in (("clean", "No faults"), ("dark", "Dark rooms"), ("people", "People"),
                      ("slip", "Slippery floors"), ("everything", "All five at once")):
        has(text, f"| {name} | " + " | ".join(f"{frames[key][e]['motion']:.2f}" for e in "1248") + " |")


def test_recovery_page():
    recovery, text = data("building/recovery.json"), page("RECOVERY.md")
    parts = recovery["parts"]["everything"]
    count = lambda k: round(192*parts[k]["arrived"])
    has(text, f"| Before | {count('before')} of 192 | |",
        f"| Trying to one side only | {count('feel only')} | {signed(100*parts['feel only']['versus_before']['change'])} "
        f"points ({span(parts['feel only']['versus_before'])}) |",
        *[f"| {name} | {count(key)} | {signed(100*parts[key]['versus_before']['change'])} "
          f"({span(parts[key]['versus_before'])}) |"
          for key, name in (("walls only", "Walls as a sensor only"), ("walls and feel", "Both"))])
    titles = {"fixed": ("Fixed interval", "8 decisions"), "threshold": ("Uncertainty", "0.2 m"),
              "expected": ("Expected information", "4 nats"), "learned": ("Learned rule", "linear")}
    for key, (name, setting) in titles.items():
        row, tuned = recovery["schedules"][key], max(t["arrived"] for t in recovery["tuning"][key])
        of = " of 96" if key == "fixed" else ""
        of_test = " of 192" if key == "fixed" else ""
        has(text, f"| {name} | {setting} | {tuned}{of} | {192*row['arrived']:.0f}{of_test} ({percent(row['arrived'])}) | "
                  f"{row['captures']:.1f} |")
    watched = data("building/diagnosis.json")
    for key, name in (("arrived", "Arrived"), ("lost_then_arrived", "Of those, arrived anyway")):
        has(text, f"| {name} | {watched['before'][key]} | {watched['recovery'][key]} |")


def test_unmapped_page():
    cells, text = data("building/unmapped.json")["cells"], page("UNMAPPED.md").replace("*", "")
    count = lambda fault, pieces, key: round(192*cells[fault][pieces][key]["arrived"])
    for fault in ("clean", "everything"):
        for pieces in ("0", "6", "12", "18"):
            row = cells[fault][pieces]["all three"]
            name = pieces + (" pieces" if pieces == "0" else "")
            of = " of 192" if (fault, pieces) == ("clean", "0") else ""
            change = "0 points" if not row["versus_recovery"]["change"] else \
                f"{signed(100*row['versus_recovery']['change'])} ({span(row['versus_recovery'])})"
            has(text, f"| {name} | {count(fault, pieces, 'recovery')}{of} | {count(fault, pieces, 'all three')} | {change} |")
    twelve = cells["everything"]["12"]
    for key, name in (("map repair", "Map repair"), ("checking the goal", "Checking the goal"), ("backing up", "Backing up")):
        row = twelve[key]
        has(text, f"| {name} | {count('everything', '12', key)} | {signed(100*row['versus_recovery']['change'])} "
                  f"({span(row['versus_recovery'])}) |")
    for key, name in (("all three", "Expected information, 4 nats"), ("fixed 12, all three", "Fixed, every 12 decisions"),
                      ("uncertainty 0.2, all three", "Uncertainty, 0.2 m")):
        has(text, f"| {name} | {count('everything', '0', key)} | {count('everything', '12', key)} | "
                  f"{twelve[key]['captures']:.1f} |")
    pairs = list(zip(twelve["recovery"]["arrivals"], twelve["all three"]["arrivals"]))
    has(text, f"rescued {sum(b > a for a, b in pairs)} runs and lost {sum(b < a for a, b in pairs)}",
        f"{twelve['all three']['out_of_time']} out of time and {twelve['all three']['mistaken']} stopped in the wrong place")


def test_readme_numbers():
    text, stress, recovery = page("README.md"), data("building/stress.json"), data("building/recovery.json")
    everything = recovery["parts"]["everything"]
    cells = data("building/unmapped.json")["cells"]
    has(text, f"from {percent(everything['before']['arrived'])} to {percent(everything['walls and feel']['arrived'])} with every fault on",
        f"{percent(recovery['schedules']['expected']['arrived'])} of goals with {recovery['schedules']['expected']['captures']:.0f} "
        f"captures, against {percent(everything['walls and feel']['arrived'])} with {everything['walls and feel']['captures']:.0f}",
        f"from {percent(cells['everything']['12']['recovery']['arrived'])} to "
        f"{percent(cells['everything']['12']['all three']['arrived'])} with every fault on",
        f"from {percent(cells['clean']['12']['recovery']['arrived'])} to {percent(cells['clean']['12']['all three']['arrived'])}",
        f"leave it at {percent(stress['ablations']['everything']['full']['arrived'])}")


# ---------- three rooms ----------

def test_three_room_page():
    text, spatial, gaze = page("SPATIAL.md"), data("spatial/experiment.json")["summary"], data("gaze/scores.json")
    has(text, f"averaged {spatial['learned']['requests']:.2f} captures versus "
              f"{spatial['threshold']['requests']+1e-9:.2f}",          # 2.125 rounds up
        f"{spatial['learned']['rmse']:.3f} m versus {spatial['threshold']['rmse']:.3f} m")
    for key, name in (("nearest", "Nearest beacon"), ("learned", "Learned score")):
        trials = gaze["trials"][key]
        has(text, f"| {name} | {sum(t['success'] for t in trials)}/64 | {sum(t['hits'] for t in trials)}/"
                  f"{sum(t['requests'] for t in trials)} | {100*gaze['summary'][key]['rmse']:.2f} cm |")
    compute = data("compute/compute.json")
    best = {k: min(v.items(), key=lambda r: (-r[1]["success"], r[1]["rmse"])) for k, v in compute["budgeted"].items()}
    for key, name in (("flat", "One frame per capture"), ("deadband", "Changed tiles only"),
                      ("motion", "Changed tiles, last view moved by the inertial estimate")):
        kind, row = best[key]
        schedule = "Learned" if kind == "learned" else f"Uncertainty, {100*row['setting']:.0f} cm"
        has(text, f"| {name} | {schedule} | {row['requests']:.1f} | {100*row['rmse']:.1f} cm |")
    for row in data("compute/alignment.json")["schedules"]:
        name = {("fixed", 1): "Every step", ("threshold", .02): "Uncertainty, 2 cm"}.get(
            (row["schedule"], row["setting"]), f"Every {row['setting']} steps")
        low, high = (100*v for v in row["paired_bootstrap95"])
        # An end that one decimal would round to zero gets two.
        ends = " to ".join(signed(v, 1 if abs(v) >= .05 else 2) for v in (low, high))
        has(text, f"| {name} | {100*row['plain']['rmse']:.1f} cm | {100*row['aligned']['rmse']:.1f} cm | "
                  f"{ends} cm |")


# ---------- 2D ----------

@pytest.mark.parametrize("run, arms", [
    ("reinforce_fix", {"lr=0.002 H=0.01": "0.002 | 0.01", "lr=0.002 H=0.0": "0.002 | 0",
                       "lr=3.0 H=0.01": "3 | 0.01", "lr=3.0 H=0.0": "3 | 0"})])
def test_2d_report(run, arms):
    with (ROOT/f"results/runs/{run}/eval.csv").open() as f:
        rows = list(csv.DictReader(f))
    text = page(f"results/runs/{run}/REPORT.md")
    for arm, name in arms.items():
        success, senses, score = (np.mean([float(r[k]) for r in rows if r["arm"] == arm])
                                  for k in ("success", "senses", "score"))
        value = f"{score:.2f}".replace("-", MINUS)
        has(text, f"| {name} | {100*success:.2f}% | {senses:.2f} | {value} |")


def test_reference_config_matches_the_defaults():
    from dataclasses import asdict
    from argos_sensing.env import EnvConfig
    from argos_sensing.policies import REINFORCEConfig
    sections, current = {}, None
    for line in (ROOT/"configs/default.yaml").read_text().splitlines():
        line = line.split("#")[0].rstrip()
        if line and not line.startswith(" "):
            current = sections.setdefault(line.rstrip(":"), {})
        elif line:
            key, value = line.split(":")
            current[key.strip()] = value.strip()
    for section, config in (("env", EnvConfig()), ("reinforce", REINFORCEConfig())):
        assert {k: float(v) for k, v in sections[section].items()} == asdict(config)


def test_links_between_pages_work():
    import re
    def anchors(path):
        titles = re.findall(r"^#+ (.+)$", path.read_text(), re.M)
        return {re.sub(r"[^\w\- ]", "", t.lower()).replace(" ", "-") for t in titles}
    for path in ROOT.glob("*.md"):
        for target in re.findall(r"\]\(([^)\s]+)\)", path.read_text()):
            if target.startswith("http"):
                continue
            name, _, anchor = target.partition("#")
            linked = (path.parent/name) if name else path
            assert linked.exists(), f"{path.name} links to {target}"
            assert not anchor or anchor in anchors(linked), f"{path.name} links to {target}"
