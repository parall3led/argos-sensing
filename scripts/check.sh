#!/usr/bin/env bash
# Everything that has to hold before a push. Runs on your own machine, in well
# under a minute on two cores. Results files are only read.
#   scripts/check.sh          tests, page numbers, a sample of published trials, every command
#   scripts/check.sh all      the same, but replays every published building trial
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1
python="${PYTHON:-}"
if [ -z "$python" ]; then
  if [ -x .venv/bin/python ]; then python=.venv/bin/python; else python=python3; fi
fi
"$python" -c "import mujoco, pytest" 2>/dev/null || {
  echo "Needs the simulator and pytest: pip install -r requirements-spatial.txt pytest" >&2; exit 1; }

echo "== tests, and the numbers on the pages"
"$python" -m pytest -q
echo "== published trials repeat"
"$python" scripts/replay_published.py ${1:-}
echo "== commands on the pages"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
"$python" -m argos_sensing.train --out "$scratch" --steps 400 --batch 16 --run-id check >/dev/null
for step in "evaluate --episodes 8 --batch 8 --run-dir" comparison visualize replay report; do
  # shellcheck disable=SC2086
  "$python" -m argos_sensing.$step "$scratch/runs/check" >/dev/null
done
for file in eval.csv comparison.png curves.png replay.gif REPORT.md observations.md; do
  [ -s "$scratch/runs/check/$file" ] || { echo "missing $file" >&2; exit 1; }
done
for name in experiment gaze compute alignment stress building_view diagnose recovery unmapped \
            gaze_plot compute_plot stress_plot recovery_plot unmapped_plot replay_web render viewer; do
  "$python" -m argos_sensing.spatial.$name --help >/dev/null || { echo "$name does not start" >&2; exit 1; }
done
echo "All checks passed."
if [ -n "$(git status --porcelain)" ]; then
  echo "Note: these files are not committed, so what was checked is not exactly what a push would send:" >&2
  git status --short >&2
fi
