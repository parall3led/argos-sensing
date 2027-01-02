"""Command-line options that the experiments share."""
import argparse
import os
from pathlib import Path


def parser(doc, out, workers=True):
    """`--out` is made before anything runs, so a long run cannot end with
    nowhere to save. `--workers` defaults to every core. Results do not depend
    on it."""
    def folder(text):
        path = Path(text)
        path.mkdir(parents=True, exist_ok=True)
        return path
    options = argparse.ArgumentParser(description=(doc or "").split("\n")[0])
    options.add_argument("--out", type=folder, default=out, help="folder for the results (default: %(default)s)")
    if workers:
        options.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                             help="processes to run at once (default: every core)")
    return options
