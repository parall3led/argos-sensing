"""Compare repeated traversals of the same layout with fresh sensor noise."""
import json
import numpy as np

from .experiment import rollout, summarize
from .memory import SpatialMemory


def compare(seeds=range(100, 132)):
    groups = {"baseline": [], "fresh": [], "retained": []}
    for seed in seeds:
        memory = SpatialMemory()
        # Learn visibility from three budgeted surveys, independent of test noise.
        for n in range(3):
            rollout(seed, "fixed", 5, memory=memory, noise_seed=10000 + 4 * seed + n)
        for name, state in zip(groups, (None, SpatialMemory(), memory)):
            groups[name].append(rollout(seed, "fixed", 5, memory=state,
                                        noise_seed=10000 + 4 * seed + 3))
    results = {}
    for name, rows in groups.items():
        results[name] = summarize(rows)
        results[name]["mean_hits"] = float(np.mean([r["hits"] for r in rows]))
    return results


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
