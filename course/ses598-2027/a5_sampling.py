"""A5 starter: reconstruct a synthetic 1D spectrum on a fixed sampling budget."""

import argparse
import json
import math
import random
from bisect import bisect_right


LAST = 32  # Known instrument geometry: observable channels 0 through 32.
PILOT = (0, LAST // 2, LAST)


def gaps(seen):
    """Adjacent observations enclosing at least one unmeasured channel."""
    return [(lo, hi) for lo, hi in zip(seen, seen[1:]) if hi[0] - lo[0] > 1]


def fixed(seen):
    # Split the widest gap, ties leftmost. This schedule ignores all intensities.
    lo, hi = max(gaps(seen), key=lambda g: g[1][0] - g[0][0])
    return (lo[0] + hi[0]) // 2


def adaptive(seen):
    # Change this rule to try another policy. The 0.25 floor favors coverage
    # even where the observed intensities match; the contrast favors structure.
    def priority(gap):
        (left, y_left), (right, y_right) = gap
        return (right - left) * (0.25 + abs(y_right - y_left))

    lo, hi = max(gaps(seen), key=priority)
    return (lo[0] + hi[0]) // 2


def acquire(choose, observe, budget):
    if not len(PILOT) <= budget <= LAST + 1:
        raise ValueError(f"budget must be between {len(PILOT)} and {LAST + 1}")
    data = {x: observe(x) for x in PILOT}
    while len(data) < budget:
        # No seed, oracle, test locations, file IDs or unacquired intensities.
        x = choose(tuple(sorted(data.items())))
        if type(x) is not int or not 0 <= x <= LAST or x in data:
            raise ValueError("policy must choose a new integer channel")
        data[x] = observe(x)
    return data


def synthetic_signal(seed):
    rng = random.Random(f"signal:{seed}")
    lines = [(rng.uniform(3, LAST - 3), rng.uniform(1, 4), amplitude)
             for amplitude in (1.1, -0.8, 0.5)]

    def intensity(x):
        return 2 + sum(a * math.exp(-0.5 * ((x - center) / width) ** 2)
                       for center, width, a in lines)

    return intensity


def held_out(signal, seed):
    rng = random.Random(f"test:{seed}")
    # One fresh noisy observation strictly inside each channel interval.
    xs = [i + rng.uniform(0.1, 0.9) for i in range(LAST)]
    return tuple((x, signal(x) + rng.gauss(0, 0.04)) for x in xs)


def rmse(data, test):
    xs = sorted(data)
    squared_errors = []
    for x, measured in test:
        j = bisect_right(xs, x)
        left, right = xs[j - 1], xs[j]  # The pilot brackets every test point.
        weight = (x - left) / (right - left)
        predicted = (1 - weight) * data[left] + weight * data[right]
        squared_errors.append((predicted - measured) ** 2)
    return math.sqrt(sum(squared_errors) / len(squared_errors))


def run(seed, budget):
    signal = synthetic_signal(seed)
    rng = random.Random(f"candidate:{seed}")
    # Pre-draw measurement noise so a shared channel has the same observed
    # value in both runs, regardless of when it was acquired.
    pool = [signal(x) + rng.gauss(0, 0.04) for x in range(LAST + 1)]
    traces = {name: acquire(policy, pool.__getitem__, budget)
              for name, policy in (("fixed", fixed), ("adaptive", adaptive))}
    test = held_out(signal, seed)  # Only after both policies have finished.
    return {
        "dataset": "synthetic 1D spectrum", "seed": seed,
        "budget_per_policy": budget, "held_out_count": len(test),
        "policies": {name: {"channel_order": list(data),
                            "held_out_rmse": round(rmse(data, test), 6)}
                     for name, data in traces.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--budget", type=int, default=9,
                        help="total measurements including the three pilot channels")
    args = parser.parse_args()
    try:
        result = run(args.seed, args.budget)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
