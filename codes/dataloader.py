import random


def split(rows, seed=1, fraction=.2, groups=None):
    """Stable across CSV row order. Optionally keep source scenes together."""
    groups = groups if groups is not None else {row[0]: row[0] for row in rows}
    keys = sorted({groups[r[0]] for r in rows})
    if len(keys) < 2 or not 0 < fraction < 1 or not all(keys):
        raise ValueError("Provide at least two independent groups and a proper fraction")
    random.Random(seed).shuffle(keys)
    held = set(keys[:max(1, int(len(keys)*fraction))])
    ordered = sorted(rows, key=lambda r: r[0])
    return tuple([r for r in ordered if (groups[r[0]] in held) == val] for val in (False, True))
