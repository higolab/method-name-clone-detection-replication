import math
import sys
from importlib.metadata import version

LOCKED = {
    "numpy": "2.5.2",
    "scipy": "1.18.1",
    "pandas": "3.0.5",
    "patsy": "1.0.3",
    "statsmodels": "0.15.0",
}


def scopes(frame):
    yield "overall", "all", frame
    for column, scope in (("model", "model"), ("cell", "dataset_language")):
        for level, selected in frame.groupby(column, sort=True):
            yield scope, level, selected


def planned_holm(rows):
    result = [dict(row, holm_p=None) for row in rows]
    for family in sorted({r["family"] for r in rows}):
        members = [i for i, r in enumerate(result) if r["family"] == family]
        valid = [i for i in members if result[i]["raw_p"] is not None]
        running = 0.0
        for rank, i in enumerate(sorted(valid, key=lambda i: result[i]["raw_p"])):
            p = result[i]["raw_p"]
            if not math.isfinite(p) or not 0 <= p <= 1:
                raise ValueError("invalid p value")
            running = max(running, min(1.0, (len(members) - rank) * p))
            result[i]["holm_p"] = running
        for i in members:
            result[i]["planned_family_size"] = len(members)
    return result


MODELS = ("gemma4", "qwen3_6", "gpt-5.6-sol")
STRATA = (("femp", "java"), ("scb", "c"), ("scb", "cs"), ("scb", "java"), ("scb", "py"))
SIZES = (1340, 832, 985, 993, 1000)
KEYS = ["model", "dataset", "language", "pair_id"]
PAIR = ["dataset", "language", "pair_id"]


def validate_environment():
    observed = {name: version(name) for name in LOCKED}
    if observed != LOCKED or sys.version_info[:3] != (3, 14, 6):
        raise ValueError(f"numerical environment mismatch: {observed}; {sys.version}")
    return dict(python=sys.version, **observed)
