"""Analyze a new decision matrix in a new directory without asserting historical equality."""
import argparse
import hashlib
import json
from pathlib import Path

import reproduce
from inputs import load
from protocol import validate_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decisions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    reproduce.BUILD = args.output
    state = {"status": "started", "decisions": str(args.decisions),
             "sha256": hashlib.sha256(args.decisions.read_bytes()).hexdigest()}
    try:
        state["environment"] = validate_environment()
        quads, groups, frame, joint, selection = load(args.decisions)
        for folder in ("main", "controls", "transitions", "similarity"):
            (args.output / folder).mkdir()
        reproduce.performance_tables(quads, groups)
        reproduce.transition_tables(frame)
        reproduce.similarity_tables(joint, selection)
        state["status"] = "complete"
    except Exception as error:
        state.update(status="failed", exception_type=type(error).__name__, message=str(error))
        raise
    finally:
        (args.output / "run.json").write_text(json.dumps(state, indent=2) + "\n")


if __name__ == "__main__":
    main()
