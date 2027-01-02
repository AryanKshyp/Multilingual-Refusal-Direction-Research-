"""Offline v2.2 design, private review and locked analysis."""
import argparse
import json
from pathlib import Path

from .design import build_design, validation_summary, write_manifests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate")
    commands.add_parser("build").add_argument("--root", type=Path, required=True)
    for name in ("review", "agreement", "adjudicate", "analyze"):
        stage = commands.add_parser(name)
        stage.add_argument("--root", type=Path, required=True)
        if name != "analyze":
            stage.add_argument("--split", choices=("dev", "pilot"), required=True)
    args = parser.parse_args()
    if args.command != "validate":
        root = args.root.resolve()
        private = Path("private").resolve()
        if not root.is_relative_to(private) or root == private:
            parser.error("Use a dedicated run directory under private/")
    if args.command not in ("build", "validate"):
        from .review import Review, analyze_locked
        try:
            if args.command == "analyze":
                result = analyze_locked(root)
            else:
                run = Review(root, args.split)
                result = {"review": run.prepare, "agreement": run.compare,
                          "adjudicate": run.adjudicate}[args.command]()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"Stage could not complete ({type(exc).__name__}). Check the private inputs, "
                         "submission coverage and existing output files.")
        print(json.dumps(result, indent=2))
        return
    trials, keys = build_design()
    if args.command == "build":
        write_manifests(root, trials, keys)
    print(json.dumps(validation_summary(trials), indent=2))


if __name__ == "__main__":
    main()
