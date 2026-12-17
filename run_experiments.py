import argparse

import utils

CONDITIONS = ["base", *(condition for conditions in utils.EXPERIMENTS.values() for condition in conditions)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=list(utils.MODELS), default=list(utils.MODELS))
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    args = parser.parse_args()

    for model in args.models:
        for condition in args.conditions:
            if condition != "base" and not (utils.RUNS_DIR / model / condition / "adapter").exists():
                utils.train(model, condition)
            if not (utils.RESULTS_DIR / model / condition / "records.jsonl").exists():
                utils.evaluate(model, condition)


if __name__ == "__main__":
    main()
