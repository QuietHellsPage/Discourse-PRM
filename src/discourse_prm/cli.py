"""Command-line interface for PRM experiments."""

import argparse
import json
import logging
from pathlib import Path

from datasets import DatasetDict, load_from_disk

from discourse_prm.config import DEFAULT_OUTPUT_DIR, ExperimentConfig
from discourse_prm.results import load_results
from discourse_prm.train import evaluate, prepare_data, train


def main(argv: list[str] | None = None) -> None:
    """
    Run a PRM command and report input errors on standard error.

    Args:
        argv: CLI arguments. Use the process arguments when omitted.
    """
    parser = argparse.ArgumentParser(description="Run process reward model experiments")
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="Prepare and save tokenized data")
    prepare.add_argument("--config", type=Path, help="Experiment settings in TOML")
    prepare.add_argument("output_dir", type=Path, help="Directory for prepared data")

    training = commands.add_parser("train", help="Train and evaluate a PRM")
    training.add_argument("--config", type=Path, help="Experiment settings in TOML")
    training.add_argument(
        "--prepared-data",
        type=Path,
        help="Data prepared with the configured model's tokenizer",
    )
    training.add_argument(
        "--resume-from-checkpoint",
        nargs="?",
        const=True,
        default=False,
        metavar="PATH",
        help="Resume from PATH or the latest checkpoint in the output directory",
    )

    evaluation = commands.add_parser("evaluate", help="Evaluate a saved PRM adapter")
    evaluation.add_argument("--config", type=Path, help="Experiment settings in TOML")
    evaluation.add_argument(
        "--prepared-data",
        type=Path,
        help="Data prepared with the saved model's tokenizer",
    )
    evaluation.add_argument(
        "--model-path", type=Path, help="Adapter directory (default: output_dir/best)"
    )

    results = commands.add_parser(
        "results", help="Print saved metrics and history as JSON"
    )
    results.add_argument(
        "output_dir", type=Path, nargs="?", default=Path(DEFAULT_OUTPUT_DIR)
    )

    demo = commands.add_parser("demo", help="Run a small offline example on CPU")
    demo.add_argument("--output-dir", type=Path, default=Path("outputs/demo"))
    demo.add_argument("--max-steps", type=int, default=1)
    demo.add_argument(
        "--resume-from-checkpoint",
        nargs="?",
        const=True,
        default=False,
        metavar="PATH",
        help="Resume from PATH or the latest checkpoint in the output directory",
    )

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if args.command == "results":
            print(json.dumps(load_results(args.output_dir), indent=2))
            return
        if args.command == "demo":
            from discourse_prm.demo import run_demo

            run_demo(
                args.output_dir,
                max_steps=args.max_steps,
                resume_from_checkpoint=args.resume_from_checkpoint,
            )
            return

        config = (
            ExperimentConfig.from_toml(args.config)
            if args.config
            else ExperimentConfig()
        )
        if args.command == "prepare":
            prepare_data(config).save_to_disk(str(args.output_dir))
            return

        dataset = (
            load_from_disk(str(args.prepared_data)) if args.prepared_data else None
        )
        if dataset is not None and not isinstance(dataset, DatasetDict):
            raise ValueError("Prepared data must contain named splits")
        if args.command == "train":
            train(args.resume_from_checkpoint, config=config, dataset=dataset)
        else:
            metrics = evaluate(config, model_path=args.model_path, dataset=dataset)
            print(json.dumps(metrics, indent=2))
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
