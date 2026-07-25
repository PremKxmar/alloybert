"""Command line interface: ``alloybert {train,evaluate,benchmark,explain}``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__


def _add_train(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("train", help="fine-tune or pretrain AlloyBERT")
    parser.add_argument("--config", default="configs/finetune_ys_cls.yaml", help="experiment YAML")
    parser.add_argument("--epochs", type=int, help="override epochs from the config")
    parser.add_argument("--batch-size", type=int, help="override batch size")
    parser.add_argument("--lr", type=float, help="override learning rate")
    parser.add_argument("--seed", type=int, help="override random seed")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], help="override device")
    parser.add_argument("--output-dir", help="override output directory")


def _add_evaluate(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("evaluate", help="score a checkpoint on a held-out split")
    parser.add_argument("--config", default="configs/finetune_ys_cls.yaml")
    parser.add_argument("--checkpoint", default="outputs/best_model.pt")
    parser.add_argument(
        "--split", default=None, help="path to the split (defaults to paths.test_data)"
    )
    parser.add_argument(
        "--report-dir", default="reports", help="where figures and JSON are written"
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default=None)


def _add_benchmark(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("benchmark", help="run the shallow baselines head to head")
    parser.add_argument("--data", default="data/raw/ys_clean.csv", help="numeric feature table")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--report-dir", default="reports")
    parser.add_argument(
        "--include-transformer",
        default=None,
        help="predictions CSV from `alloybert evaluate`, merged into the table",
    )


def _add_explain(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("explain", help="attribute one prediction to its input tokens")
    parser.add_argument("--config", default="configs/finetune_ys_cls.yaml")
    parser.add_argument("--checkpoint", default="outputs/best_model.pt")
    parser.add_argument(
        "--text", default=None, help="alloy description (a demo one is used if omitted)"
    )
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="alloybert",
        description="Transformer vs. shallow baselines for alloy yield-strength classification.",
    )
    parser.add_argument("--version", action="version", version=f"alloybert {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    _add_train(subparsers)
    _add_evaluate(subparsers)
    _add_benchmark(subparsers)
    _add_explain(subparsers)
    return parser


def _apply_overrides(config, args: argparse.Namespace):
    if getattr(args, "epochs", None) is not None:
        config.epochs = args.epochs
    if getattr(args, "batch_size", None) is not None:
        config.batch_size = args.batch_size
    if getattr(args, "lr", None) is not None:
        config.optim.lr = args.lr
    if getattr(args, "seed", None) is not None:
        config.seed = args.seed
    if getattr(args, "device", None) is not None:
        config.device = args.device
    if getattr(args, "output_dir", None) is not None:
        config.paths.output_dir = args.output_dir
    return config


def command_train(args: argparse.Namespace) -> int:
    from .config import load_config
    from .training.trainer import Trainer

    config = _apply_overrides(load_config(args.config), args)
    Trainer(config).run()
    return 0


def command_evaluate(args: argparse.Namespace) -> int:
    from .config import load_config
    from .evaluation.runner import evaluate_checkpoint

    config = _apply_overrides(load_config(args.config), args)
    split = args.split or config.paths.test_data
    if not split:
        raise SystemExit("no split given: pass --split or set paths.test_data in the config")

    report = evaluate_checkpoint(
        config, checkpoint_path=args.checkpoint, split_path=split, report_dir=args.report_dir
    )
    print(report.pretty(f"AlloyBERT on {Path(split).name}"))
    return 0


def command_benchmark(args: argparse.Namespace) -> int:
    from .baselines.runner import run_benchmark

    run_benchmark(
        data_path=args.data,
        seed=args.seed,
        test_size=args.test_size,
        report_dir=args.report_dir,
        transformer_predictions=args.include_transformer,
    )
    return 0


def command_explain(args: argparse.Namespace) -> int:
    from .config import load_config
    from .evaluation.runner import load_model_for_inference
    from .interpretability.attribution import explain

    config = _apply_overrides(load_config(args.config), args)
    model, tokenizer, device = load_model_for_inference(config, args.checkpoint)

    text = args.text or (
        "Test temperature: 1000 K. Solidus temperature: 3700 K. "
        "The alloy contains W, Nb. "
        "Tungsten (W) at 90 atomic percent; atomic number 74, atomic weight 183.84, "
        "Young's modulus 411 GPa, BCC structure, melting point 3422 degrees Celsius. "
        "Niobium (Nb) at 10 atomic percent; atomic number 41, atomic weight 92.91, "
        "Young's modulus 105 GPa, BCC structure, melting point 2468 degrees Celsius."
    )
    print(explain(model, tokenizer, text, device).render(k=args.top_k))
    return 0


COMMANDS = {
    "train": command_train,
    "evaluate": command_evaluate,
    "benchmark": command_benchmark,
    "explain": command_explain,
}


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return COMMANDS[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
