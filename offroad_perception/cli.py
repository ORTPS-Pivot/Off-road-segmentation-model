"""
Unified Command Line Interface for Off-Road Terrain Perception Pipeline.
Supports training, evaluation, and colorization subcommands.
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from .config import load_config
from .trainer import train_model
from .evaluator import evaluate_model
from .visualization import colorize_directory


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="offroad_perception",
        description="Off-Road Terrain Perception Modular Pipeline CLI"
    )

    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # --- Train subcommand ---
    train_parser = subparsers.add_parser("train", help="Execute model training")
    train_parser.add_argument(
        "-c", "--config", type=str, default=None,
        help="Path to YAML configuration file (default: configs/default_config.yaml)"
    )

    # --- Eval subcommand ---
    eval_parser = subparsers.add_parser("eval", aliases=["evaluate"], help="Evaluate model performance")
    eval_parser.add_argument(
        "-c", "--config", type=str, default=None,
        help="Path to YAML configuration file (default: configs/default_config.yaml)"
    )
    eval_parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Path to model checkpoint (.pth) file"
    )

    # --- Colorize subcommand ---
    colorize_parser = subparsers.add_parser("colorize", help="Colorize mask images in a directory")
    colorize_parser.add_argument(
        "-i", "--input_dir", type=str, required=True,
        help="Directory containing input segmentation mask images"
    )
    colorize_parser.add_argument(
        "-o", "--output_dir", type=str, default=None,
        help="Directory to save colorized PNG images"
    )
    colorize_parser.add_argument(
        "-c", "--config", type=str, default=None,
        help="Optional path to YAML configuration file"
    )

    return parser


def main(args: Optional[List[str]] = None) -> None:
    """CLI Main Entry Point."""
    parser = create_parser()
    parsed_args = parser.parse_args(args)

    if parsed_args.command is None:
        parser.print_help()
        sys.exit(1)

    if parsed_args.command == "train":
        config = load_config(parsed_args.config)
        train_model(config)

    elif parsed_args.command in ("eval", "evaluate"):
        config = load_config(parsed_args.config)
        evaluate_model(config, checkpoint_path=parsed_args.checkpoint)

    elif parsed_args.command == "colorize":
        config = load_config(parsed_args.config) if parsed_args.config else None
        colorize_directory(
            input_dir=parsed_args.input_dir,
            output_dir=parsed_args.output_dir,
            config=config
        )


if __name__ == "__main__":
    main()
