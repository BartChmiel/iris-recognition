from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import sys

from .config import ExperimentConfig
from .dataset import (
    IrisSample,
    create_dataset_split,
    discover_samples,
    group_by_subject,
    load_split,
    project_relative_path,
    save_split,
)
from .evaluation import run_evaluation
from .visualization import save_debug_images


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="iris-recognition",
        description="Iris recognition system with out-of-system rejection.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="Inspect the dataset structure.")
    inspect_parser.add_argument("--data-root", type=Path, required=True)
    inspect_parser.add_argument("--eye", default="R", choices=["L", "R", "all"])
    inspect_parser.set_defaults(func=cmd_inspect)

    split_parser = subparsers.add_parser("make-split", help="Create the enrolled-user and impostor split.")
    add_split_args(split_parser)
    split_parser.add_argument("--out", type=Path, default=Path("outputs/split.json"))
    split_parser.set_defaults(func=cmd_make_split)

    eval_parser = subparsers.add_parser("evaluate", help="Run evaluation for an existing split.")
    eval_parser.add_argument("--split", type=Path, required=True)
    eval_parser.add_argument("--output-dir", type=Path, default=None)
    eval_parser.set_defaults(func=cmd_evaluate)

    run_parser = subparsers.add_parser("run-full", help="Create a split and run the full experiment.")
    add_split_args(run_parser)
    run_parser.add_argument("--output-dir", type=Path, default=None)
    run_parser.set_defaults(func=cmd_run_full)

    debug_parser = subparsers.add_parser("debug-image", help="Save diagnostic images for one sample.")
    debug_parser.add_argument("--image", type=Path, required=True)
    debug_parser.add_argument("--subject-id", default="debug")
    debug_parser.add_argument("--eye", default=None)
    debug_parser.add_argument("--out", type=Path, default=Path("outputs/debug"))
    debug_parser.set_defaults(func=cmd_debug_image)

    download_parser = subparsers.add_parser("download-casia", help="Download the selected CASIA dataset with Kaggle CLI.")
    download_parser.add_argument("--target", type=Path, default=Path("data/raw"))
    download_parser.add_argument("--dataset", default="swoyam2609/casia-iris-interval")
    download_parser.set_defaults(func=cmd_download_casia)
    return parser


def add_split_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--users", type=int, default=100)
    parser.add_argument("--impostors", type=int, default=100)
    parser.add_argument("--eye", default="R", choices=["L", "R", "all"])
    parser.add_argument("--enroll-count", type=int, default=5)
    parser.add_argument("--validation-count", type=int, default=2)
    parser.add_argument("--test-count", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)


def cmd_inspect(args: argparse.Namespace) -> None:
    eye = None if args.eye == "all" else args.eye
    samples = discover_samples(args.data_root, eye=eye)
    grouped = group_by_subject(samples)
    counts = sorted((len(items), subject) for subject, items in grouped.items())
    print(f"Data directory: {args.data_root}")
    print(f"Image count: {len(samples)}")
    print(f"Biometric class count: {len(grouped)}")
    if counts:
        print(f"Images per class: min={counts[0][0]}, max={counts[-1][0]}")
        print("First examples:")
        for sample in samples[:10]:
            print(f"  subject={sample.subject_id}, eye={sample.eye}, path={project_relative_path(sample.path)}")


def cmd_make_split(args: argparse.Namespace) -> None:
    split = make_split_from_args(args)
    save_split(split, args.out)
    print(f"Saved split: {args.out}")
    print(f"Enrolled users: {len(split.enrolled)}")
    print(f"Out-of-system people: {len(split.impostors)}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    split = load_split(args.split)
    output_dir = args.output_dir or default_output_dir("evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)
    save_split(split, output_dir / "split.json")
    summary = run_evaluation(
        split=split,
        output_dir=output_dir,
        thresholds=ExperimentConfig().thresholds,
    )
    print_summary(summary, output_dir)


def cmd_run_full(args: argparse.Namespace) -> None:
    output_dir = args.output_dir or default_output_dir("iris_run")
    output_dir.mkdir(parents=True, exist_ok=True)
    split = make_split_from_args(args)
    save_split(split, output_dir / "split.json")
    summary = run_evaluation(
        split=split,
        output_dir=output_dir,
        thresholds=ExperimentConfig().thresholds,
    )
    print_summary(summary, output_dir)


def cmd_debug_image(args: argparse.Namespace) -> None:
    sample = IrisSample(path=args.image, subject_id=args.subject_id, eye=args.eye, image_id=args.image.stem)
    outputs = save_debug_images(sample, args.out)
    print("Saved diagnostic images:")
    for name, path in outputs.items():
        print(f"  {name}: {path}")


def cmd_download_casia(args: argparse.Namespace) -> None:
    if shutil.which("kaggle") is None:
        raise SystemExit("The 'kaggle' command was not found. Run: python -m pip install kaggle")
    args.target.mkdir(parents=True, exist_ok=True)
    command = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        args.dataset,
        "-p",
        str(args.target),
        "--unzip",
    ]
    print("Running:", " ".join(command))
    subprocess.run(command, check=True)


def make_split_from_args(args: argparse.Namespace):
    eye = None if args.eye == "all" else args.eye
    samples = discover_samples(args.data_root, eye=eye)
    return create_dataset_split(
        samples=samples,
        users=args.users,
        impostors=args.impostors,
        enroll_count=args.enroll_count,
        validation_count=args.validation_count,
        test_count=args.test_count,
        seed=args.seed,
        eye=eye,
        disjoint_physical_subjects=True,
    )


def default_output_dir(prefix: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("outputs") / f"{prefix}_{stamp}"


def print_summary(summary: dict, output_dir: Path) -> None:
    test = summary["test"]
    validation = summary["validation"]
    print(f"Results saved in: {output_dir}")
    print(f"Selected threshold: {summary['best_threshold']:.4f}")
    print(
        "Validation: "
        f"open-set={validation['open_set_accuracy']:.4f}, "
        f"closed-set={validation['closed_set_accuracy']:.4f}, "
        f"FAR={validation['FAR']:.4f}, FRR={validation['FRR']:.4f}"
    )
    print(
        "Test: "
        f"open-set={test['open_set_accuracy']:.4f}, "
        f"closed-set={test['closed_set_accuracy']:.4f}, "
        f"FAR={test['FAR']:.4f}, FRR={test['FRR']:.4f}"
    )


if __name__ == "__main__":
    main(sys.argv[1:])
