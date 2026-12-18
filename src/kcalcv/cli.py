"""Command line entry point: ``uv run kcalcv <command>``."""

import argparse
import json
import logging
from pathlib import Path

import torch
from dotenv import load_dotenv

from kcalcv import benchmark, complexity, data, download, explain, features, nvreal, own, train
from kcalcv.llm import EstimateCache, Estimator
from kcalcv.model import VARIANTS

DATA_DIR = Path("data/n5k")
CACHE_DIR = Path("data/cache")
OWN_DIR = Path("data/own")
NVREAL_DIR = Path("data/nvreal")
MODEL_DIR = Path("models")
RUNS_DIR = Path("runs")
LLM_CACHE = RUNS_DIR / "llm_cache.jsonl"
PROVIDERS = ("claude", "openai", "deepseek")


def _estimators(names: list[str]) -> dict[str, tuple[str, Estimator]]:
    # Provider SDKs are imported lazily so the CNN commands work without API setup.
    out: dict[str, tuple[str, Estimator]] = {}
    for name in names:
        if name == "claude":
            from kcalcv import llm_claude

            est = llm_claude.make_estimator()
            out[name] = (est.model, est)
        elif name == "openai":
            from kcalcv import llm_openai

            est = llm_openai.OpenAIEstimator()
            out[name] = (est.model, est)
        elif name == "deepseek":
            from kcalcv import llm_deepseek

            est = llm_deepseek.DeepSeekEstimator()
            out[name] = (est.model, est)
    return out


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _cmd_download(args: argparse.Namespace) -> None:
    download.download(DATA_DIR, workers=args.workers, limit=args.limit)


def _cmd_features(args: argparse.Namespace) -> None:
    for split in ("train", "test"):
        features.load_or_build(DATA_DIR, CACHE_DIR, split)


def _cmd_train(args: argparse.Namespace) -> None:
    for variant in args.variants:
        train.train(variant, DATA_DIR, CACHE_DIR, MODEL_DIR, epochs=args.epochs)


def _cmd_own_init(args: argparse.Namespace) -> None:
    table = own.init_own(OWN_DIR)
    print(f"Put photos into {OWN_DIR / 'photos'} and fill in {table}")


def _cmd_own(args: argparse.Namespace) -> None:
    device = _device()
    rgb_model = MODEL_DIR / "rgb.pt"
    model = train.load_model(rgb_model, device) if rgb_model.exists() else None
    df = own.score_own(
        OWN_DIR, model, device, _estimators(args.providers), EstimateCache(LLM_CACHE)
    )
    RUNS_DIR.mkdir(exist_ok=True)
    df.to_csv(RUNS_DIR / "own_results.csv", index=False)
    print(df.drop(columns=["notes"], errors="ignore").to_string(index=False))
    print()
    print(own.summarise(df).round(1).to_string(index=False))


def _cmd_llm_bench(args: argparse.Namespace) -> None:
    model_id, call = _estimators([args.provider])[args.provider]
    df = benchmark.run_llm(
        DATA_DIR,
        args.provider,
        model_id,
        call,
        EstimateCache(LLM_CACHE),
        args.limit,
        args.with_mass,
    )
    suffix = "_with_mass" if args.with_mass else ""
    RUNS_DIR.mkdir(exist_ok=True)
    df.to_csv(RUNS_DIR / f"llm_{args.provider}{suffix}.csv", index=False)


def _cmd_report(args: argparse.Namespace) -> None:
    text = benchmark.report(MODEL_DIR, RUNS_DIR)
    RUNS_DIR.mkdir(exist_ok=True)
    (RUNS_DIR / "report.md").write_text(text + "\n")
    print(text)


def _cmd_gradcam(args: argparse.Namespace) -> None:
    for variant in args.variants:
        summary = explain.run(variant, MODEL_DIR, DATA_DIR, CACHE_DIR, RUNS_DIR)
        print(json.dumps(summary, indent=2))


def _cmd_complexity(args: argparse.Namespace) -> None:
    table = complexity.run(DATA_DIR, MODEL_DIR, RUNS_DIR, args.provider)
    print(table.round(1).to_string(index=False))


def _cmd_nvreal(args: argparse.Namespace) -> None:
    device = _device()
    photos = nvreal.load_photos(NVREAL_DIR)
    table = nvreal.score_cnn(photos, train.load_model(MODEL_DIR / "rgb.pt", device), device)
    estimators = _estimators(args.providers)
    table = nvreal.add_llms(table, photos, estimators, EstimateCache(LLM_CACHE), args.limit)
    train_ids = data.load_split(DATA_DIR, "train")
    meta = data.load_metadata(DATA_DIR)
    summary = nvreal.summarise(table, meta.loc[meta.index.isin(train_ids), "kcal"].to_numpy())
    RUNS_DIR.mkdir(exist_ok=True)
    table.to_csv(RUNS_DIR / "nvreal_dishes.csv")
    summary.to_csv(RUNS_DIR / "nvreal_summary.csv", index=False)
    print(summary.round(2).to_string(index=False))


def _cmd_demo(args: argparse.Namespace) -> None:
    from kcalcv import app  # gradio is slow to import; only load it for the demo

    app.launch(DATA_DIR, MODEL_DIR, LLM_CACHE, args.providers, share=args.share)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with all subcommands.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(prog="kcalcv", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="download Nutrition5k overhead RGB-D (~2.1 GB)")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=None, help="only N image files (test)")
    p.set_defaults(func=_cmd_download)

    p = sub.add_parser("features", help="segment food and cache model inputs")
    p.set_defaults(func=_cmd_features)

    p = sub.add_parser("train", help="train CNN variants and score the test split")
    p.add_argument("variants", nargs="*", default=list(VARIANTS), choices=VARIANTS)
    p.add_argument("--epochs", type=int, default=25)
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("own-init", help="create data/own/photos and dishes.csv")
    p.set_defaults(func=_cmd_own_init)

    p = sub.add_parser("own", help="score your own weighed dishes (CNN + LLMs)")
    p.add_argument("--providers", nargs="*", default=[], choices=PROVIDERS)
    p.set_defaults(func=_cmd_own)

    p = sub.add_parser("llm-bench", help="ask a vision LLM about Nutrition5k test dishes")
    p.add_argument("provider", choices=PROVIDERS)
    p.add_argument("--limit", type=int, default=100, help="number of test dishes (costs money)")
    p.add_argument("--with-mass", action="store_true", help="tell the model the true mass")
    p.set_defaults(func=_cmd_llm_bench)

    p = sub.add_parser("report", help="results table: CNN variants, LLMs, paper")
    p.set_defaults(func=_cmd_report)

    p = sub.add_parser("gradcam", help="Grad-CAM example grid and focus statistics")
    p.add_argument("variants", nargs="*", default=["rgb"], choices=VARIANTS)
    p.set_defaults(func=_cmd_gradcam)

    p = sub.add_parser("nvreal", help="external test: NutritionVerse-Real phone photos")
    p.add_argument("--providers", nargs="*", default=[], choices=PROVIDERS)
    p.add_argument("--limit", type=int, default=50, help="dishes per LLM (costs money)")
    p.set_defaults(func=_cmd_nvreal)

    p = sub.add_parser("complexity", help="single foods vs. whole meals: CNN vs. one LLM")
    p.add_argument("provider", nargs="?", default="deepseek", choices=PROVIDERS)
    p.set_defaults(func=_cmd_complexity)

    p = sub.add_parser("demo", help="Gradio app for the live demo")
    p.add_argument("--providers", nargs="*", default=[], choices=PROVIDERS)
    p.add_argument(
        "--share",
        action="store_true",
        help="public gradio.live link, e.g. for phones (up to a week)",
    )
    p.set_defaults(func=_cmd_demo)
    return parser


def main() -> None:
    """Parse arguments and run the chosen subcommand."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    load_dotenv()
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
