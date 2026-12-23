import argparse

from .env import load_env_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate an equity research report from SEC filings.",
    )
    parser.add_argument(
        "--ticker",
        default="GOOG",
        help="Primary ticker to analyze (default: GOOG).",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/reports",
        help="Directory for report outputs (default: outputs/reports).",
    )
    parser.add_argument(
        "--tables-dir",
        default="outputs/tables",
        help="Directory for extracted tables (default: outputs/tables).",
    )
    return parser


def main() -> None:
    load_env_file()
    from .pipeline import run_report

    args = build_parser().parse_args()
    run_report(
        primary_ticker=args.ticker,
        output_dir=args.output_dir,
        tables_dir=args.tables_dir,
    )


if __name__ == "__main__":
    main()
