"""Entry point cho Phase 3.8 concurrent system validation."""

from pathlib import Path

from experiments.common.run_manager import run_system_validation


def main() -> None:
    """Chạy profile system_validation và in trạng thái của ba repetition."""
    root = Path(__file__).resolve().parents[1]
    runs = run_system_validation(root)
    if not all(run["status"] == "completed" for run in runs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
