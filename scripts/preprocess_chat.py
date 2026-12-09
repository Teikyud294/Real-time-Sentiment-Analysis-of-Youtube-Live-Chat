
from __future__ import annotations

import csv
import json

from pathlib import Path
from time import perf_counter
from collections import Counter

from src.preprocessing.pipeline import (
    PreprocessingPipeline,
)


# ==============================
# CONFIGURATION
# ==============================

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
INTERIM_DIR = ROOT / "data" / "interim"

DATASETS = {
    "esports": RAW_DIR / "ytb_live_chat_Esport.jsonl",
    "football": RAW_DIR / "ytb_live_chat_Football.jsonl",
    "music": RAW_DIR / "ytb_live_chat_Music.jsonl",
}

TEXT_FIELD = "message"


# ==============================
# PREPROCESS DATASET
# ==============================

def preprocess_dataset(
    pipeline: PreprocessingPipeline,
    input_path: Path,
    output_path: Path,
    domain: str,
):

    stats = Counter()
    seen = set()

    start = perf_counter()

    with (
        input_path.open(
            "r",
            encoding="utf-8-sig",
        ) as source,

        output_path.open(
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as destination,
    ):

        writer = csv.DictWriter(
            destination,
            fieldnames=["text"],
        )

        writer.writeheader()

        for line_number, line in enumerate(
            source,
            start=1,
        ):

            if not line.strip():
                continue

            stats["total"] += 1

            # 1. Extract raw message
            try:

                record = json.loads(line)

                if not isinstance(record, dict):
                    raise ValueError("Invalid JSON object")

                raw_text = record.get(TEXT_FIELD)

                if not isinstance(raw_text, str):
                    raise ValueError(
                        f"Invalid field: {TEXT_FIELD}"
                    )

            except ValueError as error:

                stats["errors"] += 1

                print(
                    f"[ERROR] {domain} "
                    f"line {line_number}: {error}"
                )

                continue

            # 2. Preprocessing
            try:

                clean_text = pipeline.process(
                    raw_text,
                    domain=domain,
                )

            except ValueError as error:

                stats["errors"] += 1

                print(
                    f"[ERROR] {domain} "
                    f"line {line_number}: {error}"
                )

                continue

            # 3. Remove empty text
            if not clean_text.strip():

                stats["empty"] += 1
                continue

            # 4. Remove duplicates after preprocessing
            if clean_text in seen:

                stats["duplicate"] += 1
                continue

            seen.add(clean_text)

            # 5. Export only text
            writer.writerow({
                "text": clean_text,
            })

            stats["written"] += 1

    elapsed = perf_counter() - start

    print("=" * 60)
    print(f"DOMAIN     : {domain.upper()}")
    print(f"TOTAL      : {stats['total']:,}")
    print(f"EMPTY      : {stats['empty']:,}")
    print(f"DUPLICATE  : {stats['duplicate']:,}")
    print(f"ERRORS     : {stats['errors']:,}")
    print(f"EXPORTED   : {stats['written']:,}")
    print(f"TIME       : {elapsed:.3f}s")
    print(f"OUTPUT     : {output_path}")

    if elapsed > 0:

        throughput = stats["total"] / elapsed

        print(f"THROUGHPUT : {throughput:,.2f} rows/s")

    return stats


# ==============================
# MAIN
# ==============================

def main():

    # Create output directory
    INTERIM_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Validate input files before processing
    for input_path in DATASETS.values():

        if not input_path.is_file():

            raise FileNotFoundError(input_path)

    # Initialize pipeline only once
    start = perf_counter()

    pipeline = PreprocessingPipeline()

    print(
        f"Pipeline initialized: "
        f"{perf_counter() - start:.3f}s"
    )

    # Process all datasets
    total_stats = Counter()

    for domain, input_path in DATASETS.items():

        output_path = (
            INTERIM_DIR / f"clean_{domain}.csv"
        )

        stats = preprocess_dataset(
            pipeline=pipeline,
            input_path=input_path,
            output_path=output_path,
            domain=domain,
        )

        total_stats.update(stats)

    # Final summary
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETED")
    print(f"TOTAL RAW  : {total_stats['total']:,}")
    print(f"EMPTY      : {total_stats['empty']:,}")
    print(f"DUPLICATE  : {total_stats['duplicate']:,}")
    print(f"ERRORS     : {total_stats['errors']:,}")
    print(f"TOTAL CLEAN: {total_stats['written']:,}")


if __name__ == "__main__":

    main()
