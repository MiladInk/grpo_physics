#!/usr/bin/env python
"""Ensure SciKnowEval split JSON/parquet contain choices_raw for permutation training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.load_dataset import load_dataset_hf
from data.preprocess import run_proprocessing
from data.split_tasks import split_tasks


DOMAIN_MAP = {
    "biology": "Biology",
    "chemistry": "Chemistry",
    "material": "Material",
    "physics": "Physics",
}


def _first_json_record(path: Path) -> dict | None:
    if not path.exists():
        return None

    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line or line in {"[", "]"}:
                continue
            if line.endswith(","):
                line = line[:-1]
            return json.loads(line)
    return None


def _json_has_choice_metadata(path: Path) -> bool:
    record = _first_json_record(path)
    return bool(record and record.get("choices_raw") and record.get("description"))


def _parquet_has_choice_metadata(path: Path) -> bool:
    if not path.exists():
        return False

    table = pq.read_table(path, columns=["extra_info"])
    extra_infos = table["extra_info"].to_pylist()
    return bool(extra_infos) and all(
        info and info.get("choices_raw") and info.get("description")
        for info in extra_infos
    )


def ensure_choice_ready(data_dir: Path, domain_name: str, test_ratio: float, seed: int) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    train_json = data_dir / "train.json"
    test_json = data_dir / "test.json"
    train_parquet = data_dir / "train.parquet"
    test_parquet = data_dir / "test.parquet"
    raw_json = data_dir / f"{data_dir.name}.json"
    ready_flag = data_dir / ".choices_raw_ready"
    transform_manifest = data_dir / ".transform_manifest.json"

    json_ready = _json_has_choice_metadata(train_json) and _json_has_choice_metadata(test_json)
    parquet_ready = _parquet_has_choice_metadata(train_parquet) and _parquet_has_choice_metadata(test_parquet)

    # Baked transformed datasets must never be regenerated from the raw domain dump.
    if transform_manifest.exists():
        if not json_ready:
            raise RuntimeError(
                f"{data_dir} has a .transform_manifest.json but train/test JSON lack choice metadata. "
                "Refusing to regenerate (that would destroy the baked dataset)."
            )
        if not parquet_ready:
            print(f"Rebuilding parquet for transformed dataset {data_dir}...")
            run_proprocessing(str(data_dir))
        ready_flag.touch()
        print(f"Transformed dataset ready in {data_dir} (manifest present).")
        return

    if not json_ready:
        print(f"Regenerating SciKnowEval JSON split for {domain_name} in {data_dir}...")
        load_dataset_hf(dataset_name=domain_name, output_path=str(raw_json))
        split_tasks(str(raw_json), str(data_dir), test_ratio=test_ratio, seed=seed)

    if not parquet_ready or not json_ready:
        print(f"Preprocessing parquet files for {domain_name} in {data_dir}...")
        run_proprocessing(str(data_dir))

    parquet_ready = _parquet_has_choice_metadata(train_parquet) and _parquet_has_choice_metadata(test_parquet)
    if not parquet_ready:
        raise RuntimeError(
            f"Failed to prepare permutation-ready parquet files in {data_dir}. "
            "Expected extra_info.choices_raw and extra_info.description for every sample."
        )

    ready_flag.touch()
    print(f"Choice-permutation data is ready in {data_dir}.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="Dataset directory containing train/test split files.")
    parser.add_argument("--domain", required=True, help="SciKnowEval domain, e.g. Biology.")
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    domain_name = DOMAIN_MAP.get(args.domain.lower(), args.domain)
    ensure_choice_ready(Path(args.data_dir), domain_name=domain_name, test_ratio=args.test_ratio, seed=args.seed)


if __name__ == "__main__":
    main()
