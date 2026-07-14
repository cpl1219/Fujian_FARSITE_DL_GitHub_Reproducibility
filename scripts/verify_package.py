from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_CASES = {"baseline": 300, "coupled": 300, "real_external": 59}
SIMULATED_KEYS = {
    "fire",
    "static",
    "env",
    "frames",
    "scenario_id",
    "variant",
    "split",
    "lon",
    "lat",
    "transform",
    "crs",
}
REAL_EXTERNAL_KEYS = {"fire", "static", "env", "dates", "scenario_id", "variant", "split"}


def fail(message: str) -> None:
    raise RuntimeError(message)


def is_lfs_pointer(path: Path) -> bool:
    with path.open("rb") as handle:
        return handle.read(80).startswith(b"version https://git-lfs.github.com/spec")


def verify_npz_data() -> dict[str, int]:
    counts: dict[str, int] = {}
    for variant, expected in EXPECTED_CASES.items():
        paths = sorted((ROOT / "data" / "processed" / variant).glob("*.npz"))
        counts[variant] = len(paths)
        if len(paths) != expected:
            fail(f"Expected {expected} {variant} NPZ files, found {len(paths)}.")
        for path in paths:
            if is_lfs_pointer(path):
                fail(f"{path.relative_to(ROOT)} is a Git LFS pointer. Run 'git lfs pull'.")
            with np.load(path, allow_pickle=False) as sample:
                expected_keys = REAL_EXTERNAL_KEYS if variant == "real_external" else SIMULATED_KEYS
                missing = expected_keys.difference(sample.files)
                if missing:
                    fail(f"{path.name} is missing keys: {sorted(missing)}")
                if variant != "real_external" and sample["fire"].shape != (25, 96, 96):
                    fail(f"Unexpected fire shape in {path.name}: {sample['fire'].shape}")
                if variant == "real_external" and (sample["fire"].ndim != 3 or sample["fire"].shape[1:] != (96, 96)):
                    fail(f"Unexpected external fire shape in {path.name}: {sample['fire'].shape}")
                if sample["static"].shape != (6, 96, 96):
                    fail(f"Unexpected static shape in {path.name}: {sample['static'].shape}")
                if sample["env"].shape != (9,):
                    fail(f"Unexpected environmental vector in {path.name}: {sample['env'].shape}")
    return counts


def verify_scenario_metadata() -> dict[str, int]:
    path = ROOT / "data" / "manifests" / "scenario_metadata.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 300:
        fail(f"Expected 300 scenario metadata rows, found {len(rows)}.")
    split_counts = {name: sum(row["split"] == name for row in rows) for name in ("train", "val", "test")}
    expected = {"train": 210, "val": 45, "test": 45}
    if split_counts != expected:
        fail(f"Unexpected scenario split counts: {split_counts}")
    return split_counts


def verify_required_artifacts() -> None:
    required = [
        "configs/experiment_config.json",
        "models/integrated_spatiotemporal_trained_on_baseline_seed42.pt",
        "models/integrated_spatiotemporal_trained_on_coupled_seed42.pt",
        "results/main_model/integrated_main_model_key_metrics.csv",
        "results/simulation/chapter3_1_recomputed_area_summary.csv",
        "scripts/train_integrated_model.py",
        "scripts/evaluate_integrated_model.py",
    ]
    for relative in required:
        path = ROOT / relative
        if not path.exists():
            fail(f"Missing required artifact: {relative}")
        if path.suffix in {".pt", ".npz"} and is_lfs_pointer(path):
            fail(f"{relative} is a Git LFS pointer. Run 'git lfs pull'.")


def verify_checksums() -> int:
    checksum_file = ROOT / "checksums.sha256"
    if not checksum_file.exists():
        return 0
    checked = 0
    for line in checksum_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split("  ", 1)
        path = ROOT / relative
        if not path.exists():
            fail(f"Checksum target is missing: {relative}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest.lower() != expected.lower():
            fail(f"Checksum mismatch: {relative}")
        checked += 1
    return checked


def main() -> None:
    verify_required_artifacts()
    counts = verify_npz_data()
    splits = verify_scenario_metadata()
    checked = verify_checksums()
    report = {
        "status": "ok",
        "repository_root": str(ROOT),
        "processed_case_counts": counts,
        "scenario_split_counts": splits,
        "checksums_verified": checked,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"PACKAGE VERIFICATION FAILED: {exc}", file=sys.stderr)
        raise
