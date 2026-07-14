import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def split_scenarios(df: pd.DataFrame, train_frac: float, val_frac: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ids = df["scenario_id"].drop_duplicates().to_numpy()
    rng.shuffle(ids)

    n = len(ids)
    n_train = int(round(n * train_frac))
    n_val = int(round(n * val_frac))
    train_ids = set(ids[:n_train])
    val_ids = set(ids[n_train : n_train + n_val])

    def assign(sid: str) -> str:
        if sid in train_ids:
            return "train"
        if sid in val_ids:
            return "val"
        return "test"

    out = df.copy()
    out["split"] = out["scenario_id"].map(assign)
    return out


def add_hotspot_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Create a deterministic coarse hotspot label without adding sklearn as a runtime dependency."""
    lon_edges = np.quantile(df["lon"], [0.0, 1 / 3, 2 / 3, 1.0])
    lat_edges = np.quantile(df["lat"], [0.0, 1 / 3, 2 / 3, 1.0])
    lon_bin = np.clip(np.digitize(df["lon"], lon_edges[1:-1], right=True), 0, 2)
    lat_bin = np.clip(np.digitize(df["lat"], lat_edges[1:-1], right=True), 0, 2)
    labels = (lat_bin * 3 + lon_bin).astype(int)
    out = df.copy()
    out["hotspot_bin"] = labels
    counts = out["hotspot_bin"].value_counts()
    primary = int(counts.idxmax())
    out["primary_hotspot"] = out["hotspot_bin"] == primary
    return out


def perimeter_path(root: Path, scenario_id: str) -> Path:
    return root / scenario_id / f"{scenario_id}_Perimeters.shp"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "raw_data_template.json"))
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    configured_root = Path(config.get("project_root", ".."))
    project_root = configured_root if configured_root.is_absolute() else (config_path.parent / configured_root).resolve()
    manifest_dir = project_root / "data" / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    def source_path(key: str) -> Path:
        value = Path(config["source_data"][key])
        return value if value.is_absolute() else (project_root / value).resolve()

    coupled_csv = source_path("coupled_scenarios_csv")
    baseline_csv = source_path("baseline_scenarios_csv")
    coupled_root = source_path("coupled_outputs_root")
    baseline_root = source_path("baseline_outputs_root")

    coupled = pd.read_csv(coupled_csv)
    baseline = pd.read_csv(baseline_csv)

    paired = coupled.merge(
        baseline[["scenario_id", "output_prefix"]],
        on="scenario_id",
        how="inner",
        suffixes=("_coupled", "_baseline"),
    )
    paired = paired.sort_values("scenario_id").reset_index(drop=True)
    paired = paired[paired["scenario_id"].str.match(r"fire_\d{4}")]
    paired = paired.head(300).copy()

    paired["coupled_perimeter"] = paired["scenario_id"].map(lambda sid: str(perimeter_path(coupled_root, sid)))
    paired["baseline_perimeter"] = paired["scenario_id"].map(lambda sid: str(perimeter_path(baseline_root, sid)))
    paired["coupled_exists"] = paired["coupled_perimeter"].map(lambda p: Path(p).exists())
    paired["baseline_exists"] = paired["baseline_perimeter"].map(lambda p: Path(p).exists())

    paired = add_hotspot_labels(paired)
    paired = split_scenarios(
        paired,
        config["split"]["train_fraction"],
        config["split"]["val_fraction"],
        config["split"]["random_seed"],
    )

    full_path = manifest_dir / "paired_farsite_manifest.csv"
    missing_path = manifest_dir / "missing_or_invalid_scenarios.csv"
    paired.to_csv(full_path, index=False, encoding="utf-8-sig")
    paired.loc[~(paired["coupled_exists"] & paired["baseline_exists"])].to_csv(
        missing_path, index=False, encoding="utf-8-sig"
    )

    summary = {
        "paired_rows": int(len(paired)),
        "valid_pairs": int((paired["coupled_exists"] & paired["baseline_exists"]).sum()),
        "split_counts": paired["split"].value_counts().to_dict(),
        "hotspot_counts": paired["hotspot_bin"].value_counts().sort_index().to_dict(),
        "primary_hotspot_count": int(paired["primary_hotspot"].sum()),
        "manifest": str(full_path),
        "missing": str(missing_path),
    }
    summary_path = manifest_dir / "manifest_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
