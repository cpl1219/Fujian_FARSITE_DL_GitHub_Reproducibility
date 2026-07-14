from __future__ import annotations

import importlib.util
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
CONFIG = ROOT / "configs" / "experiment_config.json"


def load_training_module():
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("integrated_train", SCRIPTS / "train_integrated_model.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load integrated training module.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_config() -> dict:
    with CONFIG.open("r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_checkpoint(module, train_variant: str, device: torch.device, batch_size: int, num_workers: int) -> list[dict]:
    model_path = MODELS / f"integrated_spatiotemporal_trained_on_{train_variant}_seed42.pt"
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    checkpoint = torch.load(model_path, map_location=device)
    history = int(checkpoint.get("history", 3))
    hidden = int(checkpoint.get("hidden_channels", 16))
    static_channels = int(checkpoint.get("static_channels", module.infer_static_channels(ROOT, train_variant)))
    model = module.IntegratedSpatiotemporalFireNet(static_channels, hidden).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    rows = []
    for eval_variant in ["baseline", "coupled"]:
        for split in ["val", "test"]:
            loader = module.make_limited_loader(
                ROOT,
                eval_variant,
                split,
                history,
                batch_size,
                num_workers,
                False,
                None,
            )
            metrics = module.evaluate(model, loader, device)
            rows.append(
                {
                    "model": "integrated_spatiotemporal",
                    "train_variant": train_variant,
                    "seed": 42,
                    "eval_variant": eval_variant,
                    "split": split,
                    "samples": len(loader.dataset),
                    "checkpoint": str(model_path),
                    "best_epoch": checkpoint.get("best_epoch"),
                    "best_val_iou_checkpoint": checkpoint.get("best_val_iou"),
                    **{k: v for k, v in metrics.items() if k not in {"tp", "fp", "fn", "tn"}},
                }
            )
    return rows


def add_labels_and_units(df: pd.DataFrame, cell_size: float) -> pd.DataFrame:
    cell_area_ha = cell_size * cell_size / 10000.0
    out = df.copy()
    out["training_label_source"] = out["train_variant"].map({"baseline": "Original FARSITE", "coupled": "Coupled FARSITE"})
    out["evaluation_label_source"] = out["eval_variant"].map({"baseline": "Original FARSITE", "coupled": "Coupled FARSITE"})
    out["area_mae_ha"] = out["area_mae_pixels"] * cell_area_ha
    out["centroid_distance_m"] = out["centroid_distance_pixels"] * cell_size
    out["assd_m"] = out["assd_pixels"] * cell_size
    out["hausdorff95_m"] = out["hausdorff95_pixels"] * cell_size
    return out


def write_key_outputs(df: pd.DataFrame):
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / "chapter3_2_recomputed_integrated_eval_all.csv", index=False, encoding="utf-8-sig")
    df.to_csv(RESULTS / "integrated_spatiotemporal_seed42_eval_summary.csv", index=False, encoding="utf-8-sig")

    key_cols = [
        "model",
        "training_label_source",
        "evaluation_label_source",
        "seed",
        "samples",
        "precision",
        "recall",
        "f1",
        "iou",
        "auprc",
        "area_mae_pixels",
        "area_mae_ha",
        "area_relative_error",
        "centroid_distance_pixels",
        "centroid_distance_m",
        "assd_pixels",
        "assd_m",
        "hausdorff95_pixels",
        "hausdorff95_m",
    ]
    test = df[df["split"] == "test"].copy()
    test[key_cols].to_csv(RESULTS / "integrated_main_model_key_metrics.csv", index=False, encoding="utf-8-sig")
    test[key_cols].to_csv(RESULTS / "chapter3_2_recomputed_key_metrics.csv", index=False, encoding="utf-8-sig")

    same = test[test["train_variant"] == test["eval_variant"]].copy()
    original = same[same["train_variant"] == "baseline"].iloc[0]
    coupled = same[same["train_variant"] == "coupled"].iloc[0]
    metrics = [
        ("precision", "higher"),
        ("recall", "higher"),
        ("f1", "higher"),
        ("iou", "higher"),
        ("auprc", "higher"),
        ("area_mae_pixels", "lower"),
        ("area_mae_ha", "lower"),
        ("area_relative_error", "lower"),
        ("centroid_distance_pixels", "lower"),
        ("centroid_distance_m", "lower"),
        ("assd_pixels", "lower"),
        ("assd_m", "lower"),
        ("hausdorff95_pixels", "lower"),
        ("hausdorff95_m", "lower"),
    ]
    rows = []
    for metric, direction in metrics:
        o = float(original[metric])
        c = float(coupled[metric])
        improvement = c - o if direction == "higher" else o - c
        relative = improvement / abs(o) * 100 if o != 0 else float("nan")
        rows.append(
            {
                "metric": metric,
                "direction": direction,
                "original_trained_same_source": o,
                "coupled_trained_same_source": c,
                "improvement": improvement,
                "relative_improvement_percent": relative,
            }
        )
    imp = pd.DataFrame(rows)
    imp.to_csv(RESULTS / "integrated_main_model_improvements.csv", index=False, encoding="utf-8-sig")
    imp.to_csv(RESULTS / "chapter3_2_recomputed_improvements.csv", index=False, encoding="utf-8-sig")

    summary = {
        "n_test_samples_per_evaluation": int(test["samples"].iloc[0]),
        "original_same_source_f1": float(original["f1"]),
        "coupled_same_source_f1": float(coupled["f1"]),
        "original_same_source_iou": float(original["iou"]),
        "coupled_same_source_iou": float(coupled["iou"]),
        "original_same_source_auprc": float(original["auprc"]),
        "coupled_same_source_auprc": float(coupled["auprc"]),
        "area_mae_ha_original": float(original["area_mae_ha"]),
        "area_mae_ha_coupled": float(coupled["area_mae_ha"]),
        "cross_original_to_coupled_iou": float(test[(test["train_variant"] == "baseline") & (test["eval_variant"] == "coupled")].iloc[0]["iou"]),
        "cross_coupled_to_original_iou": float(test[(test["train_variant"] == "coupled") & (test["eval_variant"] == "baseline")].iloc[0]["iou"]),
    }
    with (RESULTS / "chapter3_2_recomputed_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def rebuild_figures():
    # Reuse the manuscript figure builder for consistency after the CSVs above are refreshed.
    spec = importlib.util.spec_from_file_location("figs", SCRIPTS / "make_main_figures.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load integrated figure module.")
    figs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(figs)
    cfg = figs.load_config(ROOT)
    integ = figs.read_integrated(ROOT)
    figs.write_main_result_tables(ROOT, cfg, integ)
    figs.figure_model_performance(ROOT, ROOT / "figures", integ)
    figs.figure_geometry(ROOT, ROOT / "figures", cfg, integ)
    figs.figure_improvements(ROOT, ROOT / "figures")
    figs.figure_prediction_examples(ROOT, ROOT / "figures", cfg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--make-figures", action="store_true", help="Regenerate manuscript result figures after evaluation.")
    args = parser.parse_args()
    module = load_training_module()
    cfg = read_config()
    device_name = cfg["training"].get("device", "cuda")
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)
    batch_size = int(cfg["training"].get("batch_size", 8))
    num_workers = int(cfg["training"].get("num_workers", 0))
    cell_size = float(cfg["rasterization"]["cell_size_m"])

    rows = []
    for train_variant in ["baseline", "coupled"]:
        rows.extend(evaluate_checkpoint(module, train_variant, device, batch_size, num_workers))
    df = add_labels_and_units(pd.DataFrame(rows), cell_size)
    summary = write_key_outputs(df)
    if args.make_figures:
        rebuild_figures()

    print(json.dumps({"device": str(device), **summary}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
