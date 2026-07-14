import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


COLORS = {
    "baseline": "#4C78A8",
    "coupled": "#F58518",
    "main": "#2F4B7C",
    "aux": "#8C8C8C",
}


def load_config(project_root: Path) -> dict:
    with (project_root / "configs" / "experiment_config.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def save_figure(fig: plt.Figure, figures_dir: Path, name: str) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    png_path = figures_dir / f"{name}.png"
    pdf_path = figures_dir / f"{name}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {png_path}")
    print(f"wrote {pdf_path}")


def style_axes(ax: plt.Axes) -> None:
    ax.grid(True, axis="y", color="#DADADA", linewidth=0.8, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def import_integrated_module(project_root: Path):
    script_path = project_root / "scripts" / "train_integrated_model.py"
    sys.path.insert(0, str(script_path.parent))
    spec = importlib.util.spec_from_file_location("integrated_model_module", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_integrated(project_root: Path) -> pd.DataFrame:
    frames = []
    for variant in ["baseline", "coupled"]:
        path = project_root / "results" / f"eval_integrated_spatiotemporal_trained_on_{variant}_seed42.csv"
        frames.append(pd.read_csv(path))
    df = pd.concat(frames, ignore_index=True)
    out = project_root / "results" / "integrated_spatiotemporal_seed42_eval_summary.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"wrote {out}")
    return df


def write_main_result_tables(project_root: Path, config: dict, integrated: pd.DataFrame) -> None:
    results_dir = project_root / "results"
    cell_size = float(config["rasterization"]["cell_size_m"])
    cell_area_ha = cell_size * cell_size / 10000.0

    key = integrated[integrated["split"] == "test"].copy()
    key["training_label_source"] = key["train_variant"].map({"baseline": "Original FARSITE", "coupled": "Coupled FARSITE"})
    key["evaluation_label_source"] = key["eval_variant"].map({"baseline": "Original FARSITE", "coupled": "Coupled FARSITE"})
    key["area_mae_ha"] = key["area_mae_pixels"] * cell_area_ha
    key["centroid_distance_m"] = key["centroid_distance_pixels"] * cell_size
    key["assd_m"] = key["assd_pixels"] * cell_size
    key["hausdorff95_m"] = key["hausdorff95_pixels"] * cell_size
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
    key_path = results_dir / "integrated_main_model_key_metrics.csv"
    key[key_cols].to_csv(key_path, index=False, encoding="utf-8-sig")
    print(f"wrote {key_path}")

    # Training summaries: best validation-IoU epoch and early-stopping endpoint.
    train_rows = []
    for variant in ["baseline", "coupled"]:
        hist_path = results_dir / f"training_history_integrated_spatiotemporal_{variant}_seed42.csv"
        hist = pd.read_csv(hist_path)
        best = hist.loc[hist["val_iou"].idxmax()].copy()
        final = hist.iloc[-1].copy()
        train_rows.append(
            {
                "train_variant": variant,
                "training_label_source": "Original FARSITE" if variant == "baseline" else "Coupled FARSITE",
                "epochs_run": int(final["epoch"]),
                "best_epoch": int(best["epoch"]),
                "best_val_f1": float(best["val_f1"]),
                "best_val_iou": float(best["val_iou"]),
                "best_val_auprc": float(best["val_auprc"]),
                "final_train_loss": float(final["train_loss"]),
                "final_learning_rate": float(final["learning_rate"]),
            }
        )
    train_path = results_dir / "integrated_main_model_training_summary.csv"
    pd.DataFrame(train_rows).to_csv(train_path, index=False, encoding="utf-8-sig")
    print(f"wrote {train_path}")

    same = key[key["train_variant"] == key["eval_variant"]].copy()
    original = same[same["train_variant"] == "baseline"].iloc[0]
    coupled = same[same["train_variant"] == "coupled"].iloc[0]
    rows = []
    for metric, direction in [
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
    ]:
        original_value = float(original[metric])
        coupled_value = float(coupled[metric])
        if direction == "higher":
            improvement = coupled_value - original_value
        else:
            improvement = original_value - coupled_value
        rows.append(
            {
                "metric": metric,
                "direction": direction,
                "original_trained_same_source": original_value,
                "coupled_trained_same_source": coupled_value,
                "improvement": improvement,
                "relative_improvement_percent": improvement / max(abs(original_value), 1e-8) * 100.0,
            }
        )
    improvement_path = results_dir / "integrated_main_model_improvements.csv"
    pd.DataFrame(rows).to_csv(improvement_path, index=False, encoding="utf-8-sig")
    print(f"wrote {improvement_path}")


def figure_model_performance(project_root: Path, figures_dir: Path, integrated: pd.DataFrame) -> None:
    aux = pd.read_csv(project_root / "results" / "seed_repeat_key_mean_std_metrics.csv")
    same = integrated[(integrated["split"] == "test") & (integrated["train_variant"] == integrated["eval_variant"])].copy()
    same["label"] = same["train_variant"].map({"baseline": "Original-trained", "coupled": "Coupled-trained"})

    metrics = [("f1", "F1"), ("iou", "IoU"), ("auprc", "AUPRC")]
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.2))
    for ax, (metric, title) in zip(axes, metrics):
        x_main = np.arange(2)
        main_values = [
            float(same[same["train_variant"] == "baseline"].iloc[0][metric]),
            float(same[same["train_variant"] == "coupled"].iloc[0][metric]),
        ]
        ax.bar(x_main, main_values, width=0.55, color=[COLORS["baseline"], COLORS["coupled"]], alpha=0.92)
        for i, v in enumerate(main_values):
            ax.text(i, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

        # Auxiliary baseline mean ranges shown as small markers for context.
        for j, model_name in enumerate(["convlstm", "temporal_unet"]):
            for k, train_data in enumerate(["baseline", "coupled"]):
                row = aux[
                    (aux["model"] == model_name)
                    & (aux["train_data"] == train_data)
                    & (aux["eval_data"] == train_data)
                    & (aux["split"] == "test")
                ].iloc[0]
                xpos = k + (-0.15 if model_name == "convlstm" else 0.15)
                marker = "o" if model_name == "convlstm" else "s"
                ax.errorbar(
                    xpos,
                    float(row[metric]),
                    yerr=float(row.get(f"{metric}_std", 0.0)),
                    fmt=marker,
                    color="#333333",
                    markersize=4,
                    capsize=2,
                    alpha=0.85,
                )

        ax.set_xticks(x_main)
        ax.set_xticklabels(["Original\nlabels", "Coupled\nlabels"])
        ax.set_ylim(0, 1.02)
        ax.set_title(title)
        style_axes(ax)
    axes[0].set_ylabel("Score")
    fig.suptitle("Integrated main-model performance with auxiliary baselines", fontsize=14, y=1.02)
    fig.text(0.5, -0.02, "Bars: integrated spatiotemporal network. Markers: ConvLSTM and Temporal U-Net auxiliary baselines.", ha="center", fontsize=8)
    fig.tight_layout()
    save_figure(fig, figures_dir, "fig04_model_performance")


def figure_geometry(project_root: Path, figures_dir: Path, config: dict, integrated: pd.DataFrame) -> None:
    cell_size = float(config["rasterization"]["cell_size_m"])
    cell_area_ha = cell_size * cell_size / 10000.0
    same = integrated[(integrated["split"] == "test") & (integrated["train_variant"] == integrated["eval_variant"])].copy()
    same["area_mae_ha"] = same["area_mae_pixels"] * cell_area_ha
    same["centroid_distance_m"] = same["centroid_distance_pixels"] * cell_size
    same["assd_m"] = same["assd_pixels"] * cell_size
    same["hausdorff95_m"] = same["hausdorff95_pixels"] * cell_size

    specs = [
        ("area_mae_ha", "Area MAE (ha)"),
        ("centroid_distance_m", "Centroid distance (m)"),
        ("assd_m", "ASSD (m)"),
        ("hausdorff95_m", "HD95 (m)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.0))
    for ax, (metric, title) in zip(axes.ravel(), specs):
        values = [
            float(same[same["train_variant"] == "baseline"].iloc[0][metric]),
            float(same[same["train_variant"] == "coupled"].iloc[0][metric]),
        ]
        ax.bar([0, 1], values, color=[COLORS["baseline"], COLORS["coupled"]], width=0.55, alpha=0.92)
        for i, v in enumerate(values):
            ax.text(i, v + max(values) * 0.025 + 1e-6, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Original\nlabels", "Coupled\nlabels"])
        ax.set_title(title)
        style_axes(ax)
    fig.suptitle("Integrated main-model geometric errors on the 150 m Fujian grid", fontsize=14, y=1.02)
    fig.tight_layout()
    save_figure(fig, figures_dir, "fig05_physical_geometry_errors")


def figure_improvements(project_root: Path, figures_dir: Path) -> None:
    main = pd.read_csv(project_root / "results" / "integrated_main_model_improvements.csv")
    aux_stats = pd.read_csv(project_root / "results" / "statistical_tests_key_metrics.csv")
    metric_labels = {
        "f1": "F1",
        "iou": "IoU",
        "auprc": "AUPRC",
        "area_relative_error": "Area rel. err.",
        "assd_pixels": "ASSD",
    }
    main_metrics = ["f1", "iou", "auprc", "area_relative_error", "assd_pixels"]
    main_subset = main.set_index("metric").loc[main_metrics].reset_index()
    aux_subset = aux_stats[
        (aux_stats["comparison_scope"] == "all_models_pooled")
        & (aux_stats["eval_type"] == "same_source_test")
        & (aux_stats["metric"].isin(main_metrics))
    ].copy()
    aux_subset["metric"] = pd.Categorical(aux_subset["metric"], categories=main_metrics, ordered=True)
    aux_subset = aux_subset.sort_values("metric")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    ax = axes[0]
    x = np.arange(len(main_subset))
    ax.bar(x, main_subset["improvement"], color="#59A14F", alpha=0.9)
    ax.axhline(0, color="#333333", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([metric_labels[m] for m in main_subset["metric"]], rotation=20, ha="right")
    ax.set_title("Integrated main model")
    ax.set_ylabel("Improvement after coupled-label training")
    style_axes(ax)

    ax = axes[1]
    x = np.arange(len(aux_subset))
    ax.bar(x, aux_subset["improvement_mean"], color="#8CD17D", alpha=0.9)
    ax.axhline(0, color="#333333", linewidth=1.0)
    for idx, p_value in enumerate(aux_subset["paired_t_p"]):
        ax.text(idx, aux_subset["improvement_mean"].iloc[idx], f"p={p_value:.2g}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([metric_labels[m] for m in aux_subset["metric"].astype(str)], rotation=20, ha="right")
    ax.set_title("Auxiliary baselines, paired repeated-seed test")
    style_axes(ax)

    fig.suptitle("Simulator-label improvement in main and auxiliary models", fontsize=14, y=1.02)
    fig.tight_layout()
    save_figure(fig, figures_dir, "fig06_statistical_improvements")


def choose_prediction_scenario(project_root: Path) -> str:
    log = pd.read_csv(project_root / "data" / "manifests" / "raster_dataset_log.csv")
    test = log[log["split"] == "test"].copy()
    pivot = test.pivot(index="scenario_id", columns="variant", values="final_burned_pixels").reset_index()
    pivot = pivot[(pivot["baseline"] >= 40) & (pivot["coupled"] >= 10)].copy()
    if pivot.empty:
        pivot = test.pivot(index="scenario_id", columns="variant", values="final_burned_pixels").reset_index()
    pivot["score"] = pivot["baseline"] + 2.0 * pivot["coupled"]
    return str(pivot.sort_values("score", ascending=False).iloc[0]["scenario_id"])


def make_integrated_input(npz_path: Path, history: int, start: int):
    with np.load(npz_path, allow_pickle=False) as data:
        fire = data["fire"].astype(np.float32)
        static = data["static"].astype(np.float32)
        env = data["env"].astype(np.float32)
    h, w = fire.shape[-2:]
    env_maps = np.repeat(env[:, None, None], h, axis=1)
    env_maps = np.repeat(env_maps, w, axis=2)
    valid = np.ones((1, h, w), dtype=np.float32)
    x_static = torch.from_numpy(np.concatenate([static, env_maps, valid], axis=0)[None, ...])
    x_dynamic = torch.from_numpy(fire[start : start + history, None, :, :][None, ...])
    history_masks = fire[start : start + history]
    target = fire[start + history]
    return x_static, x_dynamic, history_masks, target


@torch.no_grad()
def predict_integrated(project_root: Path, variant: str, x_static: torch.Tensor, x_dynamic: torch.Tensor, device: torch.device):
    module = import_integrated_module(project_root)
    ckpt = torch.load(project_root / "models" / f"integrated_spatiotemporal_trained_on_{variant}_seed42.pt", map_location=device)
    model = module.IntegratedSpatiotemporalFireNet(int(ckpt["static_channels"]), int(ckpt["hidden_channels"])).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    prob = torch.sigmoid(model(x_static.to(device), x_dynamic.to(device))).detach().cpu().numpy()[0, 0]
    return prob


def figure_prediction_examples(project_root: Path, figures_dir: Path, config: dict) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    history = int(config["simulation"]["history_frames"])
    scenario_id = choose_prediction_scenario(project_root)
    start = 21
    columns = ["History\n21 h", "History\n22 h", "History\n23 h", "Target\n24 h", "Pred. prob.", "Pred. mask"]
    variants = [("baseline", "Original-trained"), ("coupled", "Coupled-trained")]

    fig, axes = plt.subplots(2, len(columns), figsize=(13.5, 5.3))
    rows = []
    for row, (variant, label) in enumerate(variants):
        npz_path = project_root / "data" / "processed" / variant / f"{scenario_id}.npz"
        x_static, x_dynamic, history_masks, target = make_integrated_input(npz_path, history, start)
        prob = predict_integrated(project_root, variant, x_static, x_dynamic, device)
        pred = (prob >= 0.5).astype(np.float32)
        arrays = [history_masks[0], history_masks[1], history_masks[2], target, prob, pred]
        cmaps = ["inferno", "inferno", "inferno", "inferno", "viridis", "inferno"]
        rows.append(
            {
                "scenario_id": scenario_id,
                "variant": variant,
                "target_pixels": float(target.sum()),
                "pred_pixels": float(pred.sum()),
            }
        )
        for col, (arr, cmap) in enumerate(zip(arrays, cmaps)):
            ax = axes[row, col]
            ax.imshow(arr, cmap=cmap, vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(columns[col], fontsize=9)
            if col == 0:
                ax.set_ylabel(label, fontsize=10)
            if col in {3, 5}:
                ax.text(
                    0.02,
                    0.96,
                    f"{arr.sum():.0f} px",
                    transform=ax.transAxes,
                    va="top",
                    ha="left",
                    fontsize=7,
                    color="white",
                    bbox={"facecolor": "black", "alpha": 0.45, "pad": 2, "edgecolor": "none"},
                )
    fig.suptitle(f"Integrated main-model prediction example on test scenario {scenario_id}", fontsize=14, y=0.98)
    fig.tight_layout()
    save_figure(fig, figures_dir, "fig07_prediction_examples")
    out_path = project_root / "results" / "integrated_prediction_example_metrics.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args()

    project_root = Path(args.project_root)
    config = load_config(project_root)
    figures_dir = project_root / "figures"
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "figure.dpi": 120,
            "savefig.dpi": 300,
        }
    )

    integrated = read_integrated(project_root)
    write_main_result_tables(project_root, config, integrated)
    figure_model_performance(project_root, figures_dir, integrated)
    figure_geometry(project_root, figures_dir, config, integrated)
    figure_improvements(project_root, figures_dir)
    figure_prediction_examples(project_root, figures_dir, config)


if __name__ == "__main__":
    main()
