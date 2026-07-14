import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from metrics_utils import append_shape_metric_lists, summarize_shape_metric_lists


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class IntegratedFireDataset(Dataset):
    """Two-stream dataset: static/weather tensor and dynamic fire-mask sequence."""

    def __init__(self, project_root: Path, variant: str, split: str, history: int):
        self.project_root = project_root
        self.variant = variant
        self.split = split
        self.history = history
        self.items = []
        self.cache = {}

        paths = sorted((project_root / "data" / "processed" / variant).glob("fire_*.npz"))
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                case_split = str(data["split"])
                n_frames = int(data["fire"].shape[0])
            if case_split != split:
                continue
            for start in range(0, n_frames - history):
                self.items.append((path, start))

    def __len__(self):
        return len(self.items)

    def _load_case(self, path: Path):
        key = str(path)
        if key not in self.cache:
            with np.load(path, allow_pickle=False) as data:
                self.cache[key] = {
                    "fire": data["fire"].astype(np.float32),
                    "static": data["static"].astype(np.float32),
                    "env": data["env"].astype(np.float32),
                    "scenario_id": str(data["scenario_id"]),
                }
        return self.cache[key]

    def __getitem__(self, idx):
        path, start = self.items[idx]
        case = self._load_case(path)
        fire = case["fire"]
        static = case["static"]
        env = case["env"]

        h, w = fire.shape[-2:]
        env_maps = np.repeat(env[:, None, None], h, axis=1)
        env_maps = np.repeat(env_maps, w, axis=2)
        valid_mask = np.ones((1, h, w), dtype=np.float32)

        x_static = np.concatenate([static, env_maps, valid_mask], axis=0)
        x_dynamic = fire[start : start + self.history, None, :, :]
        y = fire[start + self.history : start + self.history + 1]
        return torch.from_numpy(x_static), torch.from_numpy(x_dynamic), torch.from_numpy(y)


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = max(1, min(8, out_channels // 4))
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class BCFFN(nn.Module):
    """Bottleneck convolutional feed-forward network from the framework figure."""

    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(max(1, min(8, channels // 4)), channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
        )
        self.norm = nn.GroupNorm(max(1, min(8, channels // 4)), channels)

    def forward(self, x):
        return self.norm(x + self.net(x))


class ConvLSTMCell(nn.Module):
    def __init__(self, input_channels: int, hidden_channels: int):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.gates = nn.Conv2d(input_channels + hidden_channels, 4 * hidden_channels, kernel_size=3, padding=1)

    def forward(self, x, state):
        h, c = state
        combined = torch.cat([x, h], dim=1)
        i, f, o, g = torch.chunk(self.gates(combined), 4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)
        c = f * c + i * g
        h = o * torch.tanh(c)
        return h, c


class SpatialChannelGatedAlignment(nn.Module):
    """Spatial-channel gated alignment used before temporal fusion."""

    def __init__(self, channels: int):
        super().__init__()
        self.offset_gate = nn.Conv2d(channels, 1, kernel_size=3, padding=1)
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.Conv2d(channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, max(4, channels // 4), kernel_size=1),
            nn.GELU(),
            nn.Conv2d(max(4, channels // 4), channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.norm = nn.GroupNorm(max(1, min(8, channels // 4)), channels)

    def forward(self, x):
        local_shift = torch.tanh(self.offset_gate(x))
        aligned = x + x * local_shift
        attended = aligned * self.spatial_gate(aligned) * self.channel_gate(aligned)
        return self.norm(x + attended)


class CrossAttentionFusion(nn.Module):
    """Dynamic queries attend to static/weather environmental constraints."""

    def __init__(self, channels: int, heads: int = 2, token_size: int = 6):
        super().__init__()
        self.token_size = token_size
        self.dynamic_proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.static_proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.value_proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.attn = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.out = nn.Conv2d(channels * 2, channels, kernel_size=1)
        self.norm = nn.GroupNorm(max(1, min(8, channels // 4)), channels)

    def _tokens(self, x):
        pooled = F.adaptive_avg_pool2d(x, (self.token_size, self.token_size))
        return pooled.flatten(2).transpose(1, 2), pooled.shape[-2:]

    def forward(self, dynamic_h, static_feat):
        q, spatial = self._tokens(self.dynamic_proj(dynamic_h))
        k, _ = self._tokens(self.static_proj(static_feat))
        v, _ = self._tokens(self.value_proj(static_feat))
        fused_tokens, _ = self.attn(q, k, v, need_weights=False)
        b, n, c = fused_tokens.shape
        fused_low = fused_tokens.transpose(1, 2).reshape(b, c, spatial[0], spatial[1])
        fused = F.interpolate(fused_low, size=dynamic_h.shape[-2:], mode="bilinear", align_corners=False)
        out = self.out(torch.cat([dynamic_h, fused], dim=1))
        return self.norm(dynamic_h + out)


class PredictionDecoder(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.enc1 = DoubleConv(channels, channels)
        self.enc2 = DoubleConv(channels, channels * 2)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(channels * 2, channels * 4)
        self.up2 = nn.ConvTranspose2d(channels * 4, channels * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(channels * 4, channels * 2)
        self.up1 = nn.ConvTranspose2d(channels * 2, channels, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(channels * 2, channels)
        self.prediction_head = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(max(1, min(8, channels // 4)), channels),
            nn.GELU(),
            nn.Conv2d(channels, 1, kernel_size=1),
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        b = self.bottleneck(self.pool(e2))
        d2 = self.up2(b)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.prediction_head(d1)


class IntegratedSpatiotemporalFireNet(nn.Module):
    def __init__(self, static_channels: int, hidden_channels: int = 16):
        super().__init__()
        self.static_encoder = nn.Sequential(
            DoubleConv(static_channels, hidden_channels),
            BCFFN(hidden_channels),
        )
        self.dynamic_cell = ConvLSTMCell(1, hidden_channels)
        self.self_attention = SpatialChannelGatedAlignment(hidden_channels)
        self.dynamic_ffn = BCFFN(hidden_channels)
        self.cross_attention = CrossAttentionFusion(hidden_channels)
        self.decoder = PredictionDecoder(hidden_channels)

    def forward(self, x_static, x_dynamic):
        b, t, _, h, w = x_dynamic.shape
        static_feat = self.static_encoder(x_static)
        hidden = x_dynamic.new_zeros((b, static_feat.shape[1], h, w))
        cell = x_dynamic.new_zeros((b, static_feat.shape[1], h, w))
        for step in range(t):
            hidden, cell = self.dynamic_cell(x_dynamic[:, step], (hidden, cell))
            hidden = self.self_attention(hidden)
            hidden = self.dynamic_ffn(hidden)
        fused = self.cross_attention(hidden, static_feat)
        return self.decoder(fused)


def dice_loss(logits, target, eps=1e-6):
    prob = torch.sigmoid(logits)
    inter = (prob * target).sum(dim=(1, 2, 3))
    union = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return 1.0 - ((2.0 * inter + eps) / (union + eps)).mean()


def train_one_epoch(model, loader, optimizer, device, scaler=None, use_amp: bool = False):
    model.train()
    total = 0.0
    criterion = nn.BCEWithLogitsLoss()
    for x_static, x_dynamic, y in loader:
        x_static = x_static.to(device)
        x_dynamic = x_dynamic.to(device)
        y = y.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(x_static, x_dynamic)
            loss = criterion(logits, y) + dice_loss(logits, y)
        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        total += float(loss.item()) * x_static.size(0)
    return total / max(len(loader.dataset), 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    tp = fp = fn = tn = 0.0
    area_abs = []
    shape_metric_lists = {}
    y_true_all = []
    y_prob_all = []
    for x_static, x_dynamic, y in loader:
        x_static = x_static.to(device)
        x_dynamic = x_dynamic.to(device)
        y = y.to(device)
        logits = model(x_static, x_dynamic)
        prob = torch.sigmoid(logits)
        pred = (prob >= 0.5).float()
        tp += float((pred * y).sum().item())
        fp += float((pred * (1.0 - y)).sum().item())
        fn += float(((1.0 - pred) * y).sum().item())
        tn += float(((1.0 - pred) * (1.0 - y)).sum().item())
        area_abs.extend(torch.abs(pred.sum(dim=(1, 2, 3)) - y.sum(dim=(1, 2, 3))).cpu().numpy().tolist())
        append_shape_metric_lists(shape_metric_lists, pred, y)
        y_true_all.append(y.detach().cpu().numpy().reshape(-1).astype(np.uint8))
        y_prob_all.append(prob.detach().cpu().numpy().reshape(-1).astype(np.float32))
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)
    y_true = np.concatenate(y_true_all)
    y_prob = np.concatenate(y_prob_all)
    auprc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")
    shape_metrics = summarize_shape_metric_lists(shape_metric_lists)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "auprc": auprc,
        "area_mae_pixels": float(np.mean(area_abs)) if area_abs else 0.0,
        "area_relative_error": shape_metrics.get("area_relative_error", 0.0),
        "centroid_distance_pixels": shape_metrics.get("centroid_distance_pixels", 0.0),
        "assd_pixels": shape_metrics.get("assd_pixels", 0.0),
        "hausdorff95_pixels": shape_metrics.get("hausdorff95_pixels", 0.0),
        "hausdorff_pixels": shape_metrics.get("hausdorff_pixels", 0.0),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def make_loader(project_root, variant, split, history, batch_size, num_workers, shuffle):
    ds = IntegratedFireDataset(project_root, variant, split, history)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


def make_limited_loader(project_root, variant, split, history, batch_size, num_workers, shuffle, max_samples=None):
    ds = IntegratedFireDataset(project_root, variant, split, history)
    if max_samples is not None and max_samples > 0 and len(ds) > max_samples:
        ds = Subset(ds, list(range(max_samples)))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


def infer_static_channels(project_root: Path, variant: str) -> int:
    first = next((project_root / "data" / "processed" / variant).glob("fire_*.npz"))
    with np.load(first, allow_pickle=False) as data:
        return int(data["static"].shape[0]) + int(data["env"].shape[0]) + 1


def main():
    parser = argparse.ArgumentParser()
    default_config = Path(__file__).resolve().parents[1] / "configs" / "experiment_config.json"
    parser.add_argument("--config", default=str(default_config))
    parser.add_argument("--train-variant", choices=["coupled", "baseline"], required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tagged-output", action="store_true")
    parser.add_argument("--device", default=None, help="Training device, e.g. cuda, cuda:0, or cpu.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    configured_root = Path(config.get("project_root", ".."))
    project_root = configured_root if configured_root.is_absolute() else (config_path.parent / configured_root).resolve()
    history = int(config["simulation"]["history_frames"])
    batch_size = int(args.batch_size or config["training"]["batch_size"])
    epochs = int(args.epochs or config["training"]["epochs"])
    num_workers = int(config["training"]["num_workers"])
    device_name = args.device or config["training"]["device"]
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but the installed PyTorch build cannot access CUDA.")
    device = torch.device(device_name)
    hidden = int(config["training"]["hidden_channels"])

    static_channels = infer_static_channels(project_root, args.train_variant)
    model = IntegratedSpatiotemporalFireNet(static_channels, hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["training"]["learning_rate"]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=max(3, args.patience // 4),
        min_lr=1e-5,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    train_loader = make_limited_loader(
        project_root,
        args.train_variant,
        "train",
        history,
        batch_size,
        num_workers,
        True,
        args.max_train_samples,
    )
    val_loader = make_limited_loader(
        project_root,
        args.train_variant,
        "val",
        history,
        batch_size,
        num_workers,
        False,
        args.max_eval_samples,
    )

    model_dir = project_root / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_seed{args.seed}" if args.tagged_output else ""
    model_path = model_dir / f"integrated_spatiotemporal_trained_on_{args.train_variant}{tag}.pt"
    best_iou = -1.0
    best_epoch = 0
    stale_epochs = 0
    history_rows = []

    for epoch in range(1, epochs + 1):
        loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            scaler=scaler,
            use_amp=args.amp and device.type == "cuda",
        )
        val_metrics = evaluate(model, val_loader, device)
        scheduler.step(val_metrics["iou"])
        row = {
            "model": "integrated_spatiotemporal",
            "epoch": epoch,
            "seed": args.seed,
            "train_variant": args.train_variant,
            "train_loss": loss,
            "learning_rate": optimizer.param_groups[0]["lr"],
            **{f"val_{k}": v for k, v in val_metrics.items() if k not in {"tp", "fp", "fn", "tn"}},
        }
        history_rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
        if val_metrics["iou"] > best_iou + args.min_delta:
            best_iou = val_metrics["iou"]
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "static_channels": static_channels,
                    "history": history,
                    "hidden_channels": hidden,
                    "best_epoch": best_epoch,
                    "best_val_iou": best_iou,
                    "config": config,
                },
                model_path,
            )
        else:
            stale_epochs += 1
        if args.patience > 0 and stale_epochs >= args.patience:
            print(json.dumps({"early_stop": True, "epoch": epoch, "best_epoch": best_epoch, "best_val_iou": best_iou}))
            break

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    eval_rows = []
    for eval_variant in ["baseline", "coupled"]:
        for split in ["val", "test"]:
            loader = make_limited_loader(
                project_root,
                eval_variant,
                split,
                history,
                batch_size,
                num_workers,
                False,
                args.max_eval_samples,
            )
            metrics = evaluate(model, loader, device)
            eval_rows.append(
                {
                    "model": "integrated_spatiotemporal",
                    "train_variant": args.train_variant,
                    "seed": args.seed,
                    "eval_variant": eval_variant,
                    "split": split,
                    "samples": len(loader.dataset),
                    **{k: v for k, v in metrics.items() if k not in {"tp", "fp", "fn", "tn"}},
                }
            )

    results_dir = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    history_path = results_dir / f"training_history_integrated_spatiotemporal_{args.train_variant}{tag}.csv"
    eval_path = results_dir / f"eval_integrated_spatiotemporal_trained_on_{args.train_variant}{tag}.csv"
    pd.DataFrame(history_rows).to_csv(history_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(eval_rows).to_csv(eval_path, index=False, encoding="utf-8-sig")
    print(pd.DataFrame(eval_rows).to_string(index=False))
    print(f"wrote {model_path}")
    print(f"wrote {history_path}")
    print(f"wrote {eval_path}")


if __name__ == "__main__":
    main()
