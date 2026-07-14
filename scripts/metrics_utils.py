import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def _surface(mask: np.ndarray) -> np.ndarray:
    mask = mask.astype(bool)
    if not mask.any():
        return mask
    eroded = binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)
    return mask ^ eroded


def _empty_distance(shape: tuple[int, int]) -> float:
    return float(np.hypot(shape[0], shape[1]))


def surface_distances(pred: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pred = pred.astype(bool)
    target = target.astype(bool)
    if not pred.any() and not target.any():
        return np.asarray([0.0], dtype=np.float32), np.asarray([0.0], dtype=np.float32)
    if not pred.any() or not target.any():
        d = _empty_distance(pred.shape)
        return np.asarray([d], dtype=np.float32), np.asarray([d], dtype=np.float32)

    pred_surface = _surface(pred)
    target_surface = _surface(target)
    dt_target = distance_transform_edt(~target_surface)
    dt_pred = distance_transform_edt(~pred_surface)
    pred_to_target = dt_target[pred_surface]
    target_to_pred = dt_pred[target_surface]
    if pred_to_target.size == 0:
        pred_to_target = np.asarray([0.0], dtype=np.float32)
    if target_to_pred.size == 0:
        target_to_pred = np.asarray([0.0], dtype=np.float32)
    return pred_to_target.astype(np.float32), target_to_pred.astype(np.float32)


def sample_shape_metrics(pred: np.ndarray, target: np.ndarray) -> dict:
    pred = np.squeeze(pred).astype(bool)
    target = np.squeeze(target).astype(bool)
    pred_area = float(pred.sum())
    target_area = float(target.sum())
    area_abs = abs(pred_area - target_area)
    area_rel = area_abs / max(target_area, 1.0)

    d1, d2 = surface_distances(pred, target)
    all_dist = np.concatenate([d1, d2])
    if pred.any() and target.any():
        pred_coords = np.argwhere(pred)
        target_coords = np.argwhere(target)
        centroid_distance = float(np.linalg.norm(pred_coords.mean(axis=0) - target_coords.mean(axis=0)))
    elif not pred.any() and not target.any():
        centroid_distance = 0.0
    else:
        centroid_distance = _empty_distance(pred.shape)
    return {
        "area_abs_pixels": area_abs,
        "area_relative_error": area_rel,
        "centroid_distance_pixels": centroid_distance,
        "assd_pixels": float((d1.mean() + d2.mean()) / 2.0),
        "hausdorff95_pixels": float(np.percentile(all_dist, 95)),
        "hausdorff_pixels": float(all_dist.max()),
    }


def batch_shape_metrics(pred_batch, target_batch) -> dict:
    pred_np = pred_batch.detach().cpu().numpy() if hasattr(pred_batch, "detach") else np.asarray(pred_batch)
    target_np = target_batch.detach().cpu().numpy() if hasattr(target_batch, "detach") else np.asarray(target_batch)

    rows = []
    for pred, target in zip(pred_np, target_np):
        rows.append(sample_shape_metrics(pred, target))
    if not rows:
        return {
            "area_relative_error": 0.0,
            "assd_pixels": 0.0,
            "hausdorff95_pixels": 0.0,
            "hausdorff_pixels": 0.0,
        }
    keys = rows[0].keys()
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def append_shape_metric_lists(metric_lists: dict, pred_batch, target_batch) -> None:
    pred_np = pred_batch.detach().cpu().numpy() if hasattr(pred_batch, "detach") else np.asarray(pred_batch)
    target_np = target_batch.detach().cpu().numpy() if hasattr(target_batch, "detach") else np.asarray(target_batch)
    for pred, target in zip(pred_np, target_np):
        row = sample_shape_metrics(pred, target)
        for key, value in row.items():
            metric_lists.setdefault(key, []).append(value)


def summarize_shape_metric_lists(metric_lists: dict) -> dict:
    return {key: float(np.mean(values)) if values else 0.0 for key, values in metric_lists.items()}
