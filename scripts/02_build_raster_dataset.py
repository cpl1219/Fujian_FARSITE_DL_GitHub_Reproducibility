import argparse
import json
import os
from pathlib import Path

DEFAULT_PROJ_LIB = Path("C:/Users/lenovo/AppData/Roaming/Python/Python311/site-packages/pyproj/proj_dir/share/proj")
DEFAULT_GDAL_DATA = Path("D:/anaconda/anaconda3/Library/share/gdal")

current_proj = Path(os.environ.get("PROJ_LIB", ""))
if (not current_proj.exists() or not (current_proj / "proj.db").exists()) and DEFAULT_PROJ_LIB.exists():
    os.environ["PROJ_LIB"] = str(DEFAULT_PROJ_LIB)
current_gdal = Path(os.environ.get("GDAL_DATA", ""))
if (not current_gdal.exists()) and DEFAULT_GDAL_DATA.exists():
    os.environ["GDAL_DATA"] = str(DEFAULT_GDAL_DATA)

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.warp import reproject


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def patch_transform(lon: float, lat: float, size: int, cell_size: float, dst_crs: str) -> Affine:
    transformer = Transformer.from_crs("EPSG:4326", dst_crs, always_xy=True)
    x, y = transformer.transform(lon, lat)
    half = size * cell_size / 2.0
    return Affine(cell_size, 0.0, x - half, 0.0, -cell_size, y + half)


def reproject_band(src_path: Path, dst_transform: Affine, dst_crs: str, size: int, resampling: Resampling) -> np.ndarray:
    out = np.zeros((size, size), dtype=np.float32)
    with rasterio.open(src_path) as src:
        nodata = src.nodata
        reproject(
            source=rasterio.band(src, 1),
            destination=out,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=nodata,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=np.nan,
            resampling=resampling,
        )
    return out


def robust_norm(arr: np.ndarray) -> np.ndarray:
    valid = np.isfinite(arr)
    if not np.any(valid):
        return np.zeros_like(arr, dtype=np.float32)
    lo, hi = np.nanpercentile(arr[valid], [2, 98])
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    out = (arr - lo) / (hi - lo)
    return np.clip(np.nan_to_num(out, nan=0.0), 0.0, 1.0).astype(np.float32)


def static_channels(config: dict, dst_transform: Affine, dst_crs: str, size: int, cell_size: float) -> np.ndarray:
    dem = reproject_band(Path(config["source_data"]["dem"]), dst_transform, dst_crs, size, Resampling.bilinear)
    fuel = reproject_band(Path(config["source_data"]["fuel"]), dst_transform, dst_crs, size, Resampling.nearest)
    landcover = reproject_band(Path(config["source_data"]["landcover"]), dst_transform, dst_crs, size, Resampling.nearest)

    dem_filled = np.nan_to_num(dem, nan=np.nanmedian(dem[np.isfinite(dem)]) if np.any(np.isfinite(dem)) else 0.0)
    gy, gx = np.gradient(dem_filled, cell_size, cell_size)
    slope = np.degrees(np.arctan(np.sqrt(gx * gx + gy * gy)))
    aspect = np.arctan2(-gx, gy)

    fuel = np.nan_to_num(fuel, nan=0.0)
    fuel[fuel >= 250] = 0
    landcover = np.nan_to_num(landcover, nan=0.0)
    landcover[landcover >= 250] = 0

    channels = np.stack(
        [
            robust_norm(dem),
            np.clip(slope / 60.0, 0.0, 1.0).astype(np.float32),
            np.sin(aspect).astype(np.float32),
            np.cos(aspect).astype(np.float32),
            np.clip(fuel / 200.0, 0.0, 1.0).astype(np.float32),
            np.clip(landcover / 200.0, 0.0, 1.0).astype(np.float32),
        ],
        axis=0,
    )
    return channels.astype(np.float16)


def clean_geometries(gdf: gpd.GeoDataFrame):
    geoms = []
    for geom in gdf.geometry:
        if geom is None or geom.is_empty:
            continue
        if not geom.is_valid:
            geom = geom.buffer(0)
        if geom is not None and not geom.is_empty:
            geoms.append(geom)
    return geoms


def fire_sequence(perimeter_path: Path, dst_transform: Affine, dst_crs: str, size: int, frames: list[int]) -> np.ndarray:
    gdf = gpd.read_file(perimeter_path)
    if gdf.crs is None:
        gdf = gdf.set_crs(dst_crs, allow_override=True)
    else:
        gdf = gdf.to_crs(dst_crs)
    gdf = gdf[gdf.geometry.notna()].copy()
    gdf["Elapsed_Mi"] = pd.to_numeric(gdf["Elapsed_Mi"], errors="coerce")
    gdf = gdf.dropna(subset=["Elapsed_Mi"])

    seq = np.zeros((len(frames), size, size), dtype=np.uint8)
    center = size // 2
    seq[0, center, center] = 1

    elapsed_values = sorted(gdf["Elapsed_Mi"].unique().tolist())
    for i, frame in enumerate(frames[1:], start=1):
        available = [v for v in elapsed_values if v <= frame]
        if not available:
            seq[i, center, center] = 1
            continue
        elapsed = max(available)
        geoms = clean_geometries(gdf[gdf["Elapsed_Mi"] == elapsed])
        if not geoms:
            seq[i, center, center] = 1
            continue
        seq[i] = rasterize(
            [(geom, 1) for geom in geoms],
            out_shape=(size, size),
            transform=dst_transform,
            fill=0,
            dtype="uint8",
            all_touched=True,
        )
    return seq


def env_vector(row: pd.Series) -> np.ndarray:
    direction = np.deg2rad(float(row["wind_direction"]))
    values = [
        float(row["wind_speed"]) / 10.0,
        np.sin(direction),
        np.cos(direction),
        float(row["fuel_moisture_1h"]) / 100.0,
        float(row["fuel_moisture_10h"]) / 100.0,
        float(row["fuel_moisture_100h"]) / 100.0,
        float(row["fuel_moisture_live_herb"]) / 200.0,
        float(row["fuel_moisture_live_woody"]) / 200.0,
        float(row["foliar_moisture"]) / 200.0,
    ]
    return np.asarray(values, dtype=np.float32)


def save_case(out_path: Path, row: pd.Series, variant: str, perimeter_path: Path, config: dict) -> dict:
    size = int(config["rasterization"]["patch_size"])
    cell_size = float(config["rasterization"]["cell_size_m"])
    dst_crs = config["rasterization"]["assume_perimeter_crs"]
    frames = list(range(0, int(config["simulation"]["duration_hours"]) * 60 + 1, int(config["simulation"]["frame_interval_minutes"])))
    transform = patch_transform(float(row["lon"]), float(row["lat"]), size, cell_size, dst_crs)

    static = static_channels(config, transform, dst_crs, size, cell_size)
    fire = fire_sequence(perimeter_path, transform, dst_crs, size, frames)
    env = env_vector(row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        fire=fire,
        static=static,
        env=env,
        frames=np.asarray(frames, dtype=np.int16),
        scenario_id=row["scenario_id"],
        variant=variant,
        split=row["split"],
        lon=float(row["lon"]),
        lat=float(row["lat"]),
        transform=np.asarray(transform.to_gdal(), dtype=np.float64),
        crs=dst_crs,
    )
    burned = fire.reshape(fire.shape[0], -1).sum(axis=1)
    return {
        "scenario_id": row["scenario_id"],
        "variant": variant,
        "split": row["split"],
        "npz": str(out_path),
        "final_burned_pixels": int(burned[-1]),
        "max_burned_pixels": int(burned.max()),
        "nonempty_frames": int((burned > 0).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    repository_root = Path(__file__).resolve().parents[1]
    parser.add_argument("--config", default=str(repository_root / "configs" / "raw_data_template.json"))
    parser.add_argument("--manifest", default=str(repository_root / "data" / "manifests" / "paired_farsite_manifest.csv"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--only-missing", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    configured_root = Path(config.get("project_root", ".."))
    project_root = configured_root if configured_root.is_absolute() else (config_path.parent / configured_root).resolve()
    for key in ("dem", "fuel", "landcover"):
        value = Path(config["source_data"][key])
        if not value.is_absolute():
            config["source_data"][key] = str((project_root / value).resolve())
    manifest = pd.read_csv(args.manifest)
    manifest = manifest[manifest["coupled_exists"] & manifest["baseline_exists"]].copy()
    if args.limit:
        manifest = manifest.head(args.limit).copy()

    records = []
    for idx, row in manifest.iterrows():
        for variant, col in [("coupled", "coupled_perimeter"), ("baseline", "baseline_perimeter")]:
            out_path = project_root / "data" / "processed" / variant / f"{row['scenario_id']}.npz"
            if args.only_missing and out_path.exists():
                continue
            try:
                rec = save_case(out_path, row, variant, Path(row[col]), config)
                records.append(rec)
                print(f"[ok] {variant} {row['scenario_id']} final_pixels={rec['final_burned_pixels']}")
            except Exception as exc:
                records.append(
                    {
                        "scenario_id": row["scenario_id"],
                        "variant": variant,
                        "split": row["split"],
                        "npz": str(out_path),
                        "error": repr(exc),
                    }
                )
                print(f"[error] {variant} {row['scenario_id']} {exc!r}")

    log_path = project_root / "data" / "manifests" / "raster_dataset_log.csv"
    pd.DataFrame(records).to_csv(log_path, index=False, encoding="utf-8-sig")
    print(f"wrote {log_path}")


if __name__ == "__main__":
    main()
