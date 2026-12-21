"""
Shared geospatial analytics, serialization, and export helpers for kyth.
Used by the FastAPI web server (and compatible with Streamlit views).
"""

from collections import OrderedDict
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple
from zipfile import ZIP_DEFLATED, ZipFile
import json

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image

from src.utils.config import config


ASSETS_DIR = config.DATA_DIR / "benchmark_assets"
DEMO_DIR = config.DATA_DIR / "demo_samples"


def latest_area_column(summary_df: pd.DataFrame) -> Optional[str]:
    """Identifies the most recent epoch surface-area column in a lake summary dataframe."""
    if "area_2022_sqkm" in summary_df.columns:
        return "area_2022_sqkm"
    epoch_cols = [
        c for c in summary_df.columns
        if str(c).startswith("area_") and str(c).endswith("_sqkm") and "change" not in str(c)
    ]
    if epoch_cols:
        return epoch_cols[-1]
    return "area_sqkm" if "area_sqkm" in summary_df.columns else None


def earliest_area_column(summary_df: pd.DataFrame) -> Optional[str]:
    """Identifies the baseline epoch surface-area column in a lake summary dataframe."""
    if "area_2016_sqkm" in summary_df.columns:
        return "area_2016_sqkm"
    epoch_cols = [
        c for c in summary_df.columns
        if str(c).startswith("area_") and str(c).endswith("_sqkm") and "change" not in str(c)
    ]
    if len(epoch_cols) >= 2:
        return epoch_cols[0]
    return None


def enrich_with_screening_priorities(summary_df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds transparent triage metrics (screening_score, screening_priority, recommended_action).
    Note: Decision-support prioritisation only — not a deterministic GLOF hazard forecast.
    """
    if summary_df is None or summary_df.empty:
        return pd.DataFrame()

    working = summary_df.copy()
    if "status" not in working.columns:
        working["status"] = "Detected"

    latest_col = latest_area_column(working)
    earliest_col = earliest_area_column(working)

    working["area_t1_sqkm"] = (
        pd.to_numeric(working[earliest_col], errors="coerce").fillna(0.0)
        if earliest_col
        else 0.0
    )
    working["area_t2_sqkm"] = (
        pd.to_numeric(working[latest_col], errors="coerce").fillna(0.0)
        if latest_col
        else 0.0
    )
    working["area_change_sqkm"] = (
        pd.to_numeric(working["area_change_sqkm"], errors="coerce").fillna(0.0)
        if "area_change_sqkm" in working.columns
        else 0.0
    )
    working["area_change_pct"] = (
        pd.to_numeric(working["area_change_pct"], errors="coerce").fillna(0.0)
        if "area_change_pct" in working.columns
        else 0.0
    )

    newly_formed = working["status"].eq("Newly Formed").astype(int)
    drained = working["status"].eq("Drained").astype(int)
    growth = working["area_change_pct"].clip(lower=0, upper=100)
    effective_area = np.maximum(working["area_t2_sqkm"], working["area_t1_sqkm"])

    raw_score = (
        20
        + newly_formed * 25
        + growth * 0.35
        + effective_area.clip(lower=0, upper=2.0) * 10
        - drained * 10
    )
    working["screening_score"] = np.clip(raw_score, 0, 100).round().astype(int)
    working["screening_priority"] = pd.cut(
        working["screening_score"],
        bins=[-1, 44, 69, 100],
        labels=["Routine", "Watch", "High"],
    ).astype(str)
    working["recommended_action"] = working["screening_priority"].map(
        {
            "High": "Review imagery & terrain context",
            "Watch": "Track at next satellite pass",
            "Routine": "Retain in regional inventory",
        }
    )
    return working


def to_wgs84(gdf: Optional[gpd.GeoDataFrame]) -> Optional[gpd.GeoDataFrame]:
    """Reprojects GeoDataFrame to EPSG:4326 when a valid CRS is present."""
    if gdf is None or len(gdf) == 0:
        return gdf
    try:
        if gdf.crs is not None and str(gdf.crs).upper() != "EPSG:4326":
            return gdf.to_crs(epsg=4326)
    except Exception:
        return gdf
    return gdf


def check_geodetic_validity(gdf: Optional[gpd.GeoDataFrame]) -> Tuple[bool, float, float]:
    """Checks whether geometries contain valid Earth coordinates (lon/lat degrees)."""
    if gdf is None or gdf.empty:
        return False, 36.58, 74.65
    try:
        wgs = to_wgs84(gdf)
        if wgs is None or wgs.empty:
            return False, 36.58, 74.65
        bounds = wgs.geometry.bounds
        xs = (bounds["minx"] + bounds["maxx"]) * 0.5
        ys = (bounds["miny"] + bounds["maxy"]) * 0.5
        xs = xs.dropna()
        ys = ys.dropna()
        if xs.empty or ys.empty:
            return False, 36.58, 74.65
        cx = float(xs.mean())
        cy = float(ys.mean())
        valid = (-90.0 <= cy <= 90.0) and (-180.0 <= cx <= 180.0) and (abs(cx) > 0.05 or abs(cy) > 0.05)
        if valid and wgs.crs is not None:
            return True, round(cy, 5), round(cx, 5)
        # Benchmark GeoJSONs might omit explicit CRS string while still in WGS84 degrees
        if valid and max(abs(xs.max() - xs.min()), abs(ys.max() - ys.min())) < 10.0:
            return True, round(cy, 5), round(cx, 5)
    except Exception:
        pass
    return False, 36.58, 74.65


def gdf_to_geojson_dict(gdf: Optional[gpd.GeoDataFrame]) -> Optional[Dict[str, Any]]:
    """Serializes a GeoDataFrame safely to a GeoJSON FeatureCollection dict."""
    if gdf is None or gdf.empty:
        return None
    try:
        wgs = to_wgs84(gdf)
        return json.loads(wgs.to_json())
    except Exception:
        return None


def build_shapefile_zip(gdf: Optional[gpd.GeoDataFrame]) -> Optional[bytes]:
    """Builds a portable ESRI Shapefile ZIP archive with <=10 char GIS field names."""
    if gdf is None or gdf.empty:
        return None
    try:
        with TemporaryDirectory() as directory:
            output_path = Path(directory) / "lake_change_classified.shp"
            export_gdf = to_wgs84(gdf).copy()
            if export_gdf.crs is None:
                export_gdf.set_crs("EPSG:4326", inplace=True)

            clean_cols: Dict[str, str] = {}
            used_names = set()
            for col in export_gdf.columns:
                if col == "geometry":
                    continue
                col_l = str(col).lower()
                if "status" in col_l and "code" in col_l:
                    name = "stat_code"
                elif "status" in col_l:
                    name = "status"
                elif "change" in col_l and "pct" in col_l:
                    name = "chg_pct"
                elif "change" in col_l:
                    name = "chg_km2"
                elif "iou" in col_l:
                    name = "match_iou"
                elif "lon" in col_l:
                    name = "cent_lon"
                elif "lat" in col_l:
                    name = "cent_lat"
                elif "area" in col_l:
                    digits = "".join(ch for ch in col_l if ch.isdigit())
                    name = f"area_{digits[:5]}" if digits else "area_km2"
                else:
                    name = col_l[:10]

                base_name = name[:8]
                counter = 1
                final_name = name[:10]
                while final_name in used_names:
                    final_name = f"{base_name}_{counter}"[:10]
                    counter += 1
                used_names.add(final_name)
                clean_cols[col] = final_name

            export_gdf.rename(columns=clean_cols, inplace=True)
            export_gdf.to_file(output_path, driver="ESRI Shapefile")
            buffer = BytesIO()
            with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
                for file_path in Path(directory).iterdir():
                    archive.write(file_path, file_path.name)
                mapping_text = "\n".join(f"{v} <- {k}" for k, v in clean_cols.items())
                archive.writestr(
                    "README.txt",
                    "kyth Shapefile Field Aliases\n"
                    "=======================================\n"
                    f"{mapping_text}\n",
                )
            return buffer.getvalue()
    except Exception:
        return None


def encode_rgb_jpeg(arr: np.ndarray, quality: int = 92) -> bytes:
    """Encodes an RGB uint8 numpy array or PIL Image to JPEG bytes."""
    if isinstance(arr, Image.Image):
        buf = BytesIO()
        arr.convert("RGB").save(buf, format="JPEG", quality=quality)
        return buf.getvalue()
    img = np.asarray(arr)
    if img.dtype != np.uint8:
        img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    pil = Image.fromarray(img).convert("RGB")
    buf = BytesIO()
    pil.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def create_prob_heatmap_rgb(prob_map: np.ndarray, base_rgb: np.ndarray) -> np.ndarray:
    """Blends a U-Net water probability map with the base scene using a crisp scientific colormap."""
    prob_u8 = np.clip(prob_map * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(prob_u8, cv2.COLORMAP_VIRIDIS)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    base = base_rgb.copy()
    if base.dtype != np.uint8:
        base = np.clip(base * 255.0, 0, 255).astype(np.uint8)
    if heat_rgb.shape[:2] != base.shape[:2]:
        heat_rgb = cv2.resize(heat_rgb, (base.shape[1], base.shape[0]))
    return cv2.addWeighted(base, 0.45, heat_rgb, 0.55, 0)


def compute_kpis(summary_df: pd.DataFrame) -> Dict[str, Any]:
    """Computes dashboard KPI metrics from a lake summary dataframe."""
    if summary_df is None or summary_df.empty:
        return {
            "total_lakes": 0,
            "newly_formed": 0,
            "survived": 0,
            "drained": 0,
            "detected_only": 0,
            "water_increase_sqkm": 0.0,
            "area_decrease_sqkm": 0.0,
            "net_change_sqkm": 0.0,
            "net_change_pct": 0.0,
            "total_area_t1_sqkm": 0.0,
            "total_area_t2_sqkm": 0.0,
        }

    counts = summary_df["status"].value_counts().to_dict() if "status" in summary_df.columns else {}
    t1_total = float(summary_df["area_t1_sqkm"].sum()) if "area_t1_sqkm" in summary_df.columns else 0.0
    t2_total = float(summary_df["area_t2_sqkm"].sum()) if "area_t2_sqkm" in summary_df.columns else 0.0

    if "area_change_sqkm" in summary_df.columns:
        chg = summary_df["area_change_sqkm"]
        inc = float(chg[chg > 0].sum())
        dec = float(chg[chg < 0].sum())
        net = inc + dec
    else:
        inc = t2_total
        dec = 0.0
        net = t2_total

    net_pct = (net / (t1_total + 1e-6)) * 100.0 if t1_total > 0 else (100.0 if t2_total > 0 and counts.get("Detected", 0) == 0 else 0.0)

    return {
        "total_lakes": int(len(summary_df)),
        "newly_formed": int(counts.get("Newly Formed", 0)),
        "survived": int(counts.get("Survived", 0)),
        "drained": int(counts.get("Drained", 0)),
        "detected_only": int(counts.get("Detected", 0)),
        "water_increase_sqkm": round(inc, 4),
        "area_decrease_sqkm": round(dec, 4),
        "net_change_sqkm": round(net, 4),
        "net_change_pct": round(net_pct, 1),
        "total_area_t1_sqkm": round(t1_total, 4),
        "total_area_t2_sqkm": round(t2_total, 4),
    }


def serialize_records(enriched_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Serializes enriched summary dataframe into clean JSON-safe records."""
    if enriched_df is None or enriched_df.empty:
        return []
    drop_cols = [c for c in ["geometry", "color", "status_code", "pixel_x", "pixel_y"] if c in enriched_df.columns]
    clean = enriched_df.drop(columns=drop_cols).copy()
    records = []
    for row in clean.to_dict(orient="records"):
        cleaned_row = {}
        for k, v in row.items():
            if pd.isna(v):
                cleaned_row[k] = None
            elif isinstance(v, (np.integer,)):
                cleaned_row[k] = int(v)
            elif isinstance(v, (np.floating,)):
                cleaned_row[k] = round(float(v), 4)
            else:
                cleaned_row[k] = v
        records.append(cleaned_row)
    return records


class AnalysisCache:
    """Thread-safe bounded cache storing recent inference outputs and binary assets."""

    def __init__(self, max_items: int = 12):
        self._store: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._lock = Lock()
        self._max_items = max_items

    def set(self, key: str, value: Dict[str, Any]) -> None:
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = value
            while len(self._store) > self._max_items:
                # Never evict the benchmark entry if present
                oldest_key = next((k for k in self._store.keys() if k != "benchmark"), None)
                if oldest_key is None:
                    break
                self._store.pop(oldest_key, None)

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            item = self._store.get(key)
            if item is not None:
                self._store.move_to_end(key)
            return item
