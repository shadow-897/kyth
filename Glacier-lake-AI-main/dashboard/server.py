"""
FastAPI Production Server for kyth.
Serves the modern web interface and provides real-time PyTorch U-Net inference,
multi-temporal change detection, interactive GIS GeoJSON layers, and shapefile exports.
"""

from pathlib import Path
from typing import Any, Dict, Optional
from uuid import uuid4
import os
import sys
import time

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from starlette.concurrency import run_in_threadpool
import geopandas as gpd
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch

from dashboard.services import (
    ASSETS_DIR,
    DEMO_DIR,
    AnalysisCache,
    build_shapefile_zip,
    check_geodetic_validity,
    compute_kpis,
    create_prob_heatmap_rgb,
    encode_rgb_jpeg,
    enrich_with_screening_priorities,
    gdf_to_geojson_dict,
    serialize_records,
)
from src.change_detection.classify_change import classify_temporal_change
from src.inference.overlay import (
    create_boundary_overlay,
    create_dual_epoch_overlay,
    draw_classified_markers,
)
from src.inference.run_inference import run_scene_inference
from src.utils.config import config


WEB_DIR = Path(__file__).resolve().parent / "web"

app = FastAPI(
    title="kyth — Multi-Temporal Glacial Lake Detection & GLOF Monitor",
    version="2.4.0",
    description="Automated Deep U-Net segmentation, multi-temporal change detection, and GIS telemetry API.",
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

if os.environ.get("TORCH_NUM_THREADS"):
    try:
        torch.set_num_threads(int(os.environ["TORCH_NUM_THREADS"]))
    except Exception:
        pass

_cache_limit = 6 if (os.environ.get("RENDER") or os.environ.get("KYTH_LOW_MEMORY") == "1") else 16
ANALYSIS_CACHE = AnalysisCache(max_items=_cache_limit)


def _slugify(value: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else "_" for ch in (value or "glacial_lakes"))
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_") or "glacial_lakes"


def _package_analysis_response(
    *,
    analysis_id: str,
    mode: str,
    title: str,
    epoch1_label: str,
    epoch2_label: str,
    model_engine: str,
    summary_df: pd.DataFrame,
    classified_gdf: Optional[gpd.GeoDataFrame],
    gdf_t1: Optional[gpd.GeoDataFrame],
    gdf_t2: Optional[gpd.GeoDataFrame],
    images: Dict[str, bytes],
    elapsed_ms: int,
    cloud_coverage_pct: float = 0.0,
    default_center: Optional[tuple] = None,
    default_zoom: int = 11,
    is_single_epoch: bool = False,
) -> Dict[str, Any]:
    enriched_df = enrich_with_screening_priorities(summary_df)
    kpis = compute_kpis(enriched_df)
    records = serialize_records(enriched_df)

    has_geo, calc_lat, calc_lon = check_geodetic_validity(classified_gdf)
    if has_geo:
        center_lat, center_lon = calc_lat, calc_lon
    elif default_center is not None:
        center_lat, center_lon = default_center
    else:
        center_lat, center_lon = 36.58, 74.65

    geo_classified = gdf_to_geojson_dict(classified_gdf) if has_geo else None
    geo_t1 = gdf_to_geojson_dict(gdf_t1) if has_geo else None
    geo_t2 = gdf_to_geojson_dict(gdf_t2) if has_geo else None

    ANALYSIS_CACHE.set(
        analysis_id,
        {
            "title": title,
            "summary_df": enriched_df,
            "classified_gdf": classified_gdf,
            "images": images,
        },
    )

    cache_buster = int(time.time() * 1000)
    image_urls = {
        key: f"/api/image/{analysis_id}/{key}?v={cache_buster}"
        for key in images.keys()
    }

    return {
        "analysis_id": analysis_id,
        "mode": mode,
        "title": title,
        "epoch1_label": epoch1_label,
        "epoch2_label": epoch2_label,
        "model_engine": model_engine,
        "is_single_epoch": is_single_epoch,
        "elapsed_ms": elapsed_ms,
        "cloud_coverage_pct": round(float(cloud_coverage_pct), 2),
        "has_geo": has_geo,
        "center_lat": center_lat,
        "center_lon": center_lon,
        "zoom": default_zoom,
        "kpis": kpis,
        "lakes": records,
        "images": image_urls,
        "geojson": {
            "classified": geo_classified,
            "epoch1": geo_t1,
            "epoch2": geo_t2,
        },
    }


def _build_benchmark_payload() -> Dict[str, Any]:
    t0 = time.perf_counter()
    img_a_path = ASSETS_DIR / "panel_a.jpg"
    img_b_path = ASSETS_DIR / "panel_b.jpg"
    img_c_path = ASSETS_DIR / "panel_c.jpg"
    csv_path = ASSETS_DIR / "change_summary.csv"
    geojson_path = ASSETS_DIR / "lake_change_classified.geojson"
    shp16_path = ASSETS_DIR / "lakes_2016.geojson"
    shp22_path = ASSETS_DIR / "lakes_2022.geojson"

    images: Dict[str, bytes] = {}
    for key, p in [("panel_a", img_a_path), ("panel_b", img_b_path), ("panel_c", img_c_path)]:
        if p.exists():
            # Benchmark JPGs include baked legacy UI header/legend bars in the top ~92px;
            # trim uniformly to 92px..H so all 3 panels align identically in Swipe Compare.
            with Image.open(p) as im:
                im = im.convert("RGB")
                w, h = im.size
                if h > 500 and w < 350:
                    im = im.crop((0, 92, w, h))
                images[key] = encode_rgb_jpeg(im, quality=94)

    df = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
    gdf = gpd.read_file(geojson_path) if geojson_path.exists() else gpd.GeoDataFrame()
    gdf_16 = gpd.read_file(shp16_path) if shp16_path.exists() else gpd.GeoDataFrame()
    gdf_22 = gpd.read_file(shp22_path) if shp22_path.exists() else gpd.GeoDataFrame()

    elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))
    return _package_analysis_response(
        analysis_id="benchmark",
        mode="benchmark",
        title="Himalayan Mountain Range (Hunza–Karakoram Valley)",
        epoch1_label="Year 2016",
        epoch2_label="Year 2022",
        model_engine="Sentinel-2 Multi-Temporal Benchmark",
        summary_df=df,
        classified_gdf=gdf,
        gdf_t1=gdf_16,
        gdf_t2=gdf_22,
        images=images,
        elapsed_ms=elapsed_ms,
        cloud_coverage_pct=0.0,
        default_center=(36.58, 74.65),
        default_zoom=11,
        is_single_epoch=False,
    )


def _run_dual_pipeline(
    source_t1: Any,
    source_t2: Any,
    *,
    mode: str,
    title: str,
    epoch1_label: str,
    epoch2_label: str,
    threshold: float,
    min_area_pixels: int,
    cloud_masking: bool,
    smooth_contours: bool,
    default_center: Optional[tuple] = None,
    default_zoom: int = 11,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    res_t1 = run_scene_inference(
        source_t1,
        threshold=threshold,
        min_area_pixels=min_area_pixels,
        apply_cloud_screening=cloud_masking,
        smooth_contours=smooth_contours,
    )
    res_t2 = run_scene_inference(
        source_t2,
        threshold=threshold,
        min_area_pixels=min_area_pixels,
        apply_cloud_screening=cloud_masking,
        smooth_contours=smooth_contours,
    )

    gdf_t1 = res_t1["geodataframe"]
    gdf_t2 = res_t2["geodataframe"]

    classified_gdf, summary_df = classify_temporal_change(
        gdf_t1,
        gdf_t2,
        year1_label=epoch1_label,
        year2_label=epoch2_label,
    )

    disp_t2 = res_t2["display_rgb"]
    overlay_b = create_dual_epoch_overlay(disp_t2, res_t1["binary_mask"], res_t2["binary_mask"])
    records_list = summary_df.to_dict("records") if not summary_df.empty else []
    overlay_c = draw_classified_markers(disp_t2, records_list, marker_radius=7)
    prob_rgb = create_prob_heatmap_rgb(res_t2["prob_map"], disp_t2)

    images = {
        "panel_a": encode_rgb_jpeg(disp_t2),
        "panel_b": encode_rgb_jpeg(overlay_b),
        "panel_c": encode_rgb_jpeg(overlay_c),
        "prob_map": encode_rgb_jpeg(prob_rgb),
    }

    channels = max(res_t1.get("num_channels", 3), res_t2.get("num_channels", 3))
    engine_label = "7-Ch Multispectral U-Net" if channels == 7 else "3-Ch RGB U-Net"
    avg_cloud = round(
        0.5 * (float(res_t1.get("cloud_coverage_pct", 0.0)) + float(res_t2.get("cloud_coverage_pct", 0.0))),
        2,
    )
    elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))

    return _package_analysis_response(
        analysis_id=uuid4().hex[:12],
        mode=mode,
        title=title,
        epoch1_label=epoch1_label,
        epoch2_label=epoch2_label,
        model_engine=engine_label,
        summary_df=summary_df,
        classified_gdf=classified_gdf,
        gdf_t1=gdf_t1,
        gdf_t2=gdf_t2,
        images=images,
        elapsed_ms=elapsed_ms,
        cloud_coverage_pct=avg_cloud,
        default_center=default_center,
        default_zoom=default_zoom,
        is_single_epoch=False,
    )


def _run_single_pipeline(
    source: Any,
    *,
    title: str,
    epoch_label: str,
    threshold: float,
    min_area_pixels: int,
    cloud_masking: bool,
    smooth_contours: bool,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    res = run_scene_inference(
        source,
        threshold=threshold,
        min_area_pixels=min_area_pixels,
        apply_cloud_screening=cloud_masking,
        smooth_contours=smooth_contours,
    )

    disp_img = res["display_rgb"]
    cleaned_mask = res["binary_mask"]
    gdf_single = res["geodataframe"]

    overlay_single = create_boundary_overlay(disp_img, cleaned_mask, color_hex="#2ECC71", line_thickness=2)
    prob_rgb = create_prob_heatmap_rgb(res["prob_map"], disp_img)

    summary_df = pd.DataFrame(gdf_single.drop(columns=["geometry"], errors="ignore"))
    if not summary_df.empty:
        summary_df["status"] = "Detected"
        summary_df["area_change_sqkm"] = 0.0
        summary_df["area_change_pct"] = 0.0

    images = {
        "panel_a": encode_rgb_jpeg(disp_img),
        "panel_b": encode_rgb_jpeg(overlay_single),
        "panel_c": encode_rgb_jpeg(prob_rgb),
        "prob_map": encode_rgb_jpeg(prob_rgb),
    }

    channels = res.get("num_channels", 3)
    engine_label = "7-Ch Multispectral U-Net" if channels == 7 else "3-Ch RGB U-Net"
    elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))

    return _package_analysis_response(
        analysis_id=uuid4().hex[:12],
        mode="single",
        title=title,
        epoch1_label="Single Scene",
        epoch2_label=epoch_label,
        model_engine=engine_label,
        summary_df=summary_df,
        classified_gdf=gdf_single,
        gdf_t1=gpd.GeoDataFrame(),
        gdf_t2=gdf_single,
        images=images,
        elapsed_ms=elapsed_ms,
        cloud_coverage_pct=float(res.get("cloud_coverage_pct", 0.0)),
        default_center=(36.58, 74.65),
        default_zoom=11,
        is_single_epoch=True,
    )


@app.get("/", response_class=HTMLResponse)
async def serve_index() -> HTMLResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return HTMLResponse(
        content=index_path.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store"},
    )


@app.get("/favicon.ico", include_in_schema=False)
async def serve_favicon() -> FileResponse:
    ico_path = WEB_DIR / "assets" / "favicon.ico"
    if ico_path.exists():
        return FileResponse(path=str(ico_path), media_type="image/x-icon")
    png_path = WEB_DIR / "assets" / "favicon.png"
    if png_path.exists():
        return FileResponse(path=str(png_path), media_type="image/png")
    raise HTTPException(status_code=404, detail="Favicon not found.")


@app.get("/api/health")
async def health_check() -> JSONResponse:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return JSONResponse(
        {
            "status": "operational",
            "device": device,
            "models": {
                "multiband_unet": config.MULTIBAND_MODEL_PATH.exists(),
                "rgb_fallback_unet": config.RGB_MODEL_PATH.exists(),
                "band_stats": config.BAND_STATS_PATH.exists(),
            },
            "samples": {
                "benchmark": (ASSETS_DIR / "change_summary.csv").exists(),
                "king_salmon_split": (DEMO_DIR / "king_salmon_comparison.jpg").exists(),
                "king_salmon_dual": (DEMO_DIR / "king_salmon_2024_epoch1.jpg").exists()
                and (DEMO_DIR / "king_salmon_2025_epoch2.jpg").exists(),
                "sentinel2_geotiff": (config.RAW_DATA_DIR / "sentinel2" / "2016" / "sentinel2_2016.tif").exists()
                and (config.RAW_DATA_DIR / "sentinel2" / "2022" / "sentinel2_2022.tif").exists(),
            },
        }
    )


@app.get("/api/benchmark")
async def get_benchmark() -> JSONResponse:
    payload = await run_in_threadpool(_build_benchmark_payload)
    return JSONResponse(payload)


@app.post("/api/analyze/split")
async def analyze_split(
    file: Optional[UploadFile] = File(None),
    use_demo: bool = Form(False),
    threshold: float = Form(0.45),
    min_area_pixels: int = Form(15),
    cloud_masking: bool = Form(True),
    smooth_contours: bool = Form(True),
    epoch1_label: str = Form("Epoch 1"),
    epoch2_label: str = Form("Epoch 2"),
    scene_title: str = Form("Custom Split Comparison"),
) -> JSONResponse:
    threshold = float(np.clip(threshold, 0.05, 0.95))
    min_area_pixels = int(np.clip(min_area_pixels, 1, 1000))

    if use_demo:
        demo_path = DEMO_DIR / "king_salmon_comparison.jpg"
        if not demo_path.exists():
            raise HTTPException(status_code=404, detail="King Salmon demo image not found.")
        comp_arr = np.array(Image.open(demo_path).convert("RGB"))
        default_center = (58.6888, -156.6614)
        default_zoom = 10
        if scene_title == "Custom Split Comparison" or not scene_title.strip():
            scene_title = "King Salmon, Bristol Bay (Alaska)"
    elif file is not None:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded comparison image is empty.")
        try:
            from io import BytesIO

            pil_img = Image.open(BytesIO(raw_bytes))
            pil_img.load()
            comp_arr = np.array(pil_img.convert("RGB"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not decode uploaded image: {exc}")
        default_center = (36.58, 74.65)
        default_zoom = 11
    else:
        raise HTTPException(status_code=400, detail="Provide a side-by-side image upload or select the demo sample.")

    if comp_arr.shape[1] < 64:
        raise HTTPException(status_code=400, detail="Image width is too small to split into two epochs.")

    mid = comp_arr.shape[1] // 2
    t1_arr = comp_arr[:, :mid]
    t2_arr = comp_arr[:, mid:]

    payload = await run_in_threadpool(
        _run_dual_pipeline,
        t1_arr,
        t2_arr,
        mode="split",
        title=scene_title.strip() or "Custom Split Comparison",
        epoch1_label=epoch1_label.strip() or "Epoch 1",
        epoch2_label=epoch2_label.strip() or "Epoch 2",
        threshold=threshold,
        min_area_pixels=min_area_pixels,
        cloud_masking=cloud_masking,
        smooth_contours=smooth_contours,
        default_center=default_center,
        default_zoom=default_zoom,
    )
    return JSONResponse(payload)


@app.post("/api/analyze/dual")
async def analyze_dual(
    file_t1: Optional[UploadFile] = File(None),
    file_t2: Optional[UploadFile] = File(None),
    demo_preset: str = Form(""),
    threshold: float = Form(0.45),
    min_area_pixels: int = Form(15),
    cloud_masking: bool = Form(True),
    smooth_contours: bool = Form(True),
    epoch1_label: str = Form("Epoch 1"),
    epoch2_label: str = Form("Epoch 2"),
    scene_title: str = Form("Custom Multi-Temporal Region"),
) -> JSONResponse:
    threshold = float(np.clip(threshold, 0.05, 0.95))
    min_area_pixels = int(np.clip(min_area_pixels, 1, 1000))

    default_center = (36.58, 74.65)
    default_zoom = 11

    if demo_preset == "sentinel2_geotiff":
        src_t1 = config.RAW_DATA_DIR / "sentinel2" / "2016" / "sentinel2_2016.tif"
        src_t2 = config.RAW_DATA_DIR / "sentinel2" / "2022" / "sentinel2_2022.tif"
        if not src_t1.exists() or not src_t2.exists():
            raise HTTPException(status_code=404, detail="Sentinel-2 GeoTIFF demo scenes not found.")
        if scene_title == "Custom Multi-Temporal Region" or not scene_title.strip():
            scene_title = "Hunza–Karakoram Sentinel-2 GeoTIFF (Live U-Net)"
        if epoch1_label == "Epoch 1":
            epoch1_label = "Year 2016"
        if epoch2_label == "Epoch 2":
            epoch2_label = "Year 2022"
    elif demo_preset == "king_salmon_dual":
        src_t1 = DEMO_DIR / "king_salmon_2024_epoch1.jpg"
        src_t2 = DEMO_DIR / "king_salmon_2025_epoch2.jpg"
        if not src_t1.exists() or not src_t2.exists():
            raise HTTPException(status_code=404, detail="King Salmon dual epoch demo images not found.")
        default_center = (58.6888, -156.6614)
        default_zoom = 10
        if scene_title == "Custom Multi-Temporal Region" or not scene_title.strip():
            scene_title = "King Salmon, Bristol Bay (Dual Epochs)"
    elif file_t1 is not None and file_t2 is not None:
        src_t1 = await file_t1.read()
        src_t2 = await file_t2.read()
        if not src_t1 or not src_t2:
            raise HTTPException(status_code=400, detail="Both Epoch 1 and Epoch 2 files must be non-empty.")
    else:
        raise HTTPException(status_code=400, detail="Upload both Epoch 1 & Epoch 2 scenes or choose a demo preset.")

    try:
        payload = await run_in_threadpool(
            _run_dual_pipeline,
            src_t1,
            src_t2,
            mode="dual",
            title=scene_title.strip() or "Custom Multi-Temporal Region",
            epoch1_label=epoch1_label.strip() or "Epoch 1",
            epoch2_label=epoch2_label.strip() or "Epoch 2",
            threshold=threshold,
            min_area_pixels=min_area_pixels,
            cloud_masking=cloud_masking,
            smooth_contours=smooth_contours,
            default_center=default_center,
            default_zoom=default_zoom,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return JSONResponse(payload)


@app.post("/api/analyze/single")
async def analyze_single(
    file: Optional[UploadFile] = File(None),
    demo_preset: str = Form(""),
    threshold: float = Form(0.45),
    min_area_pixels: int = Form(15),
    cloud_masking: bool = Form(True),
    smooth_contours: bool = Form(True),
    epoch_label: str = Form("Target Scene"),
    scene_title: str = Form("Delineated Satellite Scene"),
) -> JSONResponse:
    threshold = float(np.clip(threshold, 0.05, 0.95))
    min_area_pixels = int(np.clip(min_area_pixels, 1, 1000))

    if demo_preset == "sample_rgb":
        src = config.USER_UPLOADS_DIR / "input" / "sample_satellite_rgb.jpg"
        if not src.exists():
            src = DEMO_DIR / "king_salmon_2025_epoch2.jpg"
        if not src.exists():
            raise HTTPException(status_code=404, detail="Sample RGB satellite scene not found.")
        if scene_title == "Delineated Satellite Scene" or not scene_title.strip():
            scene_title = "Himalayan Basin (Sample RGB Delineation)"
    elif demo_preset == "sentinel2_2022":
        src = config.RAW_DATA_DIR / "sentinel2" / "2022" / "sentinel2_2022.tif"
        if not src.exists():
            raise HTTPException(status_code=404, detail="Sentinel-2 2022 GeoTIFF not found.")
        if scene_title == "Delineated Satellite Scene" or not scene_title.strip():
            scene_title = "Hunza–Karakoram Sentinel-2 2022 (Single Scene)"
        if epoch_label == "Target Scene":
            epoch_label = "Year 2022"
    elif file is not None:
        src = await file.read()
        if not src:
            raise HTTPException(status_code=400, detail="Uploaded scene file is empty.")
    else:
        raise HTTPException(status_code=400, detail="Upload a satellite scene or select a built-in sample.")

    try:
        payload = await run_in_threadpool(
            _run_single_pipeline,
            src,
            title=scene_title.strip() or "Delineated Satellite Scene",
            epoch_label=epoch_label.strip() or "Target Scene",
            threshold=threshold,
            min_area_pixels=min_area_pixels,
            cloud_masking=cloud_masking,
            smooth_contours=smooth_contours,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return JSONResponse(payload)


@app.get("/api/image/{analysis_id}/{panel}")
async def get_analysis_image(analysis_id: str, panel: str) -> Response:
    entry = ANALYSIS_CACHE.get(analysis_id)
    if entry is None and analysis_id == "benchmark":
        await run_in_threadpool(_build_benchmark_payload)
        entry = ANALYSIS_CACHE.get("benchmark")

    if entry is None:
        raise HTTPException(status_code=404, detail="Analysis session expired or not found.")

    img_bytes = entry["images"].get(panel)
    if img_bytes is None:
        raise HTTPException(status_code=404, detail=f"Image panel '{panel}' not available.")

    return Response(
        content=img_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/export/{analysis_id}/{fmt}")
async def export_analysis(analysis_id: str, fmt: str) -> Response:
    entry = ANALYSIS_CACHE.get(analysis_id)
    if entry is None and analysis_id == "benchmark":
        await run_in_threadpool(_build_benchmark_payload)
        entry = ANALYSIS_CACHE.get("benchmark")

    if entry is None:
        raise HTTPException(status_code=404, detail="Analysis session expired or not found.")

    slug = _slugify(entry.get("title", "glacial_lakes"))
    summary_df: pd.DataFrame = entry.get("summary_df", pd.DataFrame())
    classified_gdf: Optional[gpd.GeoDataFrame] = entry.get("classified_gdf")

    if fmt == "csv":
        if summary_df is None or summary_df.empty:
            raise HTTPException(status_code=400, detail="No lake records available for CSV export.")
        csv_bytes = summary_df.drop(columns=["geometry"], errors="ignore").to_csv(index=False).encode("utf-8")
        return Response(
            content=csv_bytes,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{slug}_inventory.csv"'},
        )

    if fmt == "geojson":
        if classified_gdf is None or classified_gdf.empty:
            raise HTTPException(status_code=400, detail="No vector geometries available for GeoJSON export.")
        geojson_str = classified_gdf.to_json()
        return Response(
            content=geojson_str.encode("utf-8"),
            media_type="application/geo+json",
            headers={"Content-Disposition": f'attachment; filename="{slug}_lakes.geojson"'},
        )

    if fmt == "shapefile":
        shp_bytes = await run_in_threadpool(build_shapefile_zip, classified_gdf)
        if not shp_bytes:
            raise HTTPException(status_code=400, detail="Shapefile export requires detected polygon geometries.")
        return Response(
            content=shp_bytes,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{slug}_shapefile.zip"'},
        )

    raise HTTPException(status_code=400, detail=f"Unsupported export format: {fmt}")


@app.get("/api/samples/{sample_name}")
async def download_sample(sample_name: str) -> FileResponse:
    sample_map = {
        "king_salmon_comparison.jpg": DEMO_DIR / "king_salmon_comparison.jpg",
        "king_salmon_2024_epoch1.jpg": DEMO_DIR / "king_salmon_2024_epoch1.jpg",
        "king_salmon_2025_epoch2.jpg": DEMO_DIR / "king_salmon_2025_epoch2.jpg",
        "sample_satellite_rgb.jpg": config.USER_UPLOADS_DIR / "input" / "sample_satellite_rgb.jpg",
        "sentinel2_2016.tif": config.RAW_DATA_DIR / "sentinel2" / "2016" / "sentinel2_2016.tif",
        "sentinel2_2022.tif": config.RAW_DATA_DIR / "sentinel2" / "2022" / "sentinel2_2022.tif",
    }
    target = sample_map.get(sample_name)
    if target is None or not target.exists():
        raise HTTPException(status_code=404, detail="Requested sample file not found.")
    return FileResponse(path=str(target), filename=sample_name)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("dashboard.server:app", host="127.0.0.1", port=8000, reload=False)
