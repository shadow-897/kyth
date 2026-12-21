# kyth — Glacial Lake AI & Multi-Temporal GLOF Monitor

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![GeoPandas](https://img.shields.io/badge/GeoPandas-0.13+-green.svg)](https://geopandas.org/)
[![Render](https://img.shields.io/badge/Deploy-Render-6c35f5.svg)](https://render.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**kyth** is an end-to-end deep learning and geospatial web platform that detects glacial lakes from satellite imagery, tracks how they grow, shrink, form, or drain across time, and prioritizes lakes for **Glacial Lake Outburst Flood (GLOF)** screening—built for high-altitude mountain regions such as the Himalayas, Karakoram, and Alaska.

---

## 🧭 New User Walkthrough (Zero Setup Knowledge Required)

Follow this step-by-step walkthrough to go from opening the app to running AI lake detection and exporting GIS maps in under two minutes.

### Step 1 — Open the Web App
- **Locally**: Run `python run_app.py` (see [Installation](#-local-setup--installation) below) and open **`http://localhost:8000`** in your browser.
- **Hosted (Render)**: Open your live `https://<your-app>.onrender.com` link.

When the page loads, you immediately see the full **kyth** workspace:
1. **Top Header**: Switch between **Light / Dark mode** (moon/sun button), jump to **Analysis Studio**, **Satellite Map**, **Analytics & Triage**, or reload the benchmark dataset.
2. **Hero & Interactive Pipeline Topology**: Click any of the 5 pipeline cards (`01 · Ingest` → `05 · Change Triage`) to inspect what each stage of the AI engine does under the hood.

---

### Step 2 — Explore the Pre-Loaded Karakoram Benchmark
By default, **kyth** opens with the validated **Hunza–Karakoram Valley (Year 2016 vs. Year 2022)** benchmark loaded so you can explore every visualization right away:

- **KPI Summary Strip**: Shows total **Lakes Tracked**, **Newly Formed** count, **Drained** count, and **Net Surface Change** (`%` and `km²` expansion vs. reduction).
- **All Views Workspace** (default tab — shows everything at once, or switch to focused tabs):
  - **A. Satellite Overview**: The base satellite scene for the target epoch.
  - **B. Multi-Temporal Boundaries**: Blue outlines (`Epoch 1`) overlaid against Red outlines (`Epoch 2`) so expansion/retreat is immediately visible.
  - **C. Classified Status Markers**: Color-coded pins (`Yellow` = Newly Formed, `Green` = Survived, `Red` = Drained).
  - *Tip*: Click **Inspect** (or click any image) to open a high-resolution zoom lightbox and download that panel as a JPEG.
- **Swipe Compare Tab**: Choose any two panels (for example, `A. Satellite Overview` on the left vs. `B. Multi-Temporal Boundaries` on the right) and drag the center handle left/right to verify AI boundary alignment pixel-by-pixel.
- **Satellite Map**: Interactive Earth map powered by Leaflet with **Esri World Satellite**, **Google Earth Satellite**, **CartoDB Dark**, and **CartoDB Light** basemaps. Click any polygon or colored pin to view area stats, change percentage, and exact GPS coordinates.

---

### Step 3 — Run Live AI Detection Using Built-In Demos (No Files Needed)
Want to watch the PyTorch U-Net model run live on real imagery without uploading anything?

1. In the **Left Control Rail** under `01 // Workflow Mode`, choose any workflow:
   - **Split Side-by-Side**: Click **`⚡ Use Demo: King Salmon (2024 vs 2025)`** (splits a side-by-side Alaska satellite image into Left `T1` and Right `T2`), then click **`Run Lake Analysis Pipeline`**.
   - **Dual Epoch Upload**: Click **`🛰️ Demo: Karakoram 2016 vs 2022 (GeoTIFF)`** to run the **7-Channel Multispectral U-Net** live on raw Sentinel-2 GeoTIFF rasters, or **`⚡ Demo: King Salmon T1 & T2 (RGB)`** to run the **3-Channel RGB U-Net**.
   - **Single Scene Detection**: Click **`⚡ Demo: Sample Satellite RGB`** or **`🛰️ Demo: Sentinel-2 2022 GeoTIFF`** to extract water contours and a Viridis **U-Net Probability Heatmap** (`Panel C`).
2. Or click **`Run King Salmon Demo`** directly in the Hero section at the top of the page.

---

### Step 4 — Analyze Your Own Satellite Imagery & Tune Controls
1. Pick a workflow mode (`Split Side-by-Side`, `Dual Epoch Upload`, or `Single Scene Detection`).
2. Drag and drop your `.tif` / `.tiff` (GeoTIFF) or `.jpg` / `.png` file(s) into the upload box—or click the **Sample** download links right below the upload box to grab sample files first.
   - *GeoTIFF vs. JPG/PNG*: Multi-band GeoTIFFs run through the **7-Channel U-Net** and keep real Earth coordinates for the Leaflet map. Standard JPG/PNG captures run through the **3-Channel RGB U-Net** and display in pixel space (use **3-Panel Scientific** or **Swipe Compare** to inspect them).
3. Adjust `03 // Model & Filters`:
   - **Water Probability Threshold (`0.10`–`0.90`)**: Lower detects fainter/turbid water; higher keeps only high-confidence lake water.
   - **Minimum Lake Size (`5`–`300 px`)**: Filters out tiny pixel noise clusters.
   - **Cloud Masking (GeoTIFF)**: Automatically masks probable cloud pixels using Blue/SWIR thresholds when spectral bands are available.
   - **Smooth Contours (Douglas-Peucker)**: Simplifies jagged raster edges into clean vector lake polygons.
4. Click **`Run Lake Analysis Pipeline`**.

---

### Step 5 — Inspect Analytics, Triage Queue & Export GIS Data
Scroll down to **Temporal Dynamics & Screening Priorities**:
- **Classification Breakdown Donut** & **Surface Area Distribution Histogram**: Updates dynamically with every analysis run.
- **Glacial Lake Inventory & Screening Queue Table**:
  - Filter by status (`All`, `Newly Formed`, `Survived`, `Drained`), filter by priority (`High`, `Watch`, `Routine`), search by **Lake ID**, or click any column header to sort.
  - Click any table row (when GeoTIFF coordinates are present) to jump directly to that lake on the **Satellite Map** and open its popup.
- **Understanding Badges**:
  - `Newly Formed` (Yellow): Appears only in the later epoch.
  - `Survived` (Green): Present in both epochs, with quantified area change (`km²` and `%`).
  - `Drained` (Red): Present in the earlier epoch, absent in the later epoch.
  - *Disclaimer*: Screening priority scores (`0–100`) are transparent triage aids derived from lake area, growth rate, and emergence—**not** deterministic GLOF hazard forecasts.
- **Export GIS & CSV**: Use the Export bar directly below the visualizer to download **Shapefile (`.zip`)**, **GeoJSON (`.geojson`)**, or **Inventory (`.csv`)** for QGIS, ArcGIS, or spreadsheet reporting.

---

## 🛠️ Technologies Used

| Layer | Technologies & Libraries | Purpose in kyth |
| :--- | :--- | :--- |
| **Deep Learning & Computer Vision** | **PyTorch** (`torch`), **OpenCV** (`opencv-python` / `opencv-python-headless`), **scikit-image**, **NumPy**, **SciPy**, **Pillow** | Custom 7-channel & 3-channel `LakeUNet` architectures, sliding-window `256×256` Gaussian-blended inference, morphological opening/closing, connected-component cleanup, contour extraction, and probability heatmaps. |
| **Geospatial & Earth Observation** | **Rasterio**, **GeoPandas**, **Shapely**, **PyProj**, **Fiona**, **Tifffile** | Multi-band GeoTIFF I/O, McFeeters NDWI / MNDWI / AWEI / Lee SAR filtering, raster-to-polygon vectorization, Douglas-Peucker simplification, EPSG:4326 / EPSG:6933 equal-area `km²` projection, IoU + centroid matching, and ESRI Shapefile / GeoJSON export. |
| **Web Backend & API** | **FastAPI**, **Uvicorn**, **Starlette**, **Python-Multipart**, **Pandas** | High-performance async REST API (`dashboard/server.py`), threadpool PyTorch inference, in-memory model & LRU result caching, dual-stack IPv4/IPv6 localhost launcher (`run_app.py`), and streaming ZIP/GeoJSON/CSV exports. |
| **Frontend UI & Visualization** | **HTML5**, **CSS3** (Custom Design Tokens, Light/Dark Themes), **Vanilla JavaScript**, **Leaflet.js**, **Custom SVG Charts**, **Space Grotesk / Inter / JetBrains Mono** | Render-inspired architectural UI (`dashboard/web/`), interactive pipeline topology inspector, 3-panel viewer with lightbox zoom, split-curtain swipe comparison, multi-basemap Earth satellite map, and interactive SVG donut/histogram charts. |
| **Legacy / Research Tooling** | **Streamlit**, **Folium**, **Altair**, **Plotly**, **Matplotlib**, **Jupyter Notebooks** | Optional legacy Streamlit app (`dashboard/app.py`), publication 3-panel Matplotlib figure generator, and exploration notebooks (`notebooks/`). |
| **Deployment & Quality** | **Docker**, **Render Blueprint (`render.yaml`)**, **unittest**, **FastAPI TestClient** | Containerized CPU-only PyTorch deployment with `/api/health` probing, low-memory batch streaming (`KYTH_LOW_MEMORY`), and automated unit + API integration test suite (`tests/`). |

---

## 📊 Scientific Methodology

1. **Multi-Spectral Feature Stack (7 Channels)**:
   `[B02 (Blue), B03 (Green), B04 (Red), B08 (NIR), B11 (SWIR1), NDWI, Normalized DEM]`
   - **NDWI**: $\text{NDWI} = \frac{\text{Green} - \text{NIR}}{\text{Green} + \text{NIR}}$
   - **MNDWI**: $\text{MNDWI} = \frac{\text{Green} - \text{SWIR1}}{\text{Green} + \text{SWIR1}}$
2. **Segmentation Loss Optimization**:
   $$\mathcal{L}_{\text{total}} = 0.5 \cdot \mathcal{L}_{\text{Dice}} + 0.5 \cdot \mathcal{L}_{\text{BCE}}$$
3. **Tiled Gaussian Inference**: Processes arbitrary scene sizes with `256×256` tiles (`192px` stride) blended via a 2D Gaussian weight window to prevent grid seam artifacts.
4. **Multi-Epoch Polygon Matching**: Matches polygons across Epoch 1 and Epoch 2 using spatial IoU (`>= 0.10`) plus a centroid proximity fallback to classify `Survived`, `Newly Formed`, and `Drained` lakes.

---

## 📁 Project Structure

```text
Glacier-lake-AI-main/
├── run_app.py                  # Dual-stack localhost launcher (http://localhost:8000)
├── Dockerfile                  # Production container (CPU PyTorch + headless OpenCV)
├── render.yaml                 # Render Blueprint configuration (/api/health check)
├── requirements.txt            # Local Python dependencies
├── requirements-render.txt     # Lightweight CPU-only Render dependencies
├── generate_sample_data.py     # Generates synthetic Sentinel-2 GeoTIFF & benchmark assets
├── generate_notebooks.py       # Generates research notebooks in notebooks/
├── dashboard/
│   ├── server.py               # FastAPI server & REST endpoints
│   ├── services.py             # Triage scoring, GeoJSON/Shapefile builders, LRU cache
│   ├── app.py                  # Optional legacy Streamlit dashboard
│   ├── components/             # Streamlit UI helper components
│   └── web/
│       ├── index.html          # Main kyth product interface
│       ├── styles.css          # Architectural design tokens (Light & Dark themes)
│       ├── app.js              # Interactive map, swipe compare, SVG charts & API client
│       └── assets/             # App icons (kyth-icon.png, favicon.png, favicon.ico)
├── src/
│   ├── preprocessing/          # Cloud masking, SAR Lee filter, NDWI/MNDWI/AWEI indices
│   ├── dataset/                # 7-channel stacking, tiling, normalization
│   ├── segmentation/           # LakeUNet (7-Ch & RGB), losses, metrics, training loop
│   ├── postprocessing/         # Morphological cleanup, Rasterio vectorization, smoothing
│   ├── change_detection/       # IoU + centroid matcher & temporal change classifier
│   ├── inference/              # Image upload loader, Gaussian tiled inference, overlays
│   └── utils/                  # Global config & GeoTIFF/CRS utilities
├── models/                     # Pretrained weights (.pth) & channel stats (band_stats.json)
├── data/                       # Benchmark assets, King Salmon demos, Sentinel-2 GeoTIFFs
├── notebooks/                  # Jupyter notebooks (01 preprocessing → 04 visualization)
└── tests/                      # Unit & FastAPI integration test suite (18 tests)
```

---

## 💻 Local Setup & Installation

### 1. Prerequisites & Install
Python **3.10+** is recommended:
```bash
cd Glacier-lake-AI-main
pip install -r requirements.txt
```

### 2. Launch the kyth Web Product
```bash
python run_app.py
```
Open **`http://localhost:8000`** (or **`http://127.0.0.1:8000`**). Interactive API docs are available at **`http://localhost:8000/docs`**.

*(Optional legacy Streamlit dashboard: `streamlit run dashboard/app.py`)*

### 3. Other Useful CLI Commands
- **Run Automated Tests**: `python -m unittest discover -s tests -v`
- **Regenerate Sample Data & Benchmark GeoTIFFs**: `python generate_sample_data.py`
- **Train Segmentation Model**: `python -m src.segmentation.train`

### 4. Key API Endpoints
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Compute device, model weights, and sample dataset status |
| `GET` | `/api/benchmark` | Karakoram benchmark KPIs, GeoJSON layers, lakes, and panel URLs |
| `POST` | `/api/analyze/split` | Split side-by-side comparison inference (upload or King Salmon demo) |
| `POST` | `/api/analyze/dual` | Dual-epoch GeoTIFF / RGB inference & temporal change classification |
| `POST` | `/api/analyze/single` | Single-scene lake delineation & probability heatmap |
| `GET` | `/api/export/{analysis_id}/{fmt}` | Download `shapefile` (`.zip`), `geojson`, or `csv` |
| `GET` | `/api/samples/{sample_name}` | Download built-in test images and GeoTIFFs |

---

## ☁️ Deploying Live on Render

1. Push the project folder to GitHub.
2. In the [Render Dashboard](https://dashboard.render.com), choose **New + → Blueprint** (or **New + → Web Service → Docker**) and connect your repository.
3. If your repository wraps the app inside a subfolder (`Glacier-lake-AI-main/`), set **Root Directory** to `Glacier-lake-AI-main` under **Settings → Build & Deploy**.
4. Confirm **Health Check Path** is `/api/health` and environment variables include `KYTH_LOW_MEMORY=1`, `KYTH_TILE_BATCH_SIZE=2`, and `TORCH_NUM_THREADS=2`.
   - *Memory sizing*: The Benchmark UI uses ~378 MB RAM, while live PyTorch U-Net GeoTIFF + RGB inference peaks around ~610 MB RAM under `KYTH_LOW_MEMORY=1`, so Render's **Standard (2 GB RAM)** plan is recommended for running live uploads reliably.

---

## 📜 License
This project is licensed under the MIT License.
