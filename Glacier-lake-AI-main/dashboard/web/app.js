/* ==========================================================================
   kyth — Interactive Product Frontend
   Handles theme state, pipeline inspector, multi-mode U-Net workflows,
   3-panel & swipe visualizers, Leaflet Earth GIS map, SVG charts, and exports.
   ========================================================================== */

(() => {
  "use strict";

  const STAGE_INFO = {
    ingest: {
      tag: "STAGE 01",
      summary: "Memory-safe GeoTIFF (Rasterio) & RGB (OpenCV) ingestion with automatic 3072px dimension cap and channel normalization.",
      spec: "src/inference/load_upload.py",
    },
    spectral: {
      tag: "STAGE 02",
      summary: "Computes McFeeters NDWI (B03/B08), normalizes 7-band + DEM stacks, and applies optional Blue/SWIR cloud masking.",
      spec: "src/preprocessing/compute_indices.py · cloud_mask.py",
    },
    unet: {
      tag: "STAGE 03",
      summary: "Sliding-window 256×256 tiled U-Net inference (192px stride) with 2D Gaussian edge weighting to remove seam artifacts.",
      spec: "src/inference/run_inference.py · unet_model.py",
    },
    vector: {
      tag: "STAGE 04",
      summary: "Morphological noise cleanup, connected-component filtering, Rasterio polygonization, and Douglas-Peucker smoothing.",
      spec: "src/postprocessing/vectorize.py · smooth_boundaries.py",
    },
    temporal: {
      tag: "STAGE 05",
      summary: "Matches lakes across epochs via IoU overlap + centroid fallback and scores triage priority from area and growth delta.",
      spec: "src/change_detection/classify_change.py",
    },
  };

  const STATUS_COLORS = {
    "Newly Formed": "#eab308",
    Survived: "#22c55e",
    Drained: "#ef4444",
    Detected: "#3b82f6",
  };

  const state = {
    mode: "benchmark",
    view: "all",
    analysis: null,
    splitDemo: false,
    dualDemo: "", // "" | "king_salmon_dual" | "sentinel2_geotiff"
    singleDemo: "", // "" | "sample_rgb" | "sentinel2_2022"
    files: {
      split: null,
      dualT1: null,
      dualT2: null,
      single: null,
    },
    tableFilterStatus: "ALL",
    tableFilterPriority: "ALL",
    tableSearch: "",
    sortKey: "screening_score",
    sortAsc: false,
    map: null,
    mapLayers: null,
    markerIndex: new Map(),
    swipePct: 50,
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showToast(message, type = "info") {
    const stack = $("#toast-stack");
    const toast = document.createElement("div");
    toast.className = `toast ${type === "error" ? "toast--error" : type === "success" ? "toast--success" : ""}`;
    toast.innerHTML = `<span>${esc(message)}</span><button type="button" style="background:none;border:none;color:inherit;cursor:pointer;font-size:15px;" aria-label="Dismiss">&times;</button>`;
    toast.querySelector("button").addEventListener("click", () => toast.remove());
    stack.appendChild(toast);
    setTimeout(() => {
      if (toast.isConnected) toast.remove();
    }, 4500);
  }

  /* ---------- Theme Switcher ---------- */
  function applyTheme(dark) {
    document.documentElement.classList.toggle("dark", dark);
    $("#theme-icon-sun").style.display = dark ? "block" : "none";
    $("#theme-icon-moon").style.display = dark ? "none" : "block";
    localStorage.setItem("glacier_theme", dark ? "dark" : "light");
    if (state.analysis) {
      renderCharts(state.analysis);
    }
  }

  function initTheme() {
    const saved = localStorage.getItem("glacier_theme");
    applyTheme(saved === "dark");
    $("#theme-toggle").addEventListener("click", () => {
      applyTheme(!document.documentElement.classList.contains("dark"));
    });
  }

  /* ---------- Hero & Pipeline Topology ---------- */
  function initHeroAndTopology() {
    const phrases = [
      "detection & GLOF triage",
      "boundary delineation",
      "multi-epoch change mapping",
    ];
    let idx = 0;
    const rotator = $("#hero-rotator");
    setInterval(() => {
      idx = (idx + 1) % phrases.length;
      if (rotator) rotator.textContent = phrases[idx];
    }, 3600);

    $("#copy-cli-btn").addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText("python run_app.py");
        showToast("Copied `python run_app.py` to clipboard", "success");
      } catch {
        showToast("Run `python run_app.py` in the project directory", "info");
      }
    });

    $$("#pipeline-nodes .platform-node").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$("#pipeline-nodes .platform-node").forEach((n) => n.classList.remove("is-selected"));
        btn.classList.add("is-selected");
        const info = STAGE_INFO[btn.dataset.stage];
        if (info) {
          $("#stage-tag").textContent = info.tag;
          $("#stage-summary").textContent = info.summary;
          $("#stage-spec").textContent = info.spec;
        }
      });
    });

    $("#hero-demo-btn").addEventListener("click", () => {
      setMode("split");
      setSplitDemo(true);
      $("#studio").scrollIntoView({ behavior: "smooth" });
      runPipeline();
    });

    $("#header-benchmark-btn").addEventListener("click", () => {
      setMode("benchmark");
      $("#studio").scrollIntoView({ behavior: "smooth" });
      loadBenchmark();
    });

    $("#nav-map-shortcut").addEventListener("click", () => {
      setView("map");
    });
  }

  /* ---------- Mode & Dropzone Controls ---------- */
  function setMode(mode) {
    state.mode = mode;
    $("#active-mode-badge").textContent = mode;
    $$("#mode-selector .mode-option").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.mode === mode);
    });
    $$("[data-mode-panel]").forEach((panel) => {
      panel.style.display = panel.dataset.modePanel === mode ? "flex" : "none";
    });
  }

  function setSplitDemo(enabled) {
    state.splitDemo = enabled;
    $("#btn-split-demo").classList.toggle("is-selected", enabled);
    $("#split-demo-tag").textContent = enabled ? "Active" : "Off";
    if (enabled) {
      $("#split-ep1").value = "Jan 22, 2024";
      $("#split-ep2").value = "Jan 26, 2025";
      $("#split-title").value = "King Salmon, Bristol Bay (Alaska)";
    }
  }

  function setDualDemo(preset) {
    state.dualDemo = state.dualDemo === preset ? "" : preset;
    $("#btn-dual-demo-ks").classList.toggle("is-selected", state.dualDemo === "king_salmon_dual");
    $("#btn-dual-demo-s2").classList.toggle("is-selected", state.dualDemo === "sentinel2_geotiff");
    $("#dual-ks-tag").textContent = state.dualDemo === "king_salmon_dual" ? "Active" : "Off";
    $("#dual-s2-tag").textContent = state.dualDemo === "sentinel2_geotiff" ? "Active" : "Off";

    if (state.dualDemo === "king_salmon_dual") {
      $("#dual-ep1").value = "Jan 2024";
      $("#dual-ep2").value = "Jan 2025";
      $("#dual-title").value = "King Salmon, Bristol Bay (Dual Epochs)";
    } else if (state.dualDemo === "sentinel2_geotiff") {
      $("#dual-ep1").value = "Year 2016";
      $("#dual-ep2").value = "Year 2022";
      $("#dual-title").value = "Hunza–Karakoram Sentinel-2 GeoTIFF";
    }
  }

  function setSingleDemo(preset) {
    state.singleDemo = state.singleDemo === preset ? "" : preset;
    $("#btn-single-demo-rgb").classList.toggle("is-selected", state.singleDemo === "sample_rgb");
    $("#btn-single-demo-s2").classList.toggle("is-selected", state.singleDemo === "sentinel2_2022");
    $("#single-rgb-tag").textContent = state.singleDemo === "sample_rgb" ? "Active" : "Off";
    $("#single-s2-tag").textContent = state.singleDemo === "sentinel2_2022" ? "Active" : "Off";

    if (state.singleDemo === "sample_rgb") {
      $("#single-ep").value = "Target RGB";
      $("#single-title").value = "Himalayan Basin (Sample RGB)";
    } else if (state.singleDemo === "sentinel2_2022") {
      $("#single-ep").value = "Year 2022";
      $("#single-title").value = "Hunza–Karakoram Sentinel-2 (2022)";
    }
  }

  function bindDropzone(dzId, inputId, fileKey, titleId, hintId, onFileChosen) {
    const dz = $(dzId);
    const input = $(inputId);
    const updateLabel = (file) => {
      if (file) {
        dz.classList.add("has-file");
        $(titleId).textContent = file.name;
        $(hintId).textContent = `${(file.size / 1024).toFixed(1)} KB • Ready for U-Net`;
      }
    };

    input.addEventListener("change", () => {
      const f = input.files && input.files[0];
      if (f) {
        state.files[fileKey] = f;
        updateLabel(f);
        if (onFileChosen) onFileChosen(f);
      }
    });

    dz.addEventListener("dragover", (e) => {
      e.preventDefault();
      dz.classList.add("is-dragover");
    });
    dz.addEventListener("dragleave", () => dz.classList.remove("is-dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("is-dragover");
      const f = e.dataTransfer?.files?.[0];
      if (f) {
        state.files[fileKey] = f;
        updateLabel(f);
        if (onFileChosen) onFileChosen(f);
      }
    });
  }

  function initControls() {
    $$("#mode-selector .mode-option").forEach((btn) => {
      btn.addEventListener("click", () => setMode(btn.dataset.mode));
    });

    $("#ctrl-threshold").addEventListener("input", (e) => {
      $("#val-threshold").textContent = Number(e.target.value).toFixed(2);
    });
    $("#ctrl-min-pixels").addEventListener("input", (e) => {
      $("#val-min-pixels").textContent = `${e.target.value} px`;
    });

    $("#btn-reload-benchmark").addEventListener("click", loadBenchmark);
    $("#btn-run-geotiff-benchmark").addEventListener("click", () => {
      setMode("dual");
      setDualDemo("sentinel2_geotiff");
      runPipeline();
    });

    $("#btn-split-demo").addEventListener("click", () => setSplitDemo(!state.splitDemo));
    $("#btn-dual-demo-ks").addEventListener("click", () => setDualDemo("king_salmon_dual"));
    $("#btn-dual-demo-s2").addEventListener("click", () => setDualDemo("sentinel2_geotiff"));
    $("#btn-single-demo-rgb").addEventListener("click", () => setSingleDemo("sample_rgb"));
    $("#btn-single-demo-s2").addEventListener("click", () => setSingleDemo("sentinel2_2022"));

    bindDropzone("#dz-split", "#file-split", "split", "#dz-split-title", "#dz-split-hint", () => {
      setSplitDemo(false);
    });
    bindDropzone("#dz-dual-t1", "#file-dual-t1", "dualT1", "#dz-dual-t1-title", "#dz-dual-t1-hint", () => {
      if (state.dualDemo) setDualDemo(state.dualDemo);
    });
    bindDropzone("#dz-dual-t2", "#file-dual-t2", "dualT2", "#dz-dual-t2-title", "#dz-dual-t2-hint", () => {
      if (state.dualDemo) setDualDemo(state.dualDemo);
    });
    bindDropzone("#dz-single", "#file-single", "single", "#dz-single-title", "#dz-single-hint", () => {
      if (state.singleDemo) setSingleDemo(state.singleDemo);
    });

    $("#btn-run-pipeline").addEventListener("click", runPipeline);
  }

  /* ---------- API Calls ---------- */
  function setLoading(loading, text = "Running Deep U-Net Inference...") {
    const overlay = $("#stage-loader");
    $("#loader-text").textContent = text;
    overlay.classList.toggle("is-visible", loading);
    const runBtn = $("#btn-run-pipeline");
    runBtn.disabled = loading;
    $("#run-btn-label").textContent = loading ? "Processing Pipeline..." : "Run Lake Analysis Pipeline";
  }

  async function loadBenchmark() {
    setLoading(true, "Loading Karakoram multi-temporal benchmark...");
    try {
      const res = await fetch("/api/benchmark");
      if (!res.ok) throw new Error("Failed to load benchmark dataset");
      const data = await res.json();
      applyAnalysisResult(data);
    } catch (err) {
      showToast(err.message || "Error loading benchmark", "error");
    } finally {
      setLoading(false);
    }
  }

  async function runPipeline() {
    if (state.mode === "benchmark") {
      await loadBenchmark();
      return;
    }

    const threshold = $("#ctrl-threshold").value;
    const minPixels = $("#ctrl-min-pixels").value;
    const cloudMasking = $("#ctrl-cloud").checked;
    const smoothContours = $("#ctrl-smooth").checked;

    const fd = new FormData();
    fd.append("threshold", threshold);
    fd.append("min_area_pixels", minPixels);
    fd.append("cloud_masking", String(cloudMasking));
    fd.append("smooth_contours", String(smoothContours));

    let endpoint = "";
    if (state.mode === "split") {
      endpoint = "/api/analyze/split";
      if (!state.splitDemo && !state.files.split) {
        showToast("Upload a side-by-side image or activate the King Salmon demo.", "error");
        return;
      }
      fd.append("use_demo", String(state.splitDemo));
      if (!state.splitDemo && state.files.split) {
        fd.append("file", state.files.split);
      }
      fd.append("epoch1_label", $("#split-ep1").value || "Epoch 1");
      fd.append("epoch2_label", $("#split-ep2").value || "Epoch 2");
      fd.append("scene_title", $("#split-title").value || "Custom Split Comparison");
    } else if (state.mode === "dual") {
      endpoint = "/api/analyze/dual";
      if (!state.dualDemo && (!state.files.dualT1 || !state.files.dualT2)) {
        showToast("Upload both Epoch 1 & Epoch 2 scenes or select a demo preset.", "error");
        return;
      }
      fd.append("demo_preset", state.dualDemo);
      if (!state.dualDemo) {
        fd.append("file_t1", state.files.dualT1);
        fd.append("file_t2", state.files.dualT2);
      }
      fd.append("epoch1_label", $("#dual-ep1").value || "Epoch 1");
      fd.append("epoch2_label", $("#dual-ep2").value || "Epoch 2");
      fd.append("scene_title", $("#dual-title").value || "Custom Multi-Temporal Region");
    } else if (state.mode === "single") {
      endpoint = "/api/analyze/single";
      if (!state.singleDemo && !state.files.single) {
        showToast("Upload a satellite scene or choose a built-in demo sample.", "error");
        return;
      }
      fd.append("demo_preset", state.singleDemo);
      if (!state.singleDemo) {
        fd.append("file", state.files.single);
      }
      fd.append("epoch_label", $("#single-ep").value || "Target Scene");
      fd.append("scene_title", $("#single-title").value || "Delineated Satellite Scene");
    }

    setLoading(true, "Running tiled Gaussian U-Net inference & vectorization...");
    try {
      const res = await fetch(endpoint, { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Inference failed");
      }
      applyAnalysisResult(data);
      showToast(
        `Analysis complete: ${data.kpis.total_lakes} lakes processed in ${(data.elapsed_ms / 1000).toFixed(2)}s`,
        "success"
      );
    } catch (err) {
      showToast(err.message || "Analysis request failed", "error");
    } finally {
      setLoading(false);
    }
  }

  /* ---------- Render Analysis Results ---------- */
  function applyAnalysisResult(data) {
    state.analysis = data;
    const k = data.kpis;

    // Header & Meta badges
    $("#ws-title").textContent = data.title;
    $("#ws-subtitle").textContent = data.is_single_epoch
      ? `Single-scene delineation • ${data.epoch2_label}`
      : `${data.epoch1_label} → ${data.epoch2_label} • Multi-temporal vector matching`;
    $("#pipeline-active-region").textContent = data.title;
    $("#analytics-region-tag").textContent = `${data.title} (${k.total_lakes} lakes)`;
    $("#badge-engine").textContent = data.model_engine;
    $("#badge-latency").textContent = `${(data.elapsed_ms / 1000).toFixed(2)}s`;

    const cloudBadge = $("#badge-cloud");
    if (data.cloud_coverage_pct > 0) {
      cloudBadge.style.display = "inline-flex";
      cloudBadge.textContent = `Cloud screened: ${data.cloud_coverage_pct.toFixed(1)}%`;
    } else {
      cloudBadge.style.display = "none";
    }

    // KPIs
    $("#kpi-total").textContent = k.total_lakes;
    $("#kpi-total-sub").textContent = data.is_single_epoch
      ? `Total surface area: ${k.total_area_t2_sqkm.toFixed(3)} km²`
      : `${k.survived} survived • ${k.total_area_t2_sqkm.toFixed(2)} km² in T2`;
    $("#kpi-new").textContent = data.is_single_epoch ? "—" : k.newly_formed;
    $("#kpi-drained").textContent = data.is_single_epoch ? "—" : k.drained;

    const netEl = $("#kpi-net-pct");
    if (data.is_single_epoch) {
      netEl.textContent = `${k.total_area_t2_sqkm.toFixed(3)} km²`;
      netEl.style.color = "var(--color-accent)";
      $("#kpi-net-sub").textContent = "Detected water surface area";
    } else {
      const sign = k.net_change_pct >= 0 ? "+" : "";
      netEl.textContent = `${sign}${k.net_change_pct.toFixed(1)}%`;
      netEl.style.color = k.net_change_pct >= 0 ? "var(--color-success)" : "var(--color-error)";
      $("#kpi-net-sub").innerHTML = `
        <span style="color:var(--color-success);">+${k.water_increase_sqkm.toFixed(3)} km²</span>
        <span style="color:var(--color-error);">${k.area_decrease_sqkm.toFixed(3)} km²</span>
      `;
    }

    // Panel images & labels
    $("#panel-a-title").textContent = `A. Satellite Overview (${data.epoch2_label})`;
    $("#panel-a-tag").textContent = data.is_single_epoch ? "Input Satellite Capture" : `Epoch: ${data.epoch2_label}`;

    if (data.is_single_epoch) {
      $("#panel-b-title").textContent = "B. Extracted Lake Boundaries";
      $("#panel-b-tags").innerHTML = `<span class="legend-pill"><span class="dot dot--green"></span> Detected Contours</span>`;
      $("#panel-c-title").textContent = "C. U-Net Probability Heatmap";
      $("#panel-c-tags").innerHTML = `<span class="legend-pill">Viridis Water Confidence</span>`;
    } else {
      $("#panel-b-title").textContent = "B. Multi-Temporal Boundaries";
      $("#panel-b-tags").innerHTML = `
        <span class="legend-pill"><span class="dot dot--blue"></span> ${esc(data.epoch1_label)}</span>
        <span class="legend-pill"><span class="dot dot--red"></span> ${esc(data.epoch2_label)}</span>
      `;
      $("#panel-c-title").textContent = "C. Classified Status Markers";
      $("#panel-c-tags").innerHTML = `
        <span class="legend-pill"><span class="dot dot--yellow"></span> Newly Formed</span>
        <span class="legend-pill"><span class="dot dot--green"></span> Survived</span>
        <span class="legend-pill"><span class="dot dot--red"></span> Drained</span>
      `;
    }

    $("#img-panel-a").src = data.images.panel_a || "";
    $("#img-panel-b").src = data.images.panel_b || "";
    $("#img-panel-c").src = data.images.panel_c || "";

    // Update Swipe & Export Buttons
    const hasProb = Boolean(data.images.prob_map);
    ["#swipe-left-select", "#swipe-right-select"].forEach((sel) => {
      const el = $(sel);
      let opt = el.querySelector('option[value="prob_map"]');
      if (hasProb && !opt) {
        opt = document.createElement("option");
        opt.value = "prob_map";
        opt.textContent = "Probability Heatmap";
        el.appendChild(opt);
      } else if (!hasProb && opt) {
        if (el.value === "prob_map") el.value = "panel_b";
        opt.remove();
      }
    });
    updateSwipeImages();

    // Update status filter pills based on single vs multi-epoch
    $$("[data-status-filter]").forEach((btn) => {
      const st = btn.dataset.statusFilter;
      if (st === "ALL") return;
      btn.style.display = data.is_single_epoch ? "none" : "inline-flex";
    });
    if (data.is_single_epoch && state.tableFilterStatus !== "ALL") {
      state.tableFilterStatus = "ALL";
      $$("[data-status-filter]").forEach((b) =>
        b.classList.toggle("is-active", b.dataset.statusFilter === "ALL")
      );
    }

    const hasRecords = (data.lakes || []).length > 0;
    $("#exp-csv").disabled = !hasRecords;
    $("#exp-geojson").disabled = !hasRecords;
    $("#exp-shp").disabled = !hasRecords;

    // Render Map, Charts, and Table
    renderMap(data);
    renderCharts(data);
    renderTable();
  }

  /* ---------- View Switcher & Swipe Inspector ---------- */
  function setView(view) {
    state.view = view;
    $$("[data-view]").forEach((btn) => {
      const active = btn.dataset.view === view;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", String(active));
    });

    const showAll = view === "all";
    $("#view-panels").style.display = showAll || view === "panels" ? "block" : "none";
    $("#view-swipe").style.display = view === "swipe" ? "block" : "none";
    $("#view-map").style.display = showAll || view === "map" ? "block" : "none";
    $("#view-map").style.marginTop = showAll ? "18px" : "0";

    if ((showAll || view === "map") && state.map) {
      setTimeout(() => {
        state.map.invalidateSize();
        if (state.analysis) {
          fitMapToAnalysis(state.analysis);
        }
      }, 80);
    }
  }

  function updateSwipeImages() {
    if (!state.analysis) return;
    const leftKey = $("#swipe-left-select").value;
    const rightKey = $("#swipe-right-select").value;
    const labels = {
      panel_a: "A. Overview",
      panel_b: state.analysis.is_single_epoch ? "B. Boundaries" : "B. Multi-Epoch Boundaries",
      panel_c: state.analysis.is_single_epoch ? "C. Probability Map" : "C. Classified Markers",
      prob_map: "Probability Heatmap",
    };
    $("#swipe-img-left").src = state.analysis.images[leftKey] || "";
    $("#swipe-img-right").src = state.analysis.images[rightKey] || "";
    $("#swipe-lbl-left").textContent = labels[leftKey] || leftKey;
    $("#swipe-lbl-right").textContent = labels[rightKey] || rightKey;
  }

  function setSwipePosition(pct) {
    state.swipePct = Math.max(2, Math.min(98, pct));
    $("#swipe-top-layer").style.clipPath = `inset(0 ${100 - state.swipePct}% 0 0)`;
    $("#swipe-divider").style.left = `${state.swipePct}%`;
  }

  function initViewControls() {
    $$("[data-view]").forEach((btn) => {
      btn.addEventListener("click", () => setView(btn.dataset.view));
    });
    $("#btn-map-to-swipe").addEventListener("click", () => setView("swipe"));

    $("#swipe-left-select").addEventListener("change", updateSwipeImages);
    $("#swipe-right-select").addEventListener("change", updateSwipeImages);

    const stage = $("#swipe-stage");
    let dragging = false;
    const handleMove = (clientX) => {
      const rect = stage.getBoundingClientRect();
      if (!rect.width) return;
      const pct = ((clientX - rect.left) / rect.width) * 100;
      setSwipePosition(pct);
    };
    stage.addEventListener("mousedown", (e) => {
      dragging = true;
      handleMove(e.clientX);
    });
    window.addEventListener("mousemove", (e) => {
      if (dragging) handleMove(e.clientX);
    });
    window.addEventListener("mouseup", () => {
      dragging = false;
    });
    stage.addEventListener("touchstart", (e) => {
      dragging = true;
      if (e.touches[0]) handleMove(e.touches[0].clientX);
    }, { passive: true });
    window.addEventListener("touchmove", (e) => {
      if (dragging && e.touches[0]) handleMove(e.touches[0].clientX);
    }, { passive: true });
    window.addEventListener("touchend", () => {
      dragging = false;
    });

    // Modal Lightbox
    const modal = $("#image-modal");
    $$("[data-zoom-panel]").forEach((el) => {
      el.addEventListener("click", () => {
        if (!state.analysis) return;
        const key = el.dataset.zoomPanel;
        const url = state.analysis.images[key];
        if (!url) return;
        const titles = {
          panel_a: $("#panel-a-title").textContent,
          panel_b: $("#panel-b-title").textContent,
          panel_c: $("#panel-c-title").textContent,
        };
        $("#modal-title").textContent = titles[key] || "Panel Inspection";
        $("#modal-img").src = url;
        $("#modal-download-btn").href = url;
        $("#modal-download-btn").download = `${state.analysis.analysis_id}_${key}.jpg`;
        modal.classList.add("is-open");
      });
    });

    $("#modal-close-btn").addEventListener("click", () => modal.classList.remove("is-open"));
    modal.addEventListener("click", (e) => {
      if (e.target === modal) modal.classList.remove("is-open");
    });
    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") modal.classList.remove("is-open");
    });
  }

  /* ---------- Interactive Leaflet Satellite Map ---------- */
  function initMap() {
    if (typeof window.L === "undefined") {
      $("#leaflet-map").innerHTML = `<div style="height:100%;display:grid;place-items:center;padding:24px;text-align:center;color:var(--color-text-faint);">
        <div><p style="font-weight:600;color:var(--color-text-primary);margin-bottom:6px;">Interactive Satellite Tiles Unavailable Offline</p>
        <p style="font-size:13px;">Switch to 3-Panel Scientific or Swipe Compare to inspect segmentation overlays.</p></div></div>`;
      return;
    }

    const map = L.map("leaflet-map", {
      center: [36.58, 74.65],
      zoom: 11,
      zoomControl: true,
    });

    const esri = L.tileLayer(
      "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
      { attribution: "Esri World Imagery", maxZoom: 18 }
    );
    const googleSat = L.tileLayer(
      "https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
      { attribution: "Google Satellite", maxZoom: 19 }
    );
    const cartoDark = L.tileLayer(
      "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
      { attribution: "CartoDB Dark Matter", maxZoom: 19 }
    );
    const cartoLight = L.tileLayer(
      "https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png",
      { attribution: "CartoDB Positron", maxZoom: 19 }
    );

    esri.addTo(map);
    const overlays = L.layerGroup().addTo(map);

    L.control.layers(
      {
        "Esri World Satellite": esri,
        "Google Earth Satellite": googleSat,
        "CartoDB Dark": cartoDark,
        "CartoDB Light": cartoLight,
      },
      {},
      { collapsed: false }
    ).addTo(map);
    L.control.scale({ metric: true, imperial: false }).addTo(map);

    state.map = map;
    state.mapLayers = overlays;
  }

  function fitMapToAnalysis(data) {
    if (!state.map) return;
    const layers = state.mapLayers;
    if (data.has_geo && layers && layers.getLayers().length > 0) {
      const bounds = L.latLngBounds([]);
      layers.eachLayer((l) => {
        if (typeof l.getBounds === "function") {
          const b = l.getBounds();
          if (b.isValid()) bounds.extend(b);
        } else if (typeof l.getLatLng === "function") {
          bounds.extend(l.getLatLng());
        }
      });
      if (bounds.isValid()) {
        state.map.fitBounds(bounds.pad(0.18));
        return;
      }
    }
    state.map.setView([data.center_lat || 36.58, data.center_lon || 74.65], data.zoom || 11);
  }

  function renderMap(data) {
    if (!state.map || !state.mapLayers) return;
    state.mapLayers.clearLayers();
    state.markerIndex.clear();

    const notice = $("#map-notice");
    if (!data.has_geo) {
      notice.style.display = "flex";
      $("#map-notice-text").textContent =
        "Pixel-space image detected (JPG/PNG). Upload a georeferenced GeoTIFF to project boundaries onto Earth coordinates.";
      state.map.setView([data.center_lat || 36.58, data.center_lon || 74.65], data.zoom || 10);
      return;
    }
    notice.style.display = "none";

    if (data.geojson?.epoch1) {
      L.geoJSON(data.geojson.epoch1, {
        style: {
          color: "#3b82f6",
          weight: 2,
          fillColor: "#60a5fa",
          fillOpacity: 0.22,
        },
        onEachFeature: (feat, layer) => {
          const p = feat.properties || {};
          layer.bindTooltip(`${p.lake_id || "Epoch 1"} • ${Number(p.area_sqkm || 0).toFixed(3)} km²`);
        },
      }).addTo(state.mapLayers);
    }

    if (data.geojson?.epoch2) {
      L.geoJSON(data.geojson.epoch2, {
        style: {
          color: "#ef4444",
          weight: 2,
          fillColor: "#f87171",
          fillOpacity: 0.22,
        },
        onEachFeature: (feat, layer) => {
          const p = feat.properties || {};
          layer.bindTooltip(`${p.lake_id || "Epoch 2"} • ${Number(p.area_sqkm || 0).toFixed(3)} km²`);
        },
      }).addTo(state.mapLayers);
    }

    if (data.geojson?.classified?.features) {
      const lookup = new Map((data.lakes || []).map((l) => [l.lake_id, l]));
      for (const feat of data.geojson.classified.features) {
        const p = feat.properties || {};
        const rec = lookup.get(p.lake_id) || p;
        const status = rec.status || "Detected";
        const color = STATUS_COLORS[status] || "#3b82f6";
        let lat = Number(rec.centroid_lat);
        let lon = Number(rec.centroid_lon);
        if (!Number.isFinite(lat) || !Number.isFinite(lon)) {
          try {
            const center = L.geoJSON(feat).getBounds().getCenter();
            lat = center.lat;
            lon = center.lng;
          } catch {
            continue;
          }
        }
        if (Math.abs(lat) > 90 || Math.abs(lon) > 180) continue;

        const marker = L.circleMarker([lat, lon], {
          radius: 7,
          color: "#ffffff",
          weight: 1.5,
          fillColor: color,
          fillOpacity: 0.95,
        });

        const chg = Number(rec.area_change_pct || 0);
        const a1 = Number(rec.area_t1_sqkm ?? 0);
        const a2 = Number(rec.area_t2_sqkm ?? rec.area_sqkm ?? 0);
        marker.bindPopup(`
          <div style="font-family:Inter,sans-serif;font-size:12.5px;min-width:175px;line-height:1.45;">
            <strong style="font-size:14px;">${esc(rec.lake_id)}</strong><br/>
            <span style="color:${color};font-weight:600;">${esc(status)}</span>
            ${rec.screening_priority ? `• Priority: <b>${esc(rec.screening_priority)}</b>` : ""}<br/>
            <hr style="margin:5px 0;border:none;border-top:1px solid #e5e7eb;"/>
            <b>${esc(data.epoch1_label)}:</b> ${a1.toFixed(3)} km²<br/>
            <b>${esc(data.epoch2_label)}:</b> ${a2.toFixed(3)} km²<br/>
            <b>Delta:</b> ${chg >= 0 ? "+" : ""}${chg.toFixed(1)}%<br/>
            <b>Coords:</b> ${lat.toFixed(4)}°N, ${lon.toFixed(4)}°E
          </div>
        `);
        marker.bindTooltip(`${rec.lake_id} — ${status} (${chg >= 0 ? "+" : ""}${chg.toFixed(1)}%)`);
        marker.addTo(state.mapLayers);
        state.markerIndex.set(rec.lake_id, marker);
      }
    }

    fitMapToAnalysis(data);
  }

  /* ---------- Interactive SVG Charts ---------- */
  function renderCharts(data) {
    const lakes = data.lakes || [];
    const donutContainer = $("#donut-chart-container");
    const histContainer = $("#hist-chart-container");
    $("#donut-total-sub").textContent = `${lakes.length} tracked features`;

    if (lakes.length === 0) {
      donutContainer.innerHTML = `<p style="color:var(--color-text-faint);font-size:13px;">No water bodies detected above the active threshold.</p>`;
      histContainer.innerHTML = `<p style="color:var(--color-text-faint);font-size:13px;">Adjust probability threshold or minimum lake size to inspect distribution.</p>`;
      return;
    }

    // 1. Donut Chart
    const groups = {};
    lakes.forEach((l) => {
      const s = l.status || "Detected";
      if (!groups[s]) groups[s] = { count: 0, area: 0 };
      groups[s].count += 1;
      groups[s].area += Number(l.area_t2_sqkm || l.area_t1_sqkm || 0);
    });

    const entries = Object.entries(groups);
    const total = lakes.length;
    const radius = 58;
    const circ = 2 * Math.PI * radius;
    let offset = 0;

    const arcs = entries
      .map(([status, info]) => {
        const len = (info.count / total) * circ;
        const color = STATUS_COLORS[status] || "#3b82f6";
        const dash = `${len} ${circ - len}`;
        const seg = `<circle cx="80" cy="80" r="${radius}" fill="none" stroke="${color}" stroke-width="22" stroke-dasharray="${dash}" stroke-dashoffset="${-offset}" transform="rotate(-90 80 80)">
          <title>${esc(status)}: ${info.count} lakes (${((info.count / total) * 100).toFixed(1)}%)</title>
        </circle>`;
        offset += len;
        return seg;
      })
      .join("");

    const legendRows = entries
      .map(([status, info]) => {
        const color = STATUS_COLORS[status] || "#3b82f6";
        const pct = ((info.count / total) * 100).toFixed(1);
        return `
          <div class="donut-legend__row">
            <span class="dot" style="background:${color};"></span>
            <span style="font-weight:500;">${esc(status)}</span>
            <span class="mono tabular" style="color:var(--color-text-faint);">${info.area.toFixed(2)} km²</span>
            <span class="mono tabular" style="font-weight:600;">${info.count} (${pct}%)</span>
          </div>
        `;
      })
      .join("");

    donutContainer.innerHTML = `
      <svg width="160" height="160" viewBox="0 0 160 160" aria-label="Lake classification donut chart" style="flex-shrink:0;">
        <circle cx="80" cy="80" r="${radius}" fill="none" stroke="var(--color-border)" stroke-width="22" />
        ${arcs}
        <text x="80" y="76" text-anchor="middle" fill="var(--color-text-primary)" font-family="var(--font-display)" font-size="22" font-weight="600">${total}</text>
        <text x="80" y="95" text-anchor="middle" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="10">LAKES</text>
      </svg>
      <div class="donut-legend">${legendRows}</div>
    `;

    // 2. Surface Area Histogram
    const areas = lakes.map((l) => Math.max(Number(l.area_t2_sqkm || 0), Number(l.area_t1_sqkm || 0)));
    const maxArea = Math.max(...areas, 0.01);
    const numBins = 8;
    const step = maxArea / numBins;
    const bins = Array.from({ length: numBins }, (_, i) => ({
      lo: i * step,
      hi: (i + 1) * step,
      count: 0,
    }));

    areas.forEach((a) => {
      const idx = Math.min(numBins - 1, Math.floor(a / step));
      bins[idx].count += 1;
    });

    const maxCount = Math.max(...bins.map((b) => b.count), 1);
    $("#hist-summary-sub").textContent = `Max: ${maxArea.toFixed(3)} km²`;

    const W = 520;
    const H = 195;
    const pad = { top: 14, right: 12, bottom: 32, left: 32 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;
    const barGap = 8;
    const barW = (plotW - barGap * (numBins - 1)) / numBins;

    const gridLines = [0, 0.5, 1]
      .map((f) => {
        const y = pad.top + plotH * (1 - f);
        const val = Math.round(maxCount * f);
        return `
          <line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="var(--color-border)" stroke-dasharray="3 3" />
          <text x="${pad.left - 6}" y="${y + 4}" text-anchor="end" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="10">${val}</text>
        `;
      })
      .join("");

    const bars = bins
      .map((b, i) => {
        const bh = (b.count / maxCount) * plotH;
        const x = pad.left + i * (barW + barGap);
        const y = pad.top + plotH - bh;
        const lbl = b.hi < 1 ? b.hi.toFixed(2) : b.hi.toFixed(1);
        return `
          <g>
            <rect x="${x}" y="${y}" width="${barW}" height="${Math.max(bh, 2)}" rx="2" fill="var(--color-accent)" opacity="0.88">
              <title>${b.lo.toFixed(3)} – ${b.hi.toFixed(3)} km²: ${b.count} lakes</title>
            </rect>
            ${b.count > 0 ? `<text x="${x + barW / 2}" y="${Math.max(y - 4, 11)}" text-anchor="middle" fill="var(--color-text-secondary)" font-family="var(--font-mono)" font-size="10">${b.count}</text>` : ""}
            <text x="${x + barW / 2}" y="${H - 10}" text-anchor="middle" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="9.5">${lbl}</text>
          </g>
        `;
      })
      .join("");

    histContainer.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" style="display:block;overflow:visible;" aria-label="Surface area distribution histogram">
        ${gridLines}
        ${bars}
        <text x="${W / 2}" y="${H}" text-anchor="middle" fill="var(--color-text-faint)" font-family="var(--font-mono)" font-size="10">Upper Bin Bound (km²)</text>
      </svg>
    `;
  }

  /* ---------- Lake Inventory & Screening Priority Table ---------- */
  function statusBadgeHtml(status) {
    if (status === "Newly Formed") return `<span class="product-badge product-badge--warn">Newly Formed</span>`;
    if (status === "Survived") return `<span class="product-badge product-badge--ok">Survived</span>`;
    if (status === "Drained") return `<span class="product-badge product-badge--err">Drained</span>`;
    return `<span class="product-badge product-badge--info">${esc(status)}</span>`;
  }

  function priorityBadgeHtml(prio) {
    if (prio === "High") return `<span class="product-badge product-badge--err">High</span>`;
    if (prio === "Watch") return `<span class="product-badge product-badge--warn">Watch</span>`;
    return `<span class="product-badge product-badge--ok">Routine</span>`;
  }

  function renderTable() {
    const body = $("#lake-table-body");
    const lakes = state.analysis?.lakes || [];
    const q = state.tableSearch.trim().toLowerCase();

    let filtered = lakes.filter((l) => {
      if (state.tableFilterStatus !== "ALL" && l.status !== state.tableFilterStatus) return false;
      if (state.tableFilterPriority !== "ALL" && l.screening_priority !== state.tableFilterPriority) return false;
      if (q && !String(l.lake_id || "").toLowerCase().includes(q)) return false;
      return true;
    });

    filtered.sort((a, b) => {
      const av = a[state.sortKey];
      const bv = b[state.sortKey];
      if (typeof av === "number" && typeof bv === "number") {
        return state.sortAsc ? av - bv : bv - av;
      }
      return state.sortAsc
        ? String(av || "").localeCompare(String(bv || ""))
        : String(bv || "").localeCompare(String(av || ""));
    });

    $("#table-count-label").textContent = `Showing ${filtered.length} of ${lakes.length} lakes`;

    if (filtered.length === 0) {
      body.innerHTML = `<tr><td colspan="10" style="text-align:center;padding:28px;color:var(--color-text-faint);">No lakes match the active filters.</td></tr>`;
      return;
    }

    body.innerHTML = filtered
      .map((row) => {
        const net = Number(row.area_change_sqkm || 0);
        const pct = Number(row.area_change_pct || 0);
        const score = Number(row.screening_score || 0);
        const lat = row.centroid_lat != null ? Number(row.centroid_lat).toFixed(3) : "—";
        const lon = row.centroid_lon != null ? Number(row.centroid_lon).toFixed(3) : "—";
        const deltaColor = net > 0 ? "var(--color-success)" : net < 0 ? "var(--color-error)" : "var(--color-text-secondary)";

        return `
          <tr data-lake-id="${esc(row.lake_id)}">
            <td class="mono" style="font-weight:600;">${esc(row.lake_id)}</td>
            <td>${statusBadgeHtml(row.status)}</td>
            <td class="mono">${Number(row.area_t1_sqkm || 0).toFixed(4)}</td>
            <td class="mono">${Number(row.area_t2_sqkm || 0).toFixed(4)}</td>
            <td class="mono" style="color:${deltaColor};font-weight:500;">${net >= 0 ? "+" : ""}${net.toFixed(4)}</td>
            <td class="mono" style="color:${deltaColor};">${pct >= 0 ? "+" : ""}${pct.toFixed(1)}%</td>
            <td>
              <div class="score-bar">
                <div class="score-bar__track"><div class="score-bar__fill" style="width:${score}%;"></div></div>
                <span class="mono" style="font-size:12px;">${score}</span>
              </div>
            </td>
            <td>${priorityBadgeHtml(row.screening_priority)}</td>
            <td style="color:var(--color-text-secondary);">${esc(row.recommended_action)}</td>
            <td class="mono" style="color:var(--color-text-faint);">${lat}, ${lon}</td>
          </tr>
        `;
      })
      .join("");

    $$("#lake-table-body tr[data-lake-id]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const lid = tr.dataset.lakeId;
        const marker = state.markerIndex.get(lid);
        if (state.analysis?.has_geo && marker && state.map) {
          if (state.view !== "all" && state.view !== "map") {
            setView("map");
          }
          $("#view-map").scrollIntoView({ behavior: "smooth", block: "center" });
          setTimeout(() => {
            state.map.setView(marker.getLatLng(), 13);
            marker.openPopup();
          }, 180);
        } else {
          showToast(`Selected ${lid} (inspect in 3-Panel or Swipe Compare)`, "info");
        }
      });
    });
  }

  function initTableAndExports() {
    $$("[data-status-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.tableFilterStatus = btn.dataset.statusFilter;
        $$("[data-status-filter]").forEach((b) => b.classList.remove("is-active"));
        btn.classList.add("is-active");
        renderTable();
      });
    });

    $("#priority-filter").addEventListener("change", (e) => {
      state.tableFilterPriority = e.target.value;
      renderTable();
    });

    $("#table-search").addEventListener("input", (e) => {
      state.tableSearch = e.target.value;
      renderTable();
    });

    $$("th[data-sort]").forEach((th) => {
      th.addEventListener("click", () => {
        const key = th.dataset.sort;
        if (state.sortKey === key) {
          state.sortAsc = !state.sortAsc;
        } else {
          state.sortKey = key;
          state.sortAsc = key === "lake_id" || key === "status";
        }
        renderTable();
      });
    });

    const triggerDownload = (fmt) => {
      if (!state.analysis) return;
      const url = `/api/export/${state.analysis.analysis_id}/${fmt}`;
      const a = document.createElement("a");
      a.href = url;
      a.download = "";
      document.body.appendChild(a);
      a.click();
      a.remove();
    };

    $("#exp-shp").addEventListener("click", () => triggerDownload("shapefile"));
    $("#exp-geojson").addEventListener("click", () => triggerDownload("geojson"));
    $("#exp-csv").addEventListener("click", () => triggerDownload("csv"));
  }

  /* ---------- Health Probe ---------- */
  async function checkHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) return;
      const h = await res.json();
      $("#promo-device-pill").textContent = `Compute: ${String(h.device || "cpu").toUpperCase()}`;
      const weightsOk = h.models?.multiband_unet && h.models?.rgb_fallback_unet;
      $("#pipeline-weights-badge").textContent = weightsOk ? "Weights Loaded (7-Ch + RGB)" : "Fallback Mode";
      $("#footer-health-status").textContent = `All Inference Engines Operational (${String(h.device || "cpu").toUpperCase()})`;
    } catch {
      $("#promo-device-pill").textContent = "Compute: Offline";
    }
  }

  /* ---------- Boot ---------- */
  document.addEventListener("DOMContentLoaded", () => {
    initTheme();
    initHeroAndTopology();
    initControls();
    initViewControls();
    initMap();
    setView("all");
    initTableAndExports();
    checkHealth();
    loadBenchmark();
  });
})();
