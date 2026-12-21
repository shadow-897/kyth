"""
End-to-end integration tests for the kyth FastAPI backend.
Verifies HTML delivery, health status, benchmark loading, split/dual/single U-Net inference,
image rendering, sample downloads, and CSV/GeoJSON/Shapefile exports.
"""

import io
import json
import unittest
from zipfile import ZipFile

from fastapi.testclient import TestClient
from PIL import Image
import numpy as np

from dashboard.server import app


class TestWebAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_root_and_static_assets(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn("kyth", res.text)
        self.assertIn("/static/styles.css", res.text)
        self.assertIn("/static/app.js", res.text)

        css = self.client.get("/static/styles.css")
        self.assertEqual(css.status_code, 200)
        js = self.client.get("/static/app.js")
        self.assertEqual(js.status_code, 200)

        ico = self.client.get("/favicon.ico")
        self.assertEqual(ico.status_code, 200)
        png_icon = self.client.get("/static/assets/kyth-icon.png")
        self.assertEqual(png_icon.status_code, 200)

    def test_health_endpoint(self):
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "operational")
        self.assertIn("models", data)
        self.assertTrue(data["samples"]["benchmark"])

    def test_benchmark_and_exports(self):
        res = self.client.get("/api/benchmark")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["analysis_id"], "benchmark")
        self.assertTrue(data["has_geo"])
        self.assertGreater(data["kpis"]["total_lakes"], 0)
        self.assertIn("panel_a", data["images"])
        self.assertIn("panel_b", data["images"])
        self.assertIn("panel_c", data["images"])

        # Panel images
        for panel in ["panel_a", "panel_b", "panel_c"]:
            img_res = self.client.get(data["images"][panel])
            self.assertEqual(img_res.status_code, 200)
            self.assertEqual(img_res.headers["content-type"], "image/jpeg")

        # Exports
        csv_res = self.client.get("/api/export/benchmark/csv")
        self.assertEqual(csv_res.status_code, 200)
        self.assertIn("lake_id", csv_res.text)

        geo_res = self.client.get("/api/export/benchmark/geojson")
        self.assertEqual(geo_res.status_code, 200)
        geo_json = json.loads(geo_res.text)
        self.assertEqual(geo_json["type"], "FeatureCollection")

        shp_res = self.client.get("/api/export/benchmark/shapefile")
        self.assertEqual(shp_res.status_code, 200)
        with ZipFile(io.BytesIO(shp_res.content)) as zf:
            names = zf.namelist()
            self.assertTrue(any(n.endswith(".shp") for n in names))
            self.assertTrue(any(n.endswith(".dbf") for n in names))

    def test_split_demo_inference(self):
        res = self.client.post(
            "/api/analyze/split",
            data={
                "use_demo": "true",
                "threshold": "0.45",
                "min_area_pixels": "15",
                "epoch1_label": "Jan 2024",
                "epoch2_label": "Jan 2025",
                "scene_title": "King Salmon Test",
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertGreater(data["kpis"]["total_lakes"], 0)
        self.assertIn("prob_map", data["images"])
        img_res = self.client.get(data["images"]["panel_b"])
        self.assertEqual(img_res.status_code, 200)

    def test_dual_upload_and_single_upload(self):
        # Create synthetic RGB test images with a blue/teal water patch
        arr1 = np.full((128, 128, 3), 120, dtype=np.uint8)
        arr1[40:70, 40:70] = [20, 140, 210]
        arr2 = np.full((128, 128, 3), 120, dtype=np.uint8)
        arr2[35:80, 35:80] = [20, 140, 210]

        buf1, buf2 = io.BytesIO(), io.BytesIO()
        Image.fromarray(arr1).save(buf1, format="PNG")
        Image.fromarray(arr2).save(buf2, format="PNG")
        buf1.seek(0)
        buf2.seek(0)

        dual_res = self.client.post(
            "/api/analyze/dual",
            files={
                "file_t1": ("t1.png", buf1.getvalue(), "image/png"),
                "file_t2": ("t2.png", buf2.getvalue(), "image/png"),
            },
            data={"threshold": "0.45", "min_area_pixels": "10"},
        )
        self.assertEqual(dual_res.status_code, 200)
        self.assertEqual(dual_res.json()["mode"], "dual")

        single_res = self.client.post(
            "/api/analyze/single",
            files={"file": ("scene.png", buf2.getvalue(), "image/png")},
            data={"threshold": "0.45", "min_area_pixels": "10"},
        )
        self.assertEqual(single_res.status_code, 200)
        single_data = single_res.json()
        self.assertTrue(single_data["is_single_epoch"])

    def test_geotiff_dual_preset_and_sample_download(self):
        res = self.client.post(
            "/api/analyze/dual",
            data={
                "demo_preset": "sentinel2_geotiff",
                "threshold": "0.50",
                "min_area_pixels": "20",
                "cloud_masking": "true",
                "smooth_contours": "true",
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["has_geo"])
        self.assertIn("7-Ch Multispectral U-Net", data["model_engine"])
        self.assertGreater(data["kpis"]["total_lakes"], 0)

        sample_res = self.client.get("/api/samples/king_salmon_comparison.jpg")
        self.assertEqual(sample_res.status_code, 200)
        self.assertGreater(len(sample_res.content), 1000)

    def test_validation_errors(self):
        bad_split = self.client.post("/api/analyze/split", data={"use_demo": "false"})
        self.assertEqual(bad_split.status_code, 400)

        bad_sample = self.client.get("/api/samples/nonexistent.jpg")
        self.assertEqual(bad_sample.status_code, 404)


if __name__ == "__main__":
    unittest.main()
