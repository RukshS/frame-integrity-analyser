#!/usr/bin/env python3
"""Flask web server — Frame Fidelity Analyser."""

import os
import base64
import tempfile

import cv2
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from werkzeug.utils import secure_filename

from analysis_core import run_analysis

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024   # 50 MB hard limit

# Allow cross-origin requests so a Vercel-hosted frontend can call this API.
# Restrict origins via the ALLOWED_ORIGINS env var in production, e.g.:
#   ALLOWED_ORIGINS=https://your-app.vercel.app
_origins = os.environ.get("ALLOWED_ORIGINS", "*")
CORS(app, resources={r"/analyze": {"origins": _origins}})

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}

ARTIFACT_NAMES = [
    "edges_original.png",
    "edges_filtered.png",
    "edges_diff.png",
    "depth_original.png",
    "depth_filtered.png",
    "normals_original.png",
    "normals_filtered.png",
    "heatmap_diff.png",
    "flow_magnitude.png",
]


def _allowed(filename: str) -> bool:
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


@app.route("/health")
def health():
    """Lightweight liveness probe for Railway / load balancers."""
    return jsonify({"status": "ok"})


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    if "original" not in request.files or "filtered" not in request.files:
        return jsonify({"error": "Both 'original' and 'filtered' image files are required."}), 400

    orig_file = request.files["original"]
    filt_file = request.files["filtered"]

    if not orig_file.filename or not filt_file.filename:
        return jsonify({"error": "No file selected."}), 400

    if not _allowed(secure_filename(orig_file.filename)) or \
       not _allowed(secure_filename(filt_file.filename)):
        return jsonify({"error": "Unsupported file type. Use PNG, JPG, JPEG, WebP, or BMP."}), 400

    with tempfile.TemporaryDirectory() as tmp:
        orig_path = os.path.join(tmp, "original.png")
        filt_path = os.path.join(tmp, "filtered.png")
        orig_file.save(orig_path)
        filt_file.save(filt_path)

        orig_bgr = cv2.imread(orig_path)
        filt_bgr = cv2.imread(filt_path)

        if orig_bgr is None or filt_bgr is None:
            return jsonify({"error": "Could not decode one or both images. Ensure files are valid images."}), 400

        try:
            report = run_analysis(orig_bgr, filt_bgr, tmp)
        except Exception as exc:
            return jsonify({"error": f"Analysis failed: {exc}"}), 500

        artifacts: dict[str, str] = {}
        for name in ARTIFACT_NAMES:
            path = os.path.join(tmp, name)
            if os.path.exists(path):
                with open(path, "rb") as fh:
                    artifacts[name] = base64.b64encode(fh.read()).decode()

        return jsonify({"report": report, "artifacts": artifacts})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)
