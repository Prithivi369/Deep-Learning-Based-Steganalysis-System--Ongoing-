"""
web/app.py

Flask backend for the Steganography Detection Platform.

Routes
------
POST /api/encode    — image + message + method → stego image (PNG download)
POST /api/detect    — image → prediction JSON
POST /api/analyze   — original + stego → heatmap PNG
GET  /api/research  — results/summary.json
GET  /              — serves static/index.html
"""

import io
import json
import os
from pathlib import Path

from flask import Flask, jsonify, request, send_file, send_from_directory

from stego_engine import encode_lsb, encode_pvd, encode_hamming, pixel_diff_heatmap
from inference import get_detector, list_available_experiments

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
RESULTS_PATH = REPO_ROOT / "results" / "summary.json"

MAX_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MB
ALLOWED_MIMETYPES = {"image/jpeg", "image/png", "image/bmp", "image/tiff", "image/webp"}

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _read_image(file_storage):
    """Read a FileStorage object into a PIL Image. Raises ValueError on bad input."""
    from PIL import Image

    if file_storage is None or file_storage.filename == "":
        raise ValueError("No image provided.")

    if file_storage.mimetype and file_storage.mimetype not in ALLOWED_MIMETYPES:
        raise ValueError(
            f"Unsupported file type '{file_storage.mimetype}'. "
            f"Upload a JPEG, PNG, BMP, TIFF, or WebP image."
        )

    data = file_storage.read()
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"Image too large ({len(data)//1024//1024} MB). Max 20 MB.")

    return Image.open(io.BytesIO(data))


def _image_to_response(img, filename: str = "result.png"):
    """Return a Flask response that serves a PIL Image as a PNG download."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return send_file(
        buf,
        mimetype="image/png",
        as_attachment=True,
        download_name=filename,
    )


def _error(msg: str, code: int = 400):
    return jsonify({"error": msg}), code


# ── Static file serving ────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory(str(STATIC_DIR), "index.html")


# ── API routes ─────────────────────────────────────────────────────────────────

@app.route("/api/encode", methods=["POST"])
def api_encode():
    """
    Encode a message into an image using the chosen steganography method.

    Form fields
    -----------
    image  : file   — the cover image
    message: str    — text to hide
    method : str    — "lsb" | "pvd" | "hamming"
    """
    try:
        img = _read_image(request.files.get("image"))
        message = request.form.get("message", "")
        method = request.form.get("method", "lsb").lower()

        if not message:
            return _error("Message is empty.")
        if method not in ("lsb", "pvd", "hamming"):
            return _error(f"Unknown method '{method}'. Choose lsb, pvd, or hamming.")

        if method == "lsb":
            stego = encode_lsb(img, message)
        elif method == "pvd":
            stego = encode_pvd(img, message)
        else:
            stego = encode_hamming(img, message)

        return _image_to_response(stego, filename=f"stego_{method}.png")

    except ValueError as e:
        return _error(str(e))
    except Exception as e:
        app.logger.exception("Encode error")
        return _error(f"Internal error: {e}", 500)


@app.route("/api/detect", methods=["POST"])
def api_detect():
    """
    Classify an image as clean or stego (and which method).

    Form fields
    -----------
    image      : file   — image to classify
    experiment : str    — experiment ID to use (default: E5)
    """
    try:
        img = _read_image(request.files.get("image"))
        exp_id = request.form.get("experiment", "E5").upper()

        available = list_available_experiments()
        if not available:
            return _error(
                "No trained checkpoints found. Run training first.", 503
            )
        if exp_id not in available:
            return _error(
                f"Checkpoint for {exp_id} not found. Available: {available}"
            )

        detector = get_detector(exp_id)
        result = detector.predict(img)
        result["experiment"] = exp_id
        result["available_experiments"] = available
        return jsonify(result)

    except FileNotFoundError as e:
        return _error(str(e), 503)
    except ValueError as e:
        return _error(str(e))
    except Exception as e:
        app.logger.exception("Detect error")
        return _error(f"Internal error: {e}", 500)


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    """
    Return a pixel-difference heatmap between original and stego images.

    Form fields
    -----------
    original : file — original cover image
    stego    : file — stego image (same dimensions)
    amplify  : int  — difference amplification factor (default: 10)
    """
    try:
        original = _read_image(request.files.get("original"))
        stego = _read_image(request.files.get("stego"))

        amplify = int(request.form.get("amplify", 10))
        if amplify < 1 or amplify > 1000:
            return _error("amplify must be between 1 and 1000.")

        if original.size != stego.size:
            return _error(
                f"Image dimensions do not match: {original.size} vs {stego.size}"
            )

        heatmap = pixel_diff_heatmap(original, stego, amplify=amplify)
        return _image_to_response(heatmap, filename="heatmap.png")

    except ValueError as e:
        return _error(str(e))
    except Exception as e:
        app.logger.exception("Analyze error")
        return _error(f"Internal error: {e}", 500)


@app.route("/api/research", methods=["GET"])
def api_research():
    """Serve the experiment summary JSON produced by run_experiments.py."""
    if not RESULTS_PATH.exists():
        return _error("Results not yet available. Run training first.", 503)

    with open(RESULTS_PATH) as f:
        data = json.load(f)
    return jsonify(data)


@app.route("/api/health", methods=["GET"])
def api_health():
    """Simple health check."""
    return jsonify({
        "status": "ok",
        "available_experiments": list_available_experiments(),
        "results_ready": RESULTS_PATH.exists(),
    })


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    print(f"\n  Starting Flask on http://localhost:{port}/")
    print(f"  Available experiments: {list_available_experiments()}\n")
    app.run(host="0.0.0.0", port=port, debug=debug)
