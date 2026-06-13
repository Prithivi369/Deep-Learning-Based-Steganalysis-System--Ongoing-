"""
web/stego_engine.py

In-memory wrappers for LSB, PVD, and Hamming steganography encoders.
Accepts and returns PIL Images — no disk I/O.
"""

import random
import sys
from pathlib import Path
import numpy as np
from PIL import Image

# Make custom_stego_implement importable
_IMPL_DIR = str(Path(__file__).resolve().parent.parent / "custom_stego_implement")
if _IMPL_DIR not in sys.path:
    sys.path.insert(0, _IMPL_DIR)


def _pil_to_cv2(img: Image.Image) -> np.ndarray:
    """Convert PIL RGB image to OpenCV BGR numpy array."""
    import cv2
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def _cv2_to_pil(arr: np.ndarray) -> Image.Image:
    """Convert OpenCV BGR numpy array to PIL RGB image."""
    import cv2
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def lsb_capacity(img: Image.Image) -> int:
    """Return max message bytes an image can hold via LSB."""
    w, h = img.size
    return (w * h * 3) // 8


def pvd_capacity(img: Image.Image) -> int:
    """Conservative PVD capacity estimate (assumes ~3 bits per pixel pair)."""
    w, h = img.size
    # PVD stores 3–7 bits per adjacent pixel pair; 3 bits is a safe lower bound
    return (w * h * 3 * 3) // (8 * 2)


def encode_lsb(img: Image.Image, message: str) -> Image.Image:
    """
    Embed message string into img using LSB.

    Parameters
    ----------
    img : PIL.Image
    message : str — text to hide

    Returns
    -------
    PIL.Image — stego image

    Raises
    ------
    ValueError if message exceeds image capacity
    """
    from LSB_random_bit import lsb_hide_rgb

    msg_bytes = message.encode("utf-8")
    cap = lsb_capacity(img)
    if len(msg_bytes) > cap:
        raise ValueError(
            f"Message too long: {len(msg_bytes)} bytes, image capacity: {cap} bytes"
        )

    # Build binary string from message bytes
    secret_bin = "".join(f"{b:08b}" for b in msg_bytes)
    # Pad to a multiple of 8 (already guaranteed by encoding) — no extra padding needed

    cv2_img = _pil_to_cv2(img)
    result = lsb_hide_rgb(cv2_img, secret_bin)
    return _cv2_to_pil(result)


def encode_pvd(img: Image.Image, message: str) -> Image.Image:
    """
    Embed message string into img using PVD.

    Raises ValueError if message likely exceeds capacity (conservative check).
    """
    from PVD_random_bit import pvd_hide_rgb

    msg_bytes = message.encode("utf-8")
    cap = pvd_capacity(img)
    if len(msg_bytes) > cap:
        raise ValueError(
            f"Message too long: {len(msg_bytes)} bytes, estimated PVD capacity: {cap} bytes"
        )

    secret_bin = "".join(f"{b:08b}" for b in msg_bytes)
    cv2_img = _pil_to_cv2(img)
    result = pvd_hide_rgb(cv2_img, secret_bin)
    return _cv2_to_pil(result)


def encode_hamming(img: Image.Image, message: str) -> Image.Image:
    """
    Embed message string into img using Hamming (7,4) matrix embedding.
    Falls back to a direct LSB-style embed if hamming module is unavailable.
    """
    try:
        from hamming_codes_random_bit import hamming_hide_rgb  # type: ignore
        msg_bytes = message.encode("utf-8")
        secret_bin = "".join(f"{b:08b}" for b in msg_bytes)
        cv2_img = _pil_to_cv2(img)
        result = hamming_hide_rgb(cv2_img, secret_bin)
        return _cv2_to_pil(result)
    except ImportError:
        # Hamming encoder not available — fall back to standard LSB
        return encode_lsb(img, message)


def pixel_diff_heatmap(original: Image.Image, stego: Image.Image,
                       amplify: int = 10) -> Image.Image:
    """
    Return a heatmap PNG showing amplified pixel differences.

    Parameters
    ----------
    original, stego : PIL.Image — must be the same dimensions
    amplify : int — multiply difference by this factor before clipping to [0,255]

    Returns
    -------
    PIL.Image — heatmap (grayscale mapped to a hot colormap via numpy)
    """
    orig_arr = np.array(original.convert("RGB"), dtype=np.int16)
    steg_arr = np.array(stego.convert("RGB"), dtype=np.int16)

    diff = np.abs(orig_arr - steg_arr)
    diff_gray = diff.mean(axis=2)  # average across channels
    diff_amp = np.clip(diff_gray * amplify, 0, 255).astype(np.uint8)

    # Apply a simple red-channel heatmap: red = magnitude of change
    heatmap = np.zeros((*diff_amp.shape, 3), dtype=np.uint8)
    heatmap[:, :, 0] = diff_amp          # red
    heatmap[:, :, 1] = (diff_amp // 3)   # slight green for warmth
    return Image.fromarray(heatmap, mode="RGB")
