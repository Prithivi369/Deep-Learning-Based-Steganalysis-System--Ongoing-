"""
web/inference.py

Load a trained EfficientNet checkpoint and run inference on PIL Images.
Applies the exact same transform pipeline used during training.
"""

import sys
from pathlib import Path
from typing import Optional
import torch
import torch.nn.functional as F
from torchvision.transforms import v2
from PIL import Image

# Make model/ importable
_MODEL_DIR = str(Path(__file__).resolve().parent.parent / "model")
if _MODEL_DIR not in sys.path:
    sys.path.insert(0, _MODEL_DIR)

from model import ModelTypes, get_model  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS = REPO_ROOT / "checkpoints"

# Class labels per experiment (resolved after training)
EXPERIMENT_LABELS: dict[str, list[str]] = {
    "E1": ["clean", "DCT"],
    "E2": ["clean", "FFT"],
    "E3": ["clean", "LSB"],
    "E4": ["clean", "PVD"],
    "E5": ["clean", "DCT", "FFT", "LSB", "PVD", "SSB4", "SSBN"],
    "E6": ["clean", "LSB"],
    "E7": ["clean", "PVD"],
}

IMAGE_SIZE = 256

# Same transform as dataset.py (must stay in sync)
_TRANSFORM = v2.Compose([
    v2.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Detector:
    """
    Wraps a trained EfficientNet checkpoint for single-image inference.

    Parameters
    ----------
    experiment_id : str
        One of E1–E7. Determines checkpoint path and class labels.
    device : str, optional
        Inference device. Defaults to best available.
    """

    def __init__(self, experiment_id: str = "E5", device: Optional[str] = None):
        if experiment_id not in EXPERIMENT_LABELS:
            raise ValueError(f"Unknown experiment: {experiment_id}. Choose from {list(EXPERIMENT_LABELS)}")

        self.experiment_id = experiment_id
        self.class_labels = EXPERIMENT_LABELS[experiment_id]
        self.device = device or _get_device()

        ckpt_path = CHECKPOINTS / f"{experiment_id}_best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {ckpt_path}. Run training first."
            )

        num_classes = len(self.class_labels)
        self.model = get_model(ModelTypes.EfficientNet, num_classes).to(self.device)
        self.model.load_state_dict(
            torch.load(str(ckpt_path), map_location=self.device)
        )
        self.model.eval()

    def predict(self, img: Image.Image) -> dict:
        """
        Run inference on a PIL Image.

        Returns
        -------
        dict with keys:
          predicted_class : str
          confidence      : float (0–1)
          probabilities   : dict[str, float]  — per-class softmax probabilities
        """
        tensor = _TRANSFORM(img.convert("RGB")).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1).squeeze(0).cpu().tolist()

        predicted_idx = int(torch.tensor(probs).argmax())
        predicted_class = self.class_labels[predicted_idx]
        confidence = probs[predicted_idx]

        return {
            "predicted_class": predicted_class,
            "confidence": round(confidence, 4),
            "probabilities": {
                label: round(p, 4)
                for label, p in zip(self.class_labels, probs)
            },
        }


# Module-level cache: experiment_id → Detector instance
_detector_cache: dict[str, Detector] = {}


def get_detector(experiment_id: str = "E5") -> Detector:
    """Return a cached Detector for the given experiment, loading on first call."""
    if experiment_id not in _detector_cache:
        _detector_cache[experiment_id] = Detector(experiment_id)
    return _detector_cache[experiment_id]


def list_available_experiments() -> list[str]:
    """Return experiment IDs that have a saved checkpoint."""
    return [
        eid for eid in EXPERIMENT_LABELS
        if (CHECKPOINTS / f"{eid}_best.pt").exists()
    ]
