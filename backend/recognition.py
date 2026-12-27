import json
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
try:
    from .model import EmbeddingNet
except ImportError:
    from model import EmbeddingNet

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
GALLERY_FILE = ROOT / "gallery" / "gallery.json"

class FaceRecognizer:
    def __init__(self):
        config_path = MODEL_DIR / "config.json"
        weights_path = MODEL_DIR / "model_weights.pth"
        if not config_path.exists() or not weights_path.exists():
            raise FileNotFoundError(
                "Model files are missing. Copy model_weights.pth and config.json "
                "from your completed Colab training run into the models folder."
            )
        self.config = json.loads(config_path.read_text())
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = EmbeddingNet(
            embedding_dim=int(self.config["embedding_dim"]),
            input_channels=1
        ).to(self.device)
        state = torch.load(weights_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()
        h, w = self.config["image_size"]
        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((h, w)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        self.threshold = float(self.config["distance_threshold"])
        self.cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.gallery = self._load_gallery()

    def _load_gallery(self):
        if not GALLERY_FILE.exists():
            return {}
        try:
            return json.loads(GALLERY_FILE.read_text())
        except Exception:
            return {}

    def save_gallery(self):
        GALLERY_FILE.parent.mkdir(parents=True, exist_ok=True)
        GALLERY_FILE.write_text(json.dumps(self.gallery, indent=2))

    @torch.inference_mode()
    def embed_pil(self, image):
        x = self.transform(image).unsqueeze(0).to(self.device)
        return self.model(x).squeeze(0).cpu().numpy()

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = self.cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(45, 45)
        )
        results = []
        for (x, y, w, h) in boxes:
            crop = frame[y:y+h, x:x+w]
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            emb = self.embed_pil(pil)
            name, distance = self.identify(emb)
            results.append({
                "box": [int(x), int(y), int(w), int(h)],
                "name": name,
                "distance": (round(float(distance), 4) if np.isfinite(distance) else None)
            })
        return results

    def identify(self, embedding):
        if not self.gallery:
            return "Unknown", float("inf")
        best_name, best_distance = "Unknown", float("inf")
        for name, vectors in self.gallery.items():
            arr = np.asarray(vectors, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            centroid = arr.mean(axis=0)
            norm = np.linalg.norm(centroid)
            if norm > 0:
                centroid = centroid / norm
            distance = float(np.linalg.norm(embedding - centroid))
            if distance < best_distance:
                best_name, best_distance = name, distance
        if best_distance > self.threshold:
            return "Unknown", best_distance
        return best_name, best_distance

    def enroll(self, name, image):
        # Enrol a face crop, not the entire background photograph.
        rgb = np.asarray(image.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        boxes = self.cascade.detectMultiScale(gray, 1.1, 5, minSize=(45, 45))
        if len(boxes) == 0:
            raise ValueError("No face found in the enrolment image.")
        x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
        crop = Image.fromarray(rgb[y:y+h, x:x+w])
        embedding = self.embed_pil(crop)
        self.gallery.setdefault(name, []).append(embedding.tolist())
        self.save_gallery()
        return {"name": name, "samples": len(self.gallery[name])}
