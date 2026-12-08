"""
Face Detection and Region-of-Interest (ROI) Preprocessing for Real-Time FER.
"""
from typing import List, Tuple, Optional
from pathlib import Path
import os
import urllib.request
import cv2
import numpy as np

CASCADE_FILENAME = "haarcascade_frontalface_default.xml"
CASCADE_URL = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"


class FaceDetector:
    """
    OpenCV Face Detector supporting Haar Cascades (OpenCV 4.x),
    YuNet ONNX via ``cv2.FaceDetectorYN`` (OpenCV 5.x), and a contour/ROI fallback.
    """

    def __init__(
        self,
        cascade_path: Optional[str] = None,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_size: Tuple[int, int] = (40, 40),
    ):
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size
        self.cascade_path = self._resolve_cascade_path(cascade_path)
        self.classifier = None
        self.yunet = None
        self.backend = "fallback"

        cascade_cls = getattr(cv2, "CascadeClassifier", None)
        if cascade_cls is not None:
            clf = cascade_cls(str(self.cascade_path))
            if not clf.empty():
                self.classifier = clf
                self.backend = "haar"
        elif hasattr(cv2, "FaceDetectorYN"):
            yunet_path = self._resolve_yunet_path()
            if yunet_path is not None and yunet_path.exists():
                self.yunet = cv2.FaceDetectorYN.create(
                    str(yunet_path),
                    "",
                    (320, 320),
                    0.6,
                    0.3,
                    5000,
                )
                self.backend = "yunet"

    def _resolve_cascade_path(self, custom_path: Optional[str]) -> Path:
        """Finds cascade XML locally, in cv2 data, or downloads it if absent."""
        if custom_path and Path(custom_path).exists():
            return Path(custom_path)

        # Check local realtime directory
        local_dir = Path(__file__).resolve().parent
        local_cascade = local_dir / CASCADE_FILENAME
        if local_cascade.exists():
            return local_cascade

        # Check cv2 built-in data
        if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
            cv_cascade = Path(cv2.data.haarcascades) / CASCADE_FILENAME
            if cv_cascade.exists():
                return cv_cascade

        # Download if needed
        print(f"Downloading Haar cascade XML to {local_cascade}...")
        local_dir.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(CASCADE_URL, str(local_cascade))
        except Exception:
            pass
        return local_cascade

    def _resolve_yunet_path(self) -> Optional[Path]:
        """Locate or download the YuNet ONNX model for OpenCV 5 FaceDetectorYN."""
        local_dir = Path(__file__).resolve().parent
        models_dir = local_dir.parent.parent / "models"
        for candidate in (local_dir / YUNET_FILENAME, models_dir / YUNET_FILENAME):
            if candidate.exists():
                return candidate

        target = local_dir / YUNET_FILENAME
        try:
            print(f"Downloading YuNet face detector ONNX to {target}...")
            urllib.request.urlretrieve(YUNET_URL, str(target))
            if target.exists():
                return target
        except Exception:
            pass
        return None

    def _detect_fallback(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Skin-region / center-ROI fallback when neither Haar nor YuNet is available."""
        h, w = frame.shape[:2]
        if min(h, w) <= 128:
            return [(0, 0, w, h)]
        if frame.ndim == 3 and frame.shape[2] == 3:
            ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
            mask = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127]))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            boxes: List[Tuple[int, int, int, int]] = []
            for cnt in contours:
                x, y, bw, bh = cv2.boundingRect(cnt)
                if bw >= self.min_size[0] and bh >= self.min_size[1] and 0.6 <= (bw / max(bh, 1)) <= 1.6:
                    boxes.append((int(x), int(y), int(bw), int(bh)))
            if boxes:
                boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
                return boxes[:3]
        side = int(min(h, w) * 0.6)
        return [((w - side) // 2, (h - side) // 2, side, side)]

    def detect_faces(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detects faces in BGR or grayscale image frame.

        Args:
            frame: Numpy BGR or grayscale image array.

        Returns:
            List of bounding boxes: [(x, y, w, h), ...]
        """
        if self.classifier is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if (frame.ndim == 3 and frame.shape[2] == 3) else frame
            faces = self.classifier.detectMultiScale(
                gray,
                scaleFactor=self.scale_factor,
                minNeighbors=self.min_neighbors,
                minSize=self.min_size,
            )
            return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]

        if self.yunet is not None:
            bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame
            h, w = bgr.shape[:2]
            self.yunet.setInputSize((w, h))
            _, detections = self.yunet.detect(bgr)
            if detections is None:
                return []
            boxes: List[Tuple[int, int, int, int]] = []
            for det in detections:
                x, y, bw, bh = int(det[0]), int(det[1]), int(det[2]), int(det[3])
                x = max(0, x)
                y = max(0, y)
                bw = min(bw, w - x)
                bh = min(bh, h - y)
                if bw >= self.min_size[0] and bh >= self.min_size[1]:
                    boxes.append((x, y, bw, bh))
            return boxes

        return self._detect_fallback(frame)

    def extract_face_roi(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        target_size: Tuple[int, int] = (48, 48),
        margin_pct: float = 0.08,
        enhance: bool = False,
    ) -> np.ndarray:
        """
        Extracts, pads with margin, crops, resizes, and normalizes the face region for CNN input.

        Args:
            frame: Input frame (BGR or grayscale).
            bbox: (x, y, w, h) tuple.
            target_size: (width, height) expected by CNN (48, 48).
            margin_pct: Context margin added around bounding box.

        Returns:
            Preprocessed numpy array of shape (target_size[1], target_size[0], 1) in [0, 1].
        """
        x, y, w, h = bbox
        img_h, img_w = frame.shape[:2]

        # Add slight margin around face
        dx = int(w * margin_pct)
        dy = int(h * margin_pct)
        x1 = max(0, x - dx)
        y1 = max(0, y - dy)
        x2 = min(img_w, x + w + dx)
        y2 = min(img_h, y + h + dy)

        # Crop face
        face_crop = frame[y1:y2, x1:x2]

        # Convert to grayscale if BGR
        if face_crop.ndim == 3 and face_crop.shape[2] == 3:
            gray_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        else:
            gray_crop = face_crop

        # Resize to CNN target dimensions
        resized = cv2.resize(gray_crop, target_size, interpolation=cv2.INTER_AREA)

        # Optional histogram equalization (disabled by default to match training preprocessing)
        processed = cv2.equalizeHist(resized) if enhance else resized

        # Normalize pixel values to [0, 1]
        normalized = processed.astype(np.float32) / 255.0

        # Expand channel dimension: (H, W) -> (H, W, 1)
        return np.expand_dims(normalized, axis=-1)
