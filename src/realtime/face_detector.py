"""
Face Detection and Region-of-Interest (ROI) Preprocessing for Real-Time FER.
"""
from typing import Dict, List, Tuple, Optional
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
        scale_factor: float = 1.12,
        min_neighbors: int = 8,
        min_size: Tuple[int, int] = (48, 48),
        yunet_score_threshold: float = 0.75,
    ):
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size
        self.yunet_score_threshold = yunet_score_threshold
        self.cascade_path = self._resolve_cascade_path(cascade_path)
        self.classifier = None
        self.yunet = None
        self.backend = "fallback"
        self._last_landmarks: Dict[Tuple[int, int, int, int], Tuple[Tuple[float, float], Tuple[float, float]]] = {}
        self._last_5_landmarks: Dict[Tuple[int, int, int, int], Dict[str, Tuple[float, float]]] = {}
        self._last_scores: Dict[Tuple[int, int, int, int], float] = {}

        # Prefer YuNet ONNX detector (much higher precision and fewer false positives than Haar)
        if hasattr(cv2, "FaceDetectorYN"):
            yunet_path = self._resolve_yunet_path()
            if yunet_path is not None and yunet_path.exists():
                self.yunet = cv2.FaceDetectorYN.create(
                    str(yunet_path),
                    "",
                    (320, 320),
                    self.yunet_score_threshold,
                    0.3,
                    5000,
                )
                self.backend = "yunet"

        if self.yunet is None:
            cascade_cls = getattr(cv2, "CascadeClassifier", None)
            if cascade_cls is not None:
                clf = cascade_cls(str(self.cascade_path))
                if not clf.empty():
                    self.classifier = clf
                    self.backend = "haar"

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

    def _filter_and_sort_boxes(
        self,
        boxes: List[Tuple[int, int, int, int]],
        frame_w: int,
        frame_h: int,
    ) -> List[Tuple[int, int, int, int]]:
        """Filters false-positive tiny/non-face boxes and sorts largest-first."""
        min_side = self.min_size[0]
        if min(frame_w, frame_h) > 200:
            min_side = max(min_side, int(min(frame_w, frame_h) * 0.08))

        valid: List[Tuple[int, int, int, int]] = []
        for x, y, bw, bh in boxes:
            x = max(0, x)
            y = max(0, y)
            bw = min(bw, frame_w - x)
            bh = min(bh, frame_h - y)
            if bw < min_side or bh < min_side:
                continue
            aspect = bw / max(bh, 1)
            if not (0.55 <= aspect <= 1.65):
                continue
            valid.append((x, y, bw, bh))

        valid.sort(key=lambda b: b[2] * b[3], reverse=True)
        return valid

    def detect_faces(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detects faces in BGR or grayscale image frame.

        Args:
            frame: Numpy BGR or grayscale image array.

        Returns:
            List of bounding boxes sorted by area descending: [(x, y, w, h), ...]
        """
        h, w = frame.shape[:2]

        if self.yunet is not None:
            bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame
            # Downscale large frames for faster, smoother real-time detection
            scale = min(1.0, 640.0 / max(h, w))
            if scale < 1.0:
                det_w, det_h = max(1, int(w * scale)), max(1, int(h * scale))
                det_img = cv2.resize(bgr, (det_w, det_h), interpolation=cv2.INTER_LINEAR)
            else:
                det_w, det_h = w, h
                det_img = bgr

            self.yunet.setInputSize((det_w, det_h))
            _, detections = self.yunet.detect(det_img)
            if detections is None:
                return []

            inv_scale = 1.0 / scale
            raw_boxes: List[Tuple[int, int, int, int]] = []
            landmarks_by_raw: Dict[Tuple[int, int, int, int], Dict[str, Tuple[float, float]]] = {}
            scores_by_raw: Dict[Tuple[int, int, int, int], float] = {}
            for det in detections:
                score = float(det[-1])
                if score < self.yunet_score_threshold:
                    continue
                bx = int(round(det[0] * inv_scale))
                by = int(round(det[1] * inv_scale))
                bw = int(round(det[2] * inv_scale))
                bh = int(round(det[3] * inv_scale))
                box = (bx, by, bw, bh)
                raw_boxes.append(box)
                scores_by_raw[box] = score
                landmarks_by_raw[box] = {
                    "right_eye": (float(det[4] * inv_scale), float(det[5] * inv_scale)),
                    "left_eye": (float(det[6] * inv_scale), float(det[7] * inv_scale)),
                    "nose": (float(det[8] * inv_scale), float(det[9] * inv_scale)),
                    "mouth_right": (float(det[10] * inv_scale), float(det[11] * inv_scale)),
                    "mouth_left": (float(det[12] * inv_scale), float(det[13] * inv_scale)),
                }
            filtered = self._filter_and_sort_boxes(raw_boxes, w, h)
            self._last_landmarks = {}
            self._last_5_landmarks = {}
            self._last_scores = {}
            for fb in filtered:
                # Match filtered/clamped box back to closest raw box landmarks & score
                best_raw = fb if fb in landmarks_by_raw else None
                if best_raw is None and landmarks_by_raw:
                    fcx, fcy = fb[0] + fb[2] * 0.5, fb[1] + fb[3] * 0.5
                    best_raw = min(
                        landmarks_by_raw.keys(),
                        key=lambda rb: (rb[0] + rb[2] * 0.5 - fcx) ** 2 + (rb[1] + rb[3] * 0.5 - fcy) ** 2,
                    )
                if best_raw is not None:
                    lm5 = landmarks_by_raw[best_raw]
                    self._last_5_landmarks[fb] = lm5
                    self._last_landmarks[fb] = (lm5["right_eye"], lm5["left_eye"])
                    self._last_scores[fb] = scores_by_raw[best_raw]
            return filtered

        if self.classifier is not None:
            self._last_5_landmarks.clear()
            self._last_scores.clear()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if (frame.ndim == 3 and frame.shape[2] == 3) else frame
            min_side = max(self.min_size[0], int(min(w, h) * 0.10)) if min(w, h) > 200 else self.min_size[0]
            faces = self.classifier.detectMultiScale(
                gray,
                scaleFactor=self.scale_factor,
                minNeighbors=self.min_neighbors,
                minSize=(min_side, min_side),
            )
            raw_boxes = [(int(x), int(y), int(bw), int(bh)) for (x, y, bw, bh) in faces]
            return self._filter_and_sort_boxes(raw_boxes, w, h)

        return self._detect_fallback(frame)

    def get_face_landmarks(self, bbox: Tuple[int, int, int, int]) -> Optional[Dict[str, Tuple[float, float]]]:
        """Returns 5-point YuNet facial landmarks for a detected face box, if available."""
        return self._last_5_landmarks.get(bbox)

    def get_face_score(self, bbox: Tuple[int, int, int, int]) -> Optional[float]:
        """Returns detector confidence score in [0, 1] for a detected face box, if available."""
        return self._last_scores.get(bbox)

    def _align_frame_if_tilted(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
    ) -> np.ndarray:
        """Rotates frame horizontally when YuNet eye landmarks indicate slight head tilt."""
        w, h = bbox[2], bbox[3]
        eyes = self._last_landmarks.get(bbox)
        if eyes is None or w <= 0 or h <= 0:
            return frame
        (rx, ry), (lx, ly) = eyes
        angle_deg = float(np.degrees(np.arctan2(ly - ry, lx - rx)))
        if not (2.0 <= abs(angle_deg) <= 30.0):
            return frame
        img_h, img_w = frame.shape[:2]
        eye_cx = (rx + lx) * 0.5
        eye_cy = (ry + ly) * 0.5
        rot_mat = cv2.getRotationMatrix2D((eye_cx, eye_cy), angle_deg, 1.0)
        return cv2.warpAffine(
            frame,
            rot_mat,
            (img_w, img_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def extract_rgb_face_roi(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        target_size: Tuple[int, int] = (224, 224),
    ) -> np.ndarray:
        """
        Extracts an aligned RGB face crop using the detector's tight bounding box
        for high-resolution AffectNet/HSEmotion models.

        Returns:
            Preprocessed RGB float32 numpy array of shape (target_size[1], target_size[0], 3) in [0, 1].
        """
        x, y, w, h = bbox
        img_h, img_w = frame.shape[:2]
        aligned_frame = self._align_frame_if_tilted(frame, bbox)

        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(img_w, x + w)
        y2 = min(img_h, y + h)
        if x2 <= x1 or y2 <= y1:
            return np.zeros((target_size[1], target_size[0], 3), dtype=np.float32)

        face_crop = aligned_frame[y1:y2, x1:x2]
        if face_crop.size == 0:
            return np.zeros((target_size[1], target_size[0], 3), dtype=np.float32)

        if face_crop.ndim == 2:
            rgb_crop = cv2.cvtColor(face_crop, cv2.COLOR_GRAY2RGB)
        else:
            rgb_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)

        resized = cv2.resize(rgb_crop, target_size, interpolation=cv2.INTER_LINEAR)
        return resized.astype(np.float32) / 255.0

    def extract_face_roi(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        target_size: Tuple[int, int] = (48, 48),
        margin_pct: Optional[float] = None,
    ) -> np.ndarray:
        """
        Extracts, pads with margin, crops, resizes, and normalizes the grayscale face ROI for CNN input.

        Args:
            frame: Input frame (BGR or grayscale).
            bbox: (x, y, w, h) tuple.
            target_size: (width, height) expected by CNN (48, 48).
            margin_pct: Optional context margin around bounding box (default: 0.06).

        Returns:
            Preprocessed numpy array of shape (target_size[1], target_size[0], 1) in [0, 1].
        """
        x, y, w, h = bbox
        img_h, img_w = frame.shape[:2]
        aligned_frame = self._align_frame_if_tilted(frame, bbox)

        pad_pct = 0.06 if margin_pct is None else margin_pct
        dx = int(w * pad_pct)
        dy = int(h * pad_pct)
        x1 = max(0, x - dx)
        y1 = max(0, y - dy)
        x2 = min(img_w, x + w + dx)
        y2 = min(img_h, y + h + dy)

        # Crop face (guard against empty/out-of-bounds bbox)
        if x2 <= x1 or y2 <= y1:
            return np.zeros((target_size[1], target_size[0], 1), dtype=np.float32)
        face_crop = aligned_frame[y1:y2, x1:x2]
        if face_crop.size == 0:
            return np.zeros((target_size[1], target_size[0], 1), dtype=np.float32)

        # Convert to grayscale if BGR
        if face_crop.ndim == 3 and face_crop.shape[2] == 3:
            gray_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        else:
            gray_crop = face_crop

        # Resize to CNN target dimensions
        resized = cv2.resize(gray_crop, target_size, interpolation=cv2.INTER_AREA)

        # Histogram equalization for contrast clarity under varying lighting
        equalized = cv2.equalizeHist(resized)

        # Normalize pixel values to [0, 1]
        normalized = equalized.astype(np.float32) / 255.0

        # Expand channel dimension: (H, W) -> (H, W, 1)
        return np.expand_dims(normalized, axis=-1)
