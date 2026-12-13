"""
Real-Time Facial Expression Recognition Application using OpenCV and PyTorch CNN.
"""
from typing import Optional
from pathlib import Path
import argparse
import sys
import time
from datetime import datetime
import cv2
import numpy as np

if __package__ in (None, ""):
    _project_root = Path(__file__).resolve().parent.parent.parent
    if str(_project_root) not in sys.path:
        sys.path.insert(0, str(_project_root))
    from src.realtime.face_detector import FaceDetector
    from src.realtime.emotion_classifier import EmotionClassifier
    from src.realtime.visualizer import RealtimeVisualizer
    from src.data.config import PROJECT_ROOT, RESULTS_DIR
else:
    from .face_detector import FaceDetector
    from .emotion_classifier import EmotionClassifier
    from .visualizer import RealtimeVisualizer
    from ..data.config import PROJECT_ROOT, RESULTS_DIR

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class RealtimeFERApp:
    """
    Main Real-Time Facial Expression Recognition Application.
    Orchestrates:
    - OpenCV Webcam Capture
    - Face Detection
    - Deep Learning CNN Inference
    - Real-Time Confidence Score HUD and Visualizations
    """

    def __init__(
        self,
        camera_id: int = 0,
        model_path: Optional[str] = None,
        source: Optional[str] = None,
        show_hud: bool = True,
        window_name: str = "Facial Expression Recognition (FER) - Member 4",
    ):
        self.camera_id = camera_id
        self.source = source
        self.window_name = window_name

        print("=" * 70)
        print("    INITIALIZING REAL-TIME FACIAL EXPRESSION RECOGNITION")
        print("=" * 70)

        # 1. Initialize Face Detector
        print("[1/3] Loading Face Detector...")
        self.detector = FaceDetector()

        # 2. Initialize CNN Classifier
        print("[2/3] Loading CNN Emotion Classifier...")
        self.classifier = EmotionClassifier(model_path=model_path)

        # 3. Initialize Visualizer
        print("[3/3] Setting up Visualizer and HUD...")
        self.visualizer = RealtimeVisualizer(show_hud=show_hud)

        # Screenshots directory
        self.screenshots_dir = RESULTS_DIR / "screenshots"
        self.screenshots_dir.mkdir(parents=True, exist_ok=True)

        print("Initialization complete! Ready to start video feed.\n")

    def _process_frame(self, frame: np.ndarray, fps: float = 0.0) -> np.ndarray:
        """Runs face detection, emotion inference, and overlay rendering on a single frame."""
        display_frame = frame.copy()
        faces = self.detector.detect_faces(frame)

        top_face_probs = None
        top_face_emotion = None

        if len(faces) > 0:
            self.classifier.reset_smoothing(active_count=len(faces))
            use_rgb = getattr(self.classifier, "expects_rgb", False)
            for i, bbox in enumerate(faces):
                if use_rgb:
                    face_roi = self.detector.extract_rgb_face_roi(
                        frame,
                        bbox,
                        target_size=self.classifier.expected_input_size,
                    )
                else:
                    face_roi = self.detector.extract_face_roi(
                        frame,
                        bbox,
                        target_size=self.classifier.expected_input_size,
                    )
                emotion, conf, probs = self.classifier.predict(face_roi, track_id=i)

                if i == 0:
                    top_face_probs = probs
                    top_face_emotion = emotion

                self.visualizer.draw_face_box(
                    frame=display_frame,
                    bbox=bbox,
                    emotion=emotion,
                    confidence=conf,
                    face_id=i + 1,
                    det_score=self.detector.get_face_score(bbox),
                    landmarks=self.detector.get_face_landmarks(bbox),
                )
        else:
            self.classifier.reset_smoothing()

        if top_face_probs:
            self.visualizer.draw_confidence_hud(
                frame=display_frame,
                probabilities=top_face_probs,
                active_emotion=top_face_emotion,
            )

        self.visualizer.draw_status_header(
            frame=display_frame,
            fps=fps,
            num_faces=len(faces),
            camera_id=self.camera_id,
        )
        return display_frame

    def _handle_window_events(self, display_frame: np.ndarray, wait_ms: int = 1) -> bool:
        """Handles keyboard controls and window close events. Returns False to exit."""
        key = cv2.waitKey(wait_ms) & 0xFF
        if key in [ord("q"), ord("Q"), 27]:  # 'q' or ESC
            print("Exiting application...")
            return False
        if cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
            print("Window closed. Exiting application...")
            return False
        if key in [ord("h"), ord("H")]:
            self.visualizer.show_hud = not self.visualizer.show_hud
            print(f"HUD visibility: {'ON' if self.visualizer.show_hud else 'OFF'}")
        elif key in [ord("s"), ord("S")]:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_file = self.screenshots_dir / f"fer_snapshot_{timestamp}.png"
            cv2.imwrite(str(out_file), display_frame)
            print(f"[+] Saved snapshot to: {out_file}")
        return True

    def _run_image(self, image_path: Path) -> None:
        """Runs detection and classification on a static image with interactive HUD/screenshot keys."""
        frame = cv2.imread(str(image_path))
        if frame is None:
            print(f"\n[!] Error: Failed to read image file: {image_path}")
            return

        self.classifier.reset_smoothing()
        faces = self.detector.detect_faces(frame)
        predictions = []
        use_rgb = getattr(self.classifier, "expects_rgb", False)
        for i, bbox in enumerate(faces):
            if use_rgb:
                face_roi = self.detector.extract_rgb_face_roi(
                    frame,
                    bbox,
                    target_size=self.classifier.expected_input_size,
                )
            else:
                face_roi = self.detector.extract_face_roi(
                    frame,
                    bbox,
                    target_size=self.classifier.expected_input_size,
                )
            emotion, conf, probs = self.classifier.predict(face_roi, track_id=i)
            predictions.append(
                (
                    bbox,
                    emotion,
                    conf,
                    probs,
                    self.detector.get_face_score(bbox),
                    self.detector.get_face_landmarks(bbox),
                )
            )

        print("\n" + "=" * 70)
        print("  STATIC IMAGE MODE - KEYBOARD CONTROLS:")
        print("  - Press 'q' or 'ESC' (or close window) to Exit")
        print("  - Press 'h' to Toggle Confidence HUD on/off")
        print("  - Press 's' to Save a Screenshot")
        print("=" * 70 + "\n")

        try:
            while True:
                display_frame = frame.copy()
                for idx, (bbox, emotion, conf, _, score, lm) in enumerate(predictions):
                    self.visualizer.draw_face_box(
                        frame=display_frame,
                        bbox=bbox,
                        emotion=emotion,
                        confidence=conf,
                        face_id=idx + 1,
                        det_score=score,
                        landmarks=lm,
                    )
                if predictions:
                    _, top_emotion, _, top_probs, _, _ = predictions[0]
                    self.visualizer.draw_confidence_hud(
                        frame=display_frame,
                        probabilities=top_probs,
                        active_emotion=top_emotion,
                    )
                self.visualizer.draw_status_header(
                    frame=display_frame,
                    fps=0.0,
                    num_faces=len(predictions),
                    camera_id=self.camera_id,
                )

                cv2.imshow(self.window_name, display_frame)
                if not self._handle_window_events(display_frame, wait_ms=30):
                    break
        finally:
            cv2.destroyAllWindows()
            print("Windows closed. Goodbye!")

    def run(self) -> None:
        """Starts live video loop and handles UI interactions."""
        # Resolve source (camera index, video file, or static image)
        if self.source:
            source_path = Path(self.source)
            if not source_path.exists() and not source_path.is_absolute():
                candidate = PROJECT_ROOT / source_path
                if candidate.exists():
                    source_path = candidate
            if not source_path.exists():
                print(f"\n[!] Error: Source file not found: {self.source}")
                return
            if source_path.suffix.lower() in IMAGE_EXTENSIONS:
                print(f"Opening image file source: {source_path}")
                self._run_image(source_path)
                return
            input_source = str(source_path)
            print(f"Opening video file source: {input_source}")
        else:
            input_source = self.camera_id
            print(f"Connecting to Webcam (Device ID: {self.camera_id})...")

        cap = cv2.VideoCapture(input_source)

        if not cap.isOpened():
            print(f"\n[!] Error: Unable to access video source ({input_source}).")
            print("Troubleshooting Tips:")
            print("  1. Verify your webcam is plugged in and permissions are granted.")
            print("  2. Try passing a different camera index: --camera 1")
            print("  3. Or test with an image or video file: --source path/to/image.jpg")
            return

        # Attempt to set camera resolution (720p preferred for optimal balance of speed and clarity)
        if not self.source:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print("\n" + "=" * 70)
        print("  LIVE STREAM RUNNING - KEYBOARD CONTROLS:")
        print("  - Press 'q' or 'ESC' to Exit")
        print("  - Press 'h' to Toggle Confidence HUD on/off")
        print("  - Press 's' to Save a Screenshot")
        print("=" * 70 + "\n")

        fps = 0.0
        frame_count = 0
        fps_timer = time.time()
        consecutive_failures = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    # If reading video file, loop back to start once
                    if self.source and consecutive_failures == 0:
                        consecutive_failures += 1
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    print("[!] Video feed ended or disconnected.")
                    break
                consecutive_failures = 0

                # Mirror frame horizontally for natural webcam interaction
                if not self.source:
                    frame = cv2.flip(frame, 1)

                # Compute FPS
                frame_count += 1
                if frame_count >= 10:
                    now = time.time()
                    elapsed = now - fps_timer
                    fps = frame_count / elapsed if elapsed > 0 else 0.0
                    frame_count = 0
                    fps_timer = now

                display_frame = self._process_frame(frame, fps=fps)

                # Display window
                cv2.imshow(self.window_name, display_frame)

                if not self._handle_window_events(display_frame, wait_ms=1):
                    break

        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("Camera released and windows closed. Goodbye!")


def parse_args():
    parser = argparse.ArgumentParser(description="Real-Time Facial Expression Recognition with OpenCV and PyTorch CNN")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index (default: 0)")
    parser.add_argument("--model", type=str, default=None, help="Path to trained PyTorch .pth checkpoint")
    parser.add_argument("--source", type=str, default=None, help="Optional image or video file path for testing")
    parser.add_argument("--no_hud", action="store_true", help="Disable confidence HUD overlay")
    return parser.parse_args()


def main():
    args = parse_args()
    app = RealtimeFERApp(
        camera_id=args.camera,
        model_path=args.model,
        source=args.source,
        show_hud=not args.no_hud,
    )
    app.run()


if __name__ == "__main__":
    main()
