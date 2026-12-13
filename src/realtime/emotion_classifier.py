"""
CNN Inference Engine and Temporal Probability Smoothing for Real-Time Emotion Classification.
"""
from typing import Dict, Tuple, Optional, List
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ..data.config import CLASSES, NUM_CLASSES, PROJECT_ROOT
from ..models.baseline_cnn import BaselineCNN
from ..models.regularized_cnn import RegularizedCNN, DropoutCNN, StandardCNN, ImprovedFERCNN
from ..models.transfer_cnn import TransferFERResNet

# HSEmotion enet_b0_8_best_vgaf 8-class order:
# [0: angry, 1: contempt, 2: disgust, 3: fear, 4: happy, 5: neutral, 6: sad, 7: surprise]
_HSEMOTION_7CLASS_INDICES = [0, 2, 3, 4, 5, 6, 7]
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class EmotionClassifier:
    """
    Handles CNN model loading, forward inference, softmax probabilities,
    and temporal smoothing to prevent flicker in live video.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[torch.device] = None,
        smoothing_alpha: float = 0.45,
        classes: List[str] = CLASSES,
    ):
        self.device = device or (torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        self.classes = classes
        self.num_classes = len(classes)
        self.smoothing_alpha = smoothing_alpha

        # EMA smoothed probabilities per tracked face slot for stability
        self.smoothed_probs: Optional[np.ndarray] = None
        self._smoothed_probs_by_id: Dict[int, np.ndarray] = {}
        self.onnx_net: Optional[cv2.dnn.Net] = None
        self.expects_rgb: bool = False

        # Load model
        self.model = self._load_model(model_path)
        if self.model is not None:
            self.model.to(self.device)
            self.model.eval()
            self.expected_input_size: Tuple[int, int] = (
                (self.model.input_size, self.model.input_size)
                if isinstance(self.model, TransferFERResNet)
                else (48, 48)
            )
        else:
            self.expected_input_size = (224, 224)

    def _find_default_checkpoint(self) -> Optional[Path]:
        """Scans the models directory for the best available checkpoint."""
        models_dir = PROJECT_ROOT / "models"
        candidates = [
            models_dir / "final_model_best.pth",
            models_dir / "transfer_resnet18_best.pth",
            models_dir / "exp_Full_Regularization_best.pth",
            models_dir / "exp_Dropout_Only_best.pth",
            models_dir / "baseline_cnn_best.pth",
            models_dir / "exp_Baseline_NoReg_best.pth",
            models_dir / "final_model_last.pth",
            models_dir / "exp_Dropout_Only_last.pth",
            models_dir / "exp_Baseline_NoReg_last.pth",
            models_dir / "enet_b0_8_best_vgaf.onnx",
        ]
        for c in candidates:
            if c.exists():
                return c

        # Any .pth in models/
        other_pths = list(models_dir.glob("*.pth"))
        if other_pths:
            return other_pths[0]

        return None

    def _load_model(self, model_path: Optional[str]) -> Optional[torch.nn.Module]:
        """Instantiates CNN architecture (or ONNX AffectNet/HSEmotion model) and loads weights."""
        if model_path:
            resolved_path = Path(model_path)
            if not resolved_path.exists() and not resolved_path.is_absolute():
                candidate = PROJECT_ROOT / resolved_path
                if candidate.exists():
                    resolved_path = candidate
            if not resolved_path.exists():
                print(f"[!] Warning: Specified model checkpoint not found: {model_path}")
        else:
            resolved_path = self._find_default_checkpoint()

        if resolved_path and resolved_path.exists():
            if resolved_path.suffix.lower() == ".onnx":
                print(f"Loading emotion recognition ONNX model from: {resolved_path.name}")
                self.onnx_net = cv2.dnn.readNetFromONNX(str(resolved_path))
                self.expects_rgb = True
                print("Successfully loaded ONNX model (AffectNet/VGAF EfficientNet-B0)")
                return None

            print(f"Loading emotion recognition model weights from: {resolved_path.name}")
            checkpoint = torch.load(resolved_path, map_location=self.device, weights_only=False)
            state_dict = checkpoint.get("model_state_dict", checkpoint)

            # Detect architecture type from metadata or state_dict keys
            arch = checkpoint.get("arch") if isinstance(checkpoint, dict) else None
            if arch == "TransferFERResNet" or any(
                k.startswith("backbone.") for k in state_dict.keys()
            ):
                model = TransferFERResNet(
                    num_classes=self.num_classes,
                    input_size=int(checkpoint.get("input_size", 96)),
                )
            elif arch == "ImprovedFERCNN" or any(k.startswith("features.") for k in state_dict.keys()):
                model = ImprovedFERCNN(
                    in_channels=1,
                    num_classes=self.num_classes,
                )
            elif any(k.startswith("conv1_1") for k in state_dict.keys()):
                has_bn = any("bn1_1" in k for k in state_dict.keys())
                model = RegularizedCNN(
                    in_channels=1,
                    num_classes=self.num_classes,
                    use_batch_norm=has_bn,
                    use_dropout=True,
                )
            else:
                model = BaselineCNN(in_channels=1, num_classes=self.num_classes)

            model.load_state_dict(state_dict)
            print(f"Successfully loaded weights into {model.__class__.__name__}")
        else:
            model = BaselineCNN(in_channels=1, num_classes=self.num_classes)
            print("[!] Warning: No checkpoint found. Initializing model with default weights.")

        return model

    @torch.no_grad()
    def predict(self, face_roi: np.ndarray, track_id: int = 0) -> Tuple[str, float, Dict[str, float]]:
        """
        Runs CNN/ONNX inference on a preprocessed face ROI.

        Args:
            face_roi: Normalized float32 numpy array ((224,224,3) RGB for ONNX, or (H,W,1) gray for PyTorch).
            track_id: Face slot index so multiple faces keep independent smoothing state.

        Returns:
            top_emotion: Name of highest probability emotion (e.g. 'happy').
            confidence: Highest probability as a percentage (e.g. 91.4).
            prob_dict: Dictionary mapping each emotion class to its confidence percentage.
        """
        if self.onnx_net is not None:
            norm_img = (face_roi.astype(np.float32) - _IMAGENET_MEAN) / _IMAGENET_STD
            blob = np.transpose(norm_img, (2, 0, 1))[None, ...]
            self.onnx_net.setInput(blob)
            logits = self.onnx_net.forward()[0][_HSEMOTION_7CLASS_INDICES]
            exp_logits = np.exp(logits - np.max(logits))
            raw_probs = (exp_logits / exp_logits.sum()).astype(np.float32)
        else:
            assert self.model is not None
            # Convert (H, W, C) -> (2, C, H, W) with horizontal-flip TTA for stability
            tensor_in = torch.from_numpy(face_roi).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
            tensor_tta = torch.cat([tensor_in, torch.flip(tensor_in, dims=[-1])], dim=0)

            logits = self.model(tensor_tta)
            raw_probs = F.softmax(logits, dim=-1).mean(dim=0).cpu().numpy()

        # Apply Exponential Moving Average (EMA) smoothing per face slot
        prev_probs = self._smoothed_probs_by_id.get(track_id)
        if prev_probs is None:
            smoothed = raw_probs
        else:
            smoothed = (
                self.smoothing_alpha * raw_probs
                + (1.0 - self.smoothing_alpha) * prev_probs
            )
        self._smoothed_probs_by_id[track_id] = smoothed
        if track_id == 0:
            self.smoothed_probs = smoothed

        top_idx = int(np.argmax(smoothed))
        top_emotion = self.classes[top_idx]
        confidence = float(smoothed[top_idx] * 100.0)

        prob_dict = {
            cls_name: float(smoothed[i] * 100.0)
            for i, cls_name in enumerate(self.classes)
        }

        return top_emotion, confidence, prob_dict

    def reset_smoothing(self, active_count: int = 0) -> None:
        """Resets temporal smoothing history (or trims slots beyond active_count)."""
        if active_count <= 0:
            self.smoothed_probs = None
            self._smoothed_probs_by_id.clear()
        else:
            stale = [k for k in self._smoothed_probs_by_id if k >= active_count]
            for k in stale:
                del self._smoothed_probs_by_id[k]
