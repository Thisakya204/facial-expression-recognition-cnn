"""
Futuristic Sci-Fi Biometric HUD, Landmark Wireframe, Radar Chart,
and Waveform Visualizer for Real-Time Facial Expression Recognition.
"""
from collections import deque
from typing import Dict, Tuple, List, Optional
import cv2
import numpy as np

from ..data.config import CLASSES


# Vibrant BGR Color palette for each emotion
EMOTION_COLORS: Dict[str, Tuple[int, int, int]] = {
    "neutral": (240, 230, 200),   # Bright Ice-White / Cyan tint
    "happy": (125, 225, 80),      # Emerald Green
    "sad": (60, 175, 245),        # Amber / Warm Gold
    "angry": (80, 95, 245),       # Coral Red
    "fear": (215, 105, 235),      # Magenta / Violet
    "surprise": (245, 200, 60),   # Electric Sky Cyan
    "disgust": (235, 140, 95),    # Cool Indigo-Blue
}

CYAN_MAIN = (245, 215, 75)        # Primary futuristic cyan (BGR)
CYAN_BRIGHT = (255, 245, 185)     # Bright glowing node accent
CYAN_DIM = (150, 125, 45)         # Subtle HUD border/grid cyan
PANEL_BG = (30, 22, 16)           # Deep dark slate glass fill


class RealtimeVisualizer:
    """
    Renders a futuristic sci-fi biometric HUD:
    - Double-layered glowing cyan face bracket + landmark mesh + callout card
    - Top-left live camera/system telemetry panel
    - Top-right emotion confidence card with sorted bars, 7-axis radar chart, and live waveforms
    - Tactical top/bottom/side reticle tick marks
    """

    def __init__(
        self,
        classes: List[str] = CLASSES,
        show_hud: bool = True,
        hud_width: int = 385,
    ):
        self.classes = classes
        self.show_hud = show_hud
        self.hud_width = hud_width
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self._wave_primary: deque[float] = deque([0.25] * 42, maxlen=42)
        self._wave_secondary: deque[float] = deque([0.15] * 42, maxlen=42)

    @staticmethod
    def _draw_glass_panel(
        frame: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        alpha: float = 0.72,
        chamfer: int = 10,
        border_color: Tuple[int, int, int] = CYAN_DIM,
        accent_color: Tuple[int, int, int] = CYAN_MAIN,
    ) -> None:
        """Draws a chamfered semi-transparent dark glass panel with cyan corner accents."""
        fh, fw = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(fw, x2), min(fh, y2)
        if x2 <= x1 + 4 or y2 <= y1 + 4:
            return

        c = min(chamfer, (x2 - x1) // 4, (y2 - y1) // 4)
        pts = np.array([
            [x1 + c, y1],
            [x2 - c, y1],
            [x2, y1 + c],
            [x2, y2 - c],
            [x2 - c, y2],
            [x1 + c, y2],
            [x1, y2 - c],
            [x1, y1 + c],
        ], dtype=np.int32)

        # Blend only the local ROI for fast frame rates
        roi = frame[y1:y2, x1:x2]
        overlay = roi.copy()
        local_pts = pts - np.array([x1, y1], dtype=np.int32)
        cv2.fillPoly(overlay, [local_pts], PANEL_BG)
        cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)

        # Outer thin border
        cv2.polylines(frame, [pts], True, border_color, 1, cv2.LINE_AA)

        # Bright corner ticks
        arm = max(8, c + 6)
        cv2.line(frame, (x1 + c, y1), (x1 + arm, y1), accent_color, 2, cv2.LINE_AA)
        cv2.line(frame, (x1, y1 + c), (x1, y1 + arm), accent_color, 2, cv2.LINE_AA)
        cv2.line(frame, (x2 - c, y1), (x2 - arm, y1), accent_color, 2, cv2.LINE_AA)
        cv2.line(frame, (x2, y1 + c), (x2, y1 + arm), accent_color, 2, cv2.LINE_AA)
        cv2.line(frame, (x1 + c, y2), (x1 + arm, y2), accent_color, 2, cv2.LINE_AA)
        cv2.line(frame, (x1, y2 - c), (x1, y2 - arm), accent_color, 2, cv2.LINE_AA)
        cv2.line(frame, (x2 - c, y2), (x2 - arm, y2), accent_color, 2, cv2.LINE_AA)
        cv2.line(frame, (x2, y2 - c), (x2, y2 - arm), accent_color, 2, cv2.LINE_AA)

    @staticmethod
    def _draw_dashed_line(
        frame: np.ndarray,
        pt1: Tuple[int, int],
        pt2: Tuple[int, int],
        color: Tuple[int, int, int],
        thickness: int = 1,
        dash_len: int = 4,
    ) -> None:
        """Draws a clean dashed line segment between two points."""
        x1, y1 = pt1
        x2, y2 = pt2
        dist = float(np.hypot(x2 - x1, y2 - y1))
        if dist < 2:
            return
        steps = max(1, int(dist / (dash_len * 2)))
        for i in range(steps):
            t0 = i / steps
            t1 = min(1.0, (i + 0.55) / steps)
            p0 = (int(x1 + (x2 - x1) * t0), int(y1 + (y2 - y1) * t0))
            p1 = (int(x1 + (x2 - x1) * t1), int(y1 + (y2 - y1) * t1))
            cv2.line(frame, p0, p1, color, thickness, cv2.LINE_AA)

    def _draw_biometric_mesh(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        landmarks: Optional[Dict[str, Tuple[float, float]]],
    ) -> None:
        """Draws glowing cyan landmark nodes and wireframe mesh over the detected face."""
        x, y, w, h = bbox
        if w < 30 or h < 30:
            return

        if landmarks and all(k in landmarks for k in ("right_eye", "left_eye", "nose", "mouth_right", "mouth_left")):
            re = np.array(landmarks["right_eye"], dtype=np.float32)
            le = np.array(landmarks["left_eye"], dtype=np.float32)
            nose = np.array(landmarks["nose"], dtype=np.float32)
            mr = np.array(landmarks["mouth_right"], dtype=np.float32)
            ml = np.array(landmarks["mouth_left"], dtype=np.float32)
        else:
            re = np.array([x + 0.34 * w, y + 0.39 * h], dtype=np.float32)
            le = np.array([x + 0.66 * w, y + 0.39 * h], dtype=np.float32)
            nose = np.array([x + 0.50 * w, y + 0.58 * h], dtype=np.float32)
            mr = np.array([x + 0.37 * w, y + 0.74 * h], dtype=np.float32)
            ml = np.array([x + 0.63 * w, y + 0.74 * h], dtype=np.float32)

        eye_vec = le - re
        eye_dist = max(float(np.linalg.norm(eye_vec)), w * 0.25)
        u = eye_vec / max(float(np.linalg.norm(eye_vec)), 1e-5)  # right-ward face axis
        v = np.array([-u[1], u[0]], dtype=np.float32)             # downward face axis
        eye_mid = 0.5 * (re + le)
        mouth_mid = 0.5 * (mr + ml)
        face_span = max(float(np.linalg.norm(mouth_mid - eye_mid)), h * 0.25)

        def pt(arr: np.ndarray) -> Tuple[int, int]:
            return (int(round(arr[0])), int(round(arr[1])))

        # Eyebrow arches
        brow_r_out = re - u * (0.28 * eye_dist) - v * (0.24 * face_span)
        brow_r_mid = re - v * (0.31 * face_span)
        brow_r_in = re + u * (0.22 * eye_dist) - v * (0.22 * face_span)

        brow_l_in = le - u * (0.22 * eye_dist) - v * (0.22 * face_span)
        brow_l_mid = le - v * (0.31 * face_span)
        brow_l_out = le + u * (0.28 * eye_dist) - v * (0.24 * face_span)

        # Eye contours
        r_eye_pts = [
            re - u * (0.20 * eye_dist),
            re - v * (0.10 * face_span),
            re + u * (0.20 * eye_dist),
            re + v * (0.10 * face_span),
        ]
        l_eye_pts = [
            le - u * (0.20 * eye_dist),
            le - v * (0.10 * face_span),
            le + u * (0.20 * eye_dist),
            le + v * (0.10 * face_span),
        ]

        # Nose & mouth contour
        nose_bridge = eye_mid + v * (0.12 * face_span)
        nose_r = nose - u * (0.16 * eye_dist) + v * (0.04 * face_span)
        nose_l = nose + u * (0.16 * eye_dist) + v * (0.04 * face_span)
        mouth_top = mouth_mid - v * (0.11 * face_span)
        mouth_bot = mouth_mid + v * (0.13 * face_span)

        # Jawline contour anchored to eye/mouth geometry
        cheek_r_top = re - u * (0.52 * eye_dist) + v * (0.10 * face_span)
        cheek_r_mid = re - u * (0.50 * eye_dist) + v * (0.65 * face_span)
        jaw_r = mr - u * (0.34 * eye_dist) + v * (0.24 * face_span)
        chin = mouth_mid + v * (0.54 * face_span)
        jaw_l = ml + u * (0.34 * eye_dist) + v * (0.24 * face_span)
        cheek_l_mid = le + u * (0.50 * eye_dist) + v * (0.65 * face_span)
        cheek_l_top = le + u * (0.52 * eye_dist) + v * (0.10 * face_span)

        mesh_color = (225, 195, 70)
        sub_color = (180, 150, 50)

        # Draw wireframe connections
        polylines = [
            [brow_r_out, brow_r_mid, brow_r_in],
            [brow_l_in, brow_l_mid, brow_l_out],
            [cheek_r_top, cheek_r_mid, jaw_r, chin, jaw_l, cheek_l_mid, cheek_l_top],
            [brow_r_in, nose_bridge, nose, nose_r],
            [brow_l_in, nose_bridge, nose, nose_l],
            [mr, mouth_top, ml, mouth_bot, mr],
        ]
        for poly in polylines:
            arr = np.array([pt(p) for p in poly], dtype=np.int32)
            cv2.polylines(frame, [arr], False, mesh_color, 1, cv2.LINE_AA)

        for eye_poly in (r_eye_pts, l_eye_pts):
            arr = np.array([pt(p) for p in eye_poly], dtype=np.int32)
            cv2.polylines(frame, [arr], True, mesh_color, 1, cv2.LINE_AA)

        # Subtle structural cross-links
        for a, b in [
            (brow_r_out, cheek_r_top),
            (brow_l_out, cheek_l_top),
            (nose_r, mr),
            (nose_l, ml),
            (jaw_r, mr),
            (jaw_l, ml),
            (mouth_bot, chin),
        ]:
            self._draw_dashed_line(frame, pt(a), pt(b), sub_color, 1, dash_len=4)

        # Eye center reticles (+)
        for eye_c in (re, le, nose_bridge):
            cx_i, cy_i = pt(eye_c)
            cv2.line(frame, (cx_i - 6, cy_i), (cx_i + 6, cy_i), CYAN_BRIGHT, 1, cv2.LINE_AA)
            cv2.line(frame, (cx_i, cy_i - 6), (cx_i, cy_i + 6), CYAN_BRIGHT, 1, cv2.LINE_AA)

        # Glowing landmark nodes
        all_nodes = [
            brow_r_out, brow_r_mid, brow_r_in,
            brow_l_in, brow_l_mid, brow_l_out,
            re, le, nose_bridge, nose, nose_r, nose_l,
            mr, mouth_top, ml, mouth_bot,
            cheek_r_top, cheek_r_mid, jaw_r, chin, jaw_l, cheek_l_mid, cheek_l_top,
        ]
        for node in all_nodes:
            nx, ny = pt(node)
            cv2.circle(frame, (nx, ny), 3, CYAN_MAIN, cv2.FILLED, cv2.LINE_AA)
            cv2.circle(frame, (nx, ny), 1, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)

    def draw_face_box(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        emotion: str,
        confidence: float,
        face_id: int = 1,
        det_score: Optional[float] = None,
        landmarks: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> np.ndarray:
        """
        Draws futuristic double-layered cyan brackets, biometric landmark mesh,
        and a floating side callout card connected by a leader line.
        """
        x, y, w, h = bbox
        fh, fw = frame.shape[:2]

        # 1. Landmark wireframe inside face region
        self._draw_biometric_mesh(frame, bbox, landmarks)

        # 2. Inner thin frame + outer glowing double corner brackets
        pad = max(6, int(w * 0.04))
        ix1, iy1 = max(0, x), max(0, y)
        ix2, iy2 = min(fw - 1, x + w), min(fh - 1, y + h)
        ox1, oy1 = max(0, x - pad), max(0, y - pad)
        ox2, oy2 = min(fw - 1, x + w + pad), min(fh - 1, y + h + pad)

        cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), CYAN_DIM, 1, cv2.LINE_AA)

        arm = max(16, int(min(w, h) * 0.18))
        # Outer thick brackets
        for (px, py), (sx, sy) in [
            ((ox1, oy1), (1, 1)),
            ((ox2, oy1), (-1, 1)),
            ((ox1, oy2), (1, -1)),
            ((ox2, oy2), (-1, -1)),
        ]:
            cv2.line(frame, (px, py), (px + sx * arm, py), CYAN_MAIN, 2, cv2.LINE_AA)
            cv2.line(frame, (px, py), (px, py + sy * arm), CYAN_MAIN, 2, cv2.LINE_AA)
            # Inner parallel accent
            ipx, ipy = px + sx * 5, py + sy * 5
            iarm = max(10, arm - 8)
            cv2.line(frame, (ipx, ipy), (ipx + sx * iarm, ipy), CYAN_BRIGHT, 1, cv2.LINE_AA)
            cv2.line(frame, (ipx, ipy), (ipx, ipy + sy * iarm), CYAN_BRIGHT, 1, cv2.LINE_AA)

        # Mid-edge tick marks
        mid_x, mid_y = (ox1 + ox2) // 2, (oy1 + oy2) // 2
        cv2.line(frame, (mid_x - 8, oy1), (mid_x + 8, oy1), CYAN_MAIN, 2, cv2.LINE_AA)
        cv2.line(frame, (mid_x - 8, oy2), (mid_x + 8, oy2), CYAN_MAIN, 2, cv2.LINE_AA)
        cv2.line(frame, (ox1, mid_y - 8), (ox1, mid_y + 8), CYAN_MAIN, 2, cv2.LINE_AA)
        cv2.line(frame, (ox2, mid_y - 8), (ox2, mid_y + 8), CYAN_MAIN, 2, cv2.LINE_AA)

        # 3. Floating Side Callout Card (FACE ID / EMOTION / DETECTION / TRACKING)
        card_w, card_h = 218, 86
        anchor_y = int(y + h * 0.62)

        # Prefer right side unless it would clip or overlap the top-right HUD
        hud_left_edge = fw - min(self.hud_width, fw - 20) - 25
        right_cx1 = ox2 + 28
        if right_cx1 + card_w < fw - 12 and (anchor_y - card_h // 2 > 295 or right_cx1 + card_w < hud_left_edge):
            cx1 = right_cx1
            leader_start = (ox2 - 2, int(y + h * 0.48))
            leader_elbow = (cx1 - 14, anchor_y - 16)
            leader_end = (cx1, anchor_y - 16)
        elif ox1 - 28 - card_w > 12:
            cx1 = ox1 - 28 - card_w
            leader_start = (ox1 + 2, int(y + h * 0.48))
            leader_elbow = (cx1 + card_w + 14, anchor_y - 16)
            leader_end = (cx1 + card_w, anchor_y - 16)
        else:
            # Compact top badge fallback on tight frames
            cx1 = max(10, min(fw - card_w - 10, ix1))
            cy1 = max(10, iy1 - card_h - 8) if iy1 - card_h - 8 > 10 else min(fh - card_h - 10, iy2 + 8)
            leader_start = leader_elbow = leader_end = None
            cy2 = cy1 + card_h
            cx2 = cx1 + card_w
            self._draw_callout_card(frame, cx1, cy1, cx2, cy2, face_id, emotion, confidence, det_score)
            return frame

        cy1 = max(14, min(fh - card_h - 30, anchor_y - card_h // 2))
        cy2 = cy1 + card_h
        cx2 = cx1 + card_w

        if leader_start is not None:
            cv2.circle(frame, leader_start, 3, CYAN_BRIGHT, cv2.FILLED, cv2.LINE_AA)
            cv2.line(frame, leader_start, leader_elbow, CYAN_MAIN, 1, cv2.LINE_AA)
            cv2.line(frame, leader_elbow, leader_end, CYAN_MAIN, 1, cv2.LINE_AA)

        self._draw_callout_card(frame, cx1, cy1, cx2, cy2, face_id, emotion, confidence, det_score)
        return frame

    def _draw_callout_card(
        self,
        frame: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        face_id: int,
        emotion: str,
        confidence: float,
        det_score: Optional[float],
    ) -> None:
        self._draw_glass_panel(frame, x1, y1, x2, y2, alpha=0.76, chamfer=8)
        emo_color = EMOTION_COLORS.get(emotion.lower(), CYAN_BRIGHT)

        cv2.putText(
            frame,
            f"FACE ID: #{face_id:04d}  |  TARGET",
            (x1 + 10, y1 + 20),
            self.font,
            0.40,
            (235, 245, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.line(frame, (x1 + 10, y1 + 26), (x2 - 10, y1 + 26), CYAN_DIM, 1, cv2.LINE_AA)

        cv2.putText(
            frame,
            f"EMOTION: {emotion.upper()} [{confidence:.1f}%]",
            (x1 + 10, y1 + 43),
            self.font,
            0.39,
            emo_color,
            1,
            cv2.LINE_AA,
        )
        det_pct = (det_score * 100.0) if det_score is not None else confidence
        cv2.putText(
            frame,
            f"FACE SCORE: {det_pct:.1f}%",
            (x1 + 10, y1 + 60),
            self.font,
            0.37,
            (195, 210, 225),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "TRACKING: ",
            (x1 + 10, y1 + 76),
            self.font,
            0.37,
            (195, 210, 225),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "ACTIVE",
            (x1 + 78, y1 + 76),
            self.font,
            0.37,
            (120, 245, 110),
            1,
            cv2.LINE_AA,
        )

    def _draw_brain_icon(self, frame: np.ndarray, cx: int, cy: int) -> None:
        """Draws a minimal glowing neural/brain emblem in the HUD header."""
        cv2.circle(frame, (cx - 4, cy), 6, CYAN_MAIN, 1, cv2.LINE_AA)
        cv2.circle(frame, (cx + 4, cy), 6, CYAN_MAIN, 1, cv2.LINE_AA)
        cv2.line(frame, (cx, cy - 7), (cx, cy + 7), CYAN_BRIGHT, 1, cv2.LINE_AA)
        for dx, dy in [(-5, -2), (-4, 3), (5, -2), (4, 3)]:
            cv2.circle(frame, (cx + dx, cy + dy), 1, CYAN_BRIGHT, cv2.FILLED, cv2.LINE_AA)

    def _draw_radar_chart(
        self,
        frame: np.ndarray,
        cx: int,
        cy: int,
        radius: int,
        probabilities: Dict[str, float],
    ) -> None:
        """Draws a 7-axis spider/radar chart of emotion probabilities."""
        n = len(self.classes)
        angles = [-np.pi / 2.0 + (2.0 * np.pi * i) / n for i in range(n)]

        # Concentric rings
        for ring_frac in (0.35, 0.68, 1.0):
            r = radius * ring_frac
            ring_pts = np.array(
                [[int(cx + r * np.cos(a)), int(cy + r * np.sin(a))] for a in angles],
                dtype=np.int32,
            )
            cv2.polylines(frame, [ring_pts], True, (85, 80, 60), 1, cv2.LINE_AA)

        # Radial axes + short vertex labels
        poly_pts = []
        for cls_name, ang in zip(self.classes, angles):
            ex = int(cx + radius * np.cos(ang))
            ey = int(cy + radius * np.sin(ang))
            cv2.line(frame, (cx, cy), (ex, ey), (85, 80, 60), 1, cv2.LINE_AA)

            # Label slightly outside outer ring
            lx = int(cx + (radius + 14) * np.cos(ang)) - 10
            ly = int(cy + (radius + 12) * np.sin(ang)) + 3
            cv2.putText(
                frame,
                cls_name[:3].capitalize(),
                (lx, ly),
                self.font,
                0.31,
                (190, 205, 220),
                1,
                cv2.LINE_AA,
            )

            prob = probabilities.get(cls_name, 0.0)
            # Boost low values slightly via sqrt for readable spider polygon shape
            norm_r = max(0.12, min(1.0, float(np.sqrt(max(prob, 0.0) / 100.0)))) * radius
            poly_pts.append([int(cx + norm_r * np.cos(ang)), int(cy + norm_r * np.sin(ang))])

        poly_arr = np.array(poly_pts, dtype=np.int32)
        # Translucent cyan fill inside radar polygon
        x1, y1 = max(0, cx - radius - 2), max(0, cy - radius - 2)
        x2, y2 = min(frame.shape[1], cx + radius + 3), min(frame.shape[0], cy + radius + 3)
        if x2 > x1 and y2 > y1:
            roi = frame[y1:y2, x1:x2]
            ov = roi.copy()
            cv2.fillPoly(ov, [poly_arr - np.array([x1, y1], dtype=np.int32)], (210, 175, 50))
            cv2.addWeighted(ov, 0.35, roi, 0.65, 0, roi)

        cv2.polylines(frame, [poly_arr], True, CYAN_BRIGHT, 1, cv2.LINE_AA)
        for cls_name, (px, py) in zip(self.classes, poly_pts):
            col = EMOTION_COLORS.get(cls_name.lower(), CYAN_BRIGHT)
            cv2.circle(frame, (px, py), 3, col, cv2.FILLED, cv2.LINE_AA)

    def _draw_waveform_box(
        self,
        frame: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        values: deque,
        line_color: Tuple[int, int, int],
    ) -> None:
        """Draws a live scrolling waveform trace with subtle grid background."""
        cv2.rectangle(frame, (x1, y1), (x2, y2), (55, 50, 42), 1, cv2.LINE_AA)
        mid_y = (y1 + y2) // 2
        cv2.line(frame, (x1 + 2, mid_y), (x2 - 2, mid_y), (60, 58, 52), 1, cv2.LINE_AA)

        vals = list(values)
        if len(vals) < 2:
            return
        w = max(1, x2 - x1 - 4)
        h = max(1, y2 - y1 - 6)
        pts = []
        for idx, val in enumerate(vals):
            px = x1 + 2 + int((idx / (len(vals) - 1)) * w)
            clamped = max(0.0, min(1.0, float(val)))
            py = y2 - 3 - int(clamped * h)
            pts.append([px, py])
        cv2.polylines(frame, [np.array(pts, dtype=np.int32)], False, line_color, 1, cv2.LINE_AA)

    def draw_confidence_hud(
        self,
        frame: np.ndarray,
        probabilities: Dict[str, float],
        active_emotion: Optional[str] = None,
    ) -> np.ndarray:
        """
        Draws top-right glass card with sorted horizontal probability bars,
        a 7-axis radar chart, and dual live confidence waveforms.
        """
        if not self.show_hud or not probabilities:
            return frame

        frame_h, frame_w = frame.shape[:2]
        hud_w = min(self.hud_width, frame_w - 24)
        hud_h = 260
        if frame_w < 240 or frame_h < hud_h + 30 or hud_w < 200:
            return frame

        margin_x = frame_w - hud_w - 16
        margin_y = 16
        self._draw_glass_panel(
            frame,
            margin_x,
            margin_y,
            margin_x + hud_w,
            margin_y + hud_h,
            alpha=0.74,
            chamfer=12,
        )

        # Header icon + title
        self._draw_brain_icon(frame, margin_x + 22, margin_y + 22)
        cv2.putText(
            frame,
            "EMOTION CONFIDENCE",
            (margin_x + 38, margin_y + 27),
            self.font,
            0.52,
            (240, 245, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.line(
            frame,
            (margin_x + 14, margin_y + 38),
            (margin_x + hud_w - 14, margin_y + 38),
            CYAN_DIM,
            1,
            cv2.LINE_AA,
        )

        # Sort emotions descending for clear live readability
        sorted_items = sorted(
            [(cls_name, probabilities.get(cls_name, 0.0)) for cls_name in self.classes],
            key=lambda kv: kv[1],
            reverse=True,
        )
        top_p = sorted_items[0][1] / 100.0 if sorted_items else 0.0
        sec_p = sorted_items[1][1] / 100.0 if len(sorted_items) > 1 else 0.0
        self._wave_primary.append(top_p)
        self._wave_secondary.append(sec_p)

        # Left column: sorted bars
        show_analytics = hud_w >= 320
        bars_w = int(hud_w * 0.50) if show_analytics else (hud_w - 28)
        bar_x = margin_x + 16
        for idx, (cls_name, prob) in enumerate(sorted_items):
            row_y = margin_y + 56 + idx * 28
            is_top = (active_emotion and cls_name.lower() == active_emotion.lower()) or idx == 0
            label_col = (255, 255, 255) if is_top else (195, 210, 225)
            bar_col = (245, 245, 245) if is_top else EMOTION_COLORS.get(cls_name.lower(), CYAN_MAIN)

            cv2.putText(
                frame,
                cls_name.upper(),
                (bar_x, row_y),
                self.font,
                0.38,
                label_col,
                1,
                cv2.LINE_AA,
            )
            pct_str = f"{prob:4.1f}%"
            cv2.putText(
                frame,
                pct_str,
                (bar_x + bars_w - 42, row_y),
                self.font,
                0.38,
                label_col,
                1,
                cv2.LINE_AA,
            )

            # Thin sleek track + filled bar underneath text
            by1 = row_y + 5
            by2 = row_y + 9
            cv2.rectangle(frame, (bar_x, by1), (bar_x + bars_w - 4, by2), (62, 58, 52), cv2.FILLED)
            fill_w = int(max(0.0, min(1.0, prob / 100.0)) * (bars_w - 4))
            if fill_w > 0:
                cv2.rectangle(frame, (bar_x, by1), (bar_x + fill_w, by2), bar_col, cv2.FILLED)

        # Right column: 7-axis radar chart + dual live waveforms
        if show_analytics:
            right_x1 = bar_x + bars_w + 14
            right_x2 = margin_x + hud_w - 16
            radar_cx = (right_x1 + right_x2) // 2
            radar_cy = margin_y + 105
            radar_r = min(40, (right_x2 - right_x1) // 2 - 14)
            if radar_r >= 24:
                self._draw_radar_chart(frame, radar_cx, radar_cy, radar_r, probabilities)

            wave_y1 = margin_y + 172
            self._draw_waveform_box(frame, right_x1, wave_y1, right_x2, wave_y1 + 33, self._wave_primary, CYAN_MAIN)
            self._draw_waveform_box(frame, right_x1, wave_y1 + 41, right_x2, wave_y1 + 74, self._wave_secondary, (220, 110, 235))

        return frame

    def draw_status_header(
        self,
        frame: np.ndarray,
        fps: float,
        num_faces: int,
        camera_id: int = 0,
    ) -> np.ndarray:
        """Draws top-left telemetry panel, tactical reticle tick marks, and bottom footer."""
        fh, fw = frame.shape[:2]

        # 1. Top-left glass telemetry panel
        panel_w = min(295, fw - 24)
        panel_h = 74
        if fw >= 260 and fh >= 160:
            x1, y1 = 16, 16
            self._draw_glass_panel(frame, x1, y1, x1 + panel_w, y1 + panel_h, alpha=0.74, chamfer=10)

            # Live green dot
            dot_col = (90, 235, 110) if num_faces > 0 else (70, 185, 245)
            cv2.circle(frame, (x1 + 16, y1 + 20), 4, dot_col, cv2.FILLED, cv2.LINE_AA)
            cv2.putText(
                frame,
                f"LIVE // CAM_{camera_id:02d}  |  {fh}p",
                (x1 + 26, y1 + 24),
                self.font,
                0.44,
                (140, 245, 150) if num_faces > 0 else CYAN_BRIGHT,
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}  |  FACES DETECTED: {num_faces}",
                (x1 + 14, y1 + 44),
                self.font,
                0.38,
                (225, 235, 245),
                1,
                cv2.LINE_AA,
            )
            sys_txt = "SYSTEM: STABLE // BIOMETRIC ANALYSIS" if num_faces > 0 else "SYSTEM: SCANNING // NO TARGET"
            cv2.putText(
                frame,
                sys_txt,
                (x1 + 14, y1 + 62),
                self.font,
                0.35,
                (180, 200, 215),
                1,
                cv2.LINE_AA,
            )

        # 2. Tactical center top & bottom reticle tick marks (only when HUD is active)
        if self.show_hud and fw >= 640 and fh >= 360:
            cx, cy = fw // 2, fh // 2
            for ry in (18, fh - 26):
                cv2.circle(frame, (cx, ry), 9, CYAN_DIM, 1, cv2.LINE_AA)
                cv2.line(frame, (cx - 13, ry), (cx + 13, ry), CYAN_MAIN, 1, cv2.LINE_AA)
                cv2.line(frame, (cx, ry - 13), (cx, ry + 13), CYAN_MAIN, 1, cv2.LINE_AA)
                for offset in range(-80, 81, 10):
                    if abs(offset) < 18:
                        continue
                    tick_h = 6 if offset % 20 == 0 else 3
                    cv2.line(frame, (cx + offset, ry - tick_h), (cx + offset, ry), CYAN_DIM, 1, cv2.LINE_AA)

            # Side left/right vertical micro-reticles
            for rx in (18, fw - 18):
                for dy in range(-40, 41, 10):
                    tick_w = 7 if dy % 20 == 0 else 4
                    sign = 1 if rx < cx else -1
                    cv2.line(frame, (rx, cy + dy), (rx + sign * tick_w, cy + dy), CYAN_DIM, 1, cv2.LINE_AA)

        # 3. Bottom-left subtle keyboard hint
        footer_text = "[q]: Exit  |  [h]: Toggle HUD  |  [s]: Snapshot"
        cv2.putText(
            frame,
            footer_text,
            (18, fh - 12),
            self.font,
            0.39,
            (205, 215, 225),
            1,
            cv2.LINE_AA,
        )

        return frame
