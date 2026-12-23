import cv2
import mediapipe as mp
import numpy as np
import random
import math
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import List, Tuple, Optional


@dataclass
class Config:
    glow_intensity: int = 6
    line_thickness: int = 2
    smoothing_factor: float = 0.3

    max_hands: int = 2
    detection_confidence: float = 0.5
    tracking_confidence: float = 0.5

    enable_particles: bool = False
    enable_trails: bool = False
    enable_aura: bool = True
    enable_fingertip_pulse: bool = True
    enable_beam: bool = True

    cinematic_darkening: float = 0.25
    bloom_intensity: float = 0.3
    pulse_speed: float = 3.0

    beam_fade_speed: float = 4.0

    beam_blend_alpha: float = 0.85

    join_effect_distance_threshold: float = 60.0
    join_effect_intensity: float = 1.0
    join_effect_max_size: int = 40
    join_effect_fade_speed: float = 8.0

    enable_shield: bool = True
    shield_radius: int = 120
    shield_rotation_speed: float = 2.0
    shield_glow_intensity: float = 0.6
    shield_color: Tuple[int, int, int] = (0, 140, 255)

    enable_writing: bool = True
    pen_thickness: int = 6
    pen_steadiness: float = 80.0
    pen_lift_frames: int = 4
    pen_max_jump: int = 200

    enable_fix: bool = True
    fix_delay: float = 1.5
    fix_max_score: float = 0.24
    letter_size: float = 0.6
    letter_thickness: int = 4

    skeleton_glow_alpha: float = 0.35

    aura_alpha: float = 0.08

    colors: dict = field(default_factory=lambda: {
        'primary':   (0, 255, 255),
        'secondary': (255, 0, 255),
        'accent':    (255, 255, 0),
        'energy':    (0, 255, 0),
        'purple':    (128, 0, 255),
        'pink':      (255, 105, 180),

        'beam_core':      (255, 255, 255),
        'beam_highlight': (200, 220, 255),

        'thumb_line':  (20, 80, 255),
        'index_line':  (255, 255, 0),
        'middle_line': (220, 0, 255),
        'ring_line':   (255, 60, 140),
        'pinky_line':  (0, 220, 255),
    })


class HandTracker:
    def __init__(self, config: Config):
        self.config = config
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=config.max_hands,
            min_detection_confidence=config.detection_confidence,
            min_tracking_confidence=config.tracking_confidence,
            model_complexity=0
        )

        self.connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20),
            (0, 17)
        ]

    def detect_hands(self, frame: np.ndarray) -> Optional[List[List[Tuple[int, int]]]]:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        if not results.multi_hand_landmarks:
            return None

        h, w = frame.shape[:2]
        all_landmarks = []
        for hand_landmarks in results.multi_hand_landmarks:
            landmarks = []
            for lm in hand_landmarks.landmark:
                x = int(lm.x * w)
                y = int(lm.y * h)
                landmarks.append((x, y))
            all_landmarks.append(landmarks)

        return all_landmarks


class NeonRenderer:
    def __init__(self, config: Config):
        self.config = config
        self.pulse_time = 0.0
        self.connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20),
            (0, 17)
        ]

    def update(self, dt: float):
        self.pulse_time += dt

    def draw_neon_line_on_overlay(self, overlay: np.ndarray,
                                   pt1: Tuple[int, int], pt2: Tuple[int, int],
                                   color: Tuple[int, int, int],
                                   base_thickness: int = 2):
        n = self.config.glow_intensity

        for i in range(n, 0, -1):
            thickness = base_thickness + (i - 1) * 2
            alpha = self.config.skeleton_glow_alpha * (1.0 - (i - 1) / n)
            alpha = max(0.0, min(1.0, alpha))
            if i == 1:
                alpha = 0.9

            glow_color = tuple(int(c * alpha) for c in color)
            cv2.line(overlay, pt1, pt2, glow_color, thickness, cv2.LINE_AA)

    def draw_hand_skeleton(self, frame: np.ndarray,
                            landmarks: List[Tuple[int, int]],
                            color: Tuple[int, int, int]):
        h, w = frame.shape[:2]
        overlay = np.zeros((h, w, 3), dtype=np.uint8)

        for c0, c1 in self.connections:
            if c0 < len(landmarks) and c1 < len(landmarks):
                pt1 = (int(landmarks[c0][0]), int(landmarks[c0][1]))
                pt2 = (int(landmarks[c1][0]), int(landmarks[c1][1]))
                self.draw_neon_line_on_overlay(overlay, pt1, pt2, color,
                                               self.config.line_thickness)

        cv2.add(frame, overlay, dst=frame)

    def draw_hand_aura(self, frame: np.ndarray,
                       landmarks: List[Tuple[int, int]],
                       color: Tuple[int, int, int]):
        if not self.config.enable_aura or len(landmarks) < 21:
            return

        palm_indices = [0, 5, 9, 13, 17]
        palm_x = int(sum(landmarks[i][0] for i in palm_indices) / len(palm_indices))
        palm_y = int(sum(landmarks[i][1] for i in palm_indices) / len(palm_indices))

        pulse = math.sin(self.pulse_time * self.config.pulse_speed) * 0.15 + 1.0
        base_radius = int(35 * pulse)

        h, w = frame.shape[:2]
        overlay = np.zeros((h, w, 3), dtype=np.uint8)

        num_rings = 5
        for i in range(num_rings):
            radius = base_radius + i * 7
            alpha = self.config.aura_alpha * (1.0 - i / num_rings)
            ring_color = tuple(int(c * alpha) for c in color)
            cv2.circle(overlay, (palm_x, palm_y), radius, ring_color, 2, cv2.LINE_AA)

        cv2.add(frame, overlay, dst=frame)


class BeamEffect:
    def __init__(self, config: Config):
        self.config = config
        self.beam_alpha = 0.0
        self.target_alpha = 0.0
        self.time = 0.0
        self.hand1_landmarks: Optional[List[Tuple[int, int]]] = None
        self.hand2_landmarks: Optional[List[Tuple[int, int]]] = None

        self.join_alphas = {idx: 0.0 for idx in [4, 8, 12, 16, 20]}

        self.finger_colors = {
            4:  config.colors['thumb_line'],
            8:  config.colors['index_line'],
            12: config.colors['middle_line'],
            16: config.colors['ring_line'],
            20: config.colors['pinky_line'],
        }

    def update(self, dt: float, landmarks_list):
        self.time += dt

        current_hand_count = len(landmarks_list) if landmarks_list else 0
        self.target_alpha = 1.0 if current_hand_count >= 2 else 0.0

        alpha_diff = self.target_alpha - self.beam_alpha
        self.beam_alpha += alpha_diff * dt * self.config.beam_fade_speed
        self.beam_alpha = max(0.0, min(1.0, self.beam_alpha))

        if landmarks_list and len(landmarks_list) >= 2:
            self.hand1_landmarks = landmarks_list[0]
            self.hand2_landmarks = landmarks_list[1]

            hand1 = self.hand1_landmarks
            hand2 = self.hand2_landmarks
            for idx in self.join_alphas.keys():
                if idx < len(hand1) and idx < len(hand2):
                    x1, y1 = hand1[idx]
                    x2, y2 = hand2[idx]
                    dist = math.hypot(x2 - x1, y2 - y1)

                    target = 1.0 if dist < self.config.join_effect_distance_threshold else 0.0
                    j_diff = target - self.join_alphas[idx]
                    new_alpha = self.join_alphas[idx] + j_diff * dt * self.config.join_effect_fade_speed
                    self.join_alphas[idx] = max(0.0, min(1.0, new_alpha))
                else:
                    self._fade_out_join_alpha(idx, dt)
        else:
            self.hand1_landmarks = None
            self.hand2_landmarks = None
            for idx in self.join_alphas.keys():
                self._fade_out_join_alpha(idx, dt)

    def _fade_out_join_alpha(self, idx: int, dt: float):
        j_diff = 0.0 - self.join_alphas[idx]
        new_alpha = self.join_alphas[idx] + j_diff * dt * self.config.join_effect_fade_speed
        self.join_alphas[idx] = max(0.0, min(1.0, new_alpha))

    def _draw_neon_line(self, overlay: np.ndarray,
                        pt1: Tuple[int, int], pt2: Tuple[int, int],
                        color: Tuple[int, int, int]):
        glow_passes = [
            (40, 0.06),
            (28, 0.12),
            (18, 0.20),
            (10, 0.40),
            (5,  0.75),
            (2,  1.00),
        ]
        for thickness, alpha_mult in glow_passes:
            layer_color = tuple(int(c * alpha_mult) for c in color)
            cv2.line(overlay, pt1, pt2, layer_color, thickness, cv2.LINE_AA)

    def _draw_join_effect(self, overlay: np.ndarray, center: Tuple[int, int], color: Tuple[int, int, int], alpha: float):
        intensity = self.config.join_effect_intensity * alpha
        base_size = self.config.join_effect_max_size

        pulse = math.sin(self.time * 20.0) * 0.1 + 1.0
        size = int(base_size * pulse * alpha)

        if size <= 0:
            return

        passes = [
            (size, 0.10, color),
            (int(size * 0.65), 0.35, color),
            (int(size * 0.35), 0.70, color),
            (int(size * 0.15) + 1, 1.0, (255, 255, 255))
        ]

        for radius, a_mult, c in passes:
            if radius <= 0:
                continue
            effective_a = min(1.0, a_mult * intensity)
            layer_color = tuple(int(ch * effective_a) for ch in c)
            cv2.circle(overlay, center, radius, layer_color, -1, cv2.LINE_AA)

        star_len = int(size * 1.8)
        if star_len > 0:
            star_color = tuple(int(ch * 0.5 * intensity) for ch in color)
            cv2.line(overlay, (center[0] - star_len, center[1]), (center[0] + star_len, center[1]), star_color, 2, cv2.LINE_AA)
            cv2.line(overlay, (center[0] - int(star_len*0.5), center[1]), (center[0] + int(star_len*0.5), center[1]), (255,255,255), 1, cv2.LINE_AA)
            cv2.line(overlay, (center[0], center[1] - star_len), (center[0], center[1] + star_len), star_color, 2, cv2.LINE_AA)
            cv2.line(overlay, (center[0], center[1] - int(star_len*0.5)), (center[0], center[1] + int(star_len*0.5)), (255,255,255), 1, cv2.LINE_AA)

    def draw(self, frame: np.ndarray) -> np.ndarray:
        if self.beam_alpha <= 0.01:
            return frame
        if self.hand1_landmarks is None or self.hand2_landmarks is None:
            return frame

        h, w = frame.shape[:2]

        overlay = np.zeros((h, w, 3), dtype=np.uint8)

        join_overlay = np.zeros((h, w, 3), dtype=np.uint8)
        has_join_effect = False

        fingertip_indices = [4, 8, 12, 16, 20]
        hand1 = self.hand1_landmarks
        hand2 = self.hand2_landmarks

        for idx in fingertip_indices:
            if idx < len(hand1) and idx < len(hand2):
                pt1 = (int(hand1[idx][0]), int(hand1[idx][1]))
                pt2 = (int(hand2[idx][0]), int(hand2[idx][1]))
                color = self.finger_colors.get(idx, self.config.colors['beam_core'])

                self._draw_neon_line(overlay, pt1, pt2, color)

                join_alpha = self.join_alphas.get(idx, 0.0)
                if join_alpha > 0.01:
                    has_join_effect = True
                    mx = int((pt1[0] + pt2[0]) / 2)
                    my = int((pt1[1] + pt2[1]) / 2)
                    self._draw_join_effect(join_overlay, (mx, my), color, join_alpha)

        effective_alpha = self.config.beam_blend_alpha * self.beam_alpha
        cv2.addWeighted(overlay, effective_alpha, frame, 1.0, 0, dst=frame)

        if has_join_effect:
            cv2.add(frame, join_overlay, dst=frame)

        return frame


class MagicShieldEffect:
    def __init__(self, config: Config):
        self.config = config
        self.time = 0.0
        self.current_alpha = 0.0
        self.fade_speed = 8.0
        self.last_center = None

    def update(self, dt: float, landmarks_list):
        self.time += dt

        target_alpha = 0.0

        if landmarks_list and len(landmarks_list) == 1:
            landmarks = landmarks_list[0]

            wrist = (landmarks[0][0], landmarks[0][1])
            is_open = True
            for tip_idx, pip_idx in zip([8, 12, 16, 20], [6, 10, 14, 18]):
                tip = (landmarks[tip_idx][0], landmarks[tip_idx][1])
                pip = (landmarks[pip_idx][0], landmarks[pip_idx][1])
                dist_tip = math.hypot(tip[0] - wrist[0], tip[1] - wrist[1])
                dist_pip = math.hypot(pip[0] - wrist[0], pip[1] - wrist[1])
                if dist_tip < dist_pip:
                    is_open = False
                    break

            if is_open:
                target_alpha = 1.0
                palm_indices = [0, 5, 9, 13, 17]
                cx = int(sum(landmarks[i][0] for i in palm_indices) / len(palm_indices))
                cy = int(sum(landmarks[i][1] for i in palm_indices) / len(palm_indices))
                self.last_center = (cx, cy)

        alpha_diff = target_alpha - self.current_alpha
        self.current_alpha += alpha_diff * dt * self.fade_speed
        self.current_alpha = max(0.0, min(1.0, self.current_alpha))

    def draw(self, frame: np.ndarray) -> np.ndarray:
        if not self.config.enable_shield or self.current_alpha <= 0.01:
            return frame
        if self.last_center is None:
            return frame

        h, w = frame.shape[:2]
        shield_overlay = np.zeros((h, w, 3), dtype=np.uint8)

        flicker = 1.0 + math.sin(self.time * 30.0) * 0.05
        intensity = self.config.shield_glow_intensity * self.current_alpha * flicker

        pulse = math.sin(self.time * 5.0) * 0.02 + 1.0
        base_radius = int(self.config.shield_radius * pulse)

        color = self.config.shield_color

        angle_outer = self.time * self.config.shield_rotation_speed
        angle_inner = -self.time * self.config.shield_rotation_speed * 1.5

        self._draw_magic_circle(shield_overlay, self.last_center, base_radius, angle_outer, angle_inner, color, intensity)

        cv2.add(frame, shield_overlay, dst=frame)
        return frame

    def _draw_magic_circle(self, overlay: np.ndarray, center, radius, angle_outer, angle_inner, color, intensity):
        thick_passes = [
            (24, 0.05),
            (16, 0.15),
            (8,  0.40),
            (3,  0.80),
            (1,  1.0)
        ]

        cx, cy = center

        for thickness, alpha in thick_passes:
            layer_alpha = alpha * intensity
            if layer_alpha <= 0: continue

            if thickness <= 3:
                r_c = min(255, color[0] + 100)
                g_c = min(255, color[1] + 100)
                b_c = min(255, color[2] + 100)
                c = (r_c, g_c, b_c)
            else:
                c = color

            layer_color = tuple(int(ch * layer_alpha) for ch in c)

            cv2.circle(overlay, center, radius, layer_color, thickness, cv2.LINE_AA)
            cv2.circle(overlay, center, max(1, radius - 15), layer_color, max(1, thickness - 1), cv2.LINE_AA)

            if radius > 15:
                pts_oct = []
                for i in range(8):
                    theta = angle_outer + i * (math.pi / 4)
                    x = int(cx + (radius - 15) * math.cos(theta))
                    y = int(cy + (radius - 15) * math.sin(theta))
                    pts_oct.append((x, y))
                for i in range(8):
                    cv2.line(overlay, pts_oct[i], pts_oct[(i + 1) % 8], layer_color, max(1, thickness-1), cv2.LINE_AA)

            inner_r = max(5, radius - 45)
            pts_sq = []
            for i in range(4):
                theta = angle_inner + i * (math.pi / 2)
                x = int(cx + inner_r * math.cos(theta))
                y = int(cy + inner_r * math.sin(theta))
                pts_sq.append((x, y))
            for i in range(4):
                cv2.line(overlay, pts_sq[i], pts_sq[(i + 1) % 4], layer_color, thickness, cv2.LINE_AA)

            for i in range(12):
                theta = angle_outer + i * (math.pi / 6)
                x1 = int(cx + inner_r * math.cos(theta))
                y1 = int(cy + inner_r * math.sin(theta))
                x2 = int(cx + max(1, radius - 15) * math.cos(theta))
                y2 = int(cy + max(1, radius - 15) * math.sin(theta))
                cv2.line(overlay, (x1,y1), (x2,y2), layer_color, max(1, thickness-1), cv2.LINE_AA)

            core_r = int(25 * (1.0 + 0.1 * math.sin(self.time * 10.0)))
            if thickness > 3:
                cv2.circle(overlay, center, core_r, layer_color, -1, cv2.LINE_AA)
            elif thickness == 1:
                cv2.circle(overlay, center, 8, layer_color, -1, cv2.LINE_AA)

            arc_radius = int(radius + 20)
            axes = (arc_radius, arc_radius)
            for i in range(4):
                theta_mid = angle_inner * 1.5 + i * (math.pi / 2)
                start_rad = theta_mid - 0.2
                end_rad = theta_mid + 0.2
                cv2.ellipse(overlay, center, axes, 0, math.degrees(start_rad), math.degrees(end_rad), layer_color, thickness, cv2.LINE_AA)


def arc(cx, cy, rx, ry, start, end):
    steps = 32
    points = []
    for i in range(steps + 1):
        angle = math.radians(start + (end - start) * i / steps)
        points.append((cx + rx * math.cos(angle), cy + ry * math.sin(angle)))
    return points


LETTERS = {
    'A': [[(0, 1), (0.4, 0), (0.8, 1)], [(0.14, 0.65), (0.66, 0.65)]],
    'B': [[(0, 0), (0, 1)],
          [(0, 0)] + arc(0.33, 0.24, 0.25, 0.24, -90, 90) + [(0, 0.48)],
          [(0, 0.48)] + arc(0.36, 0.74, 0.28, 0.26, -90, 90) + [(0, 1)]],
    'C': [arc(0.42, 0.5, 0.42, 0.5, -50, -310)],
    'D': [[(0, 0), (0, 1)], [(0, 0)] + arc(0.25, 0.5, 0.45, 0.5, -90, 90) + [(0, 1)]],
    'E': [[(0.6, 0), (0, 0), (0, 1), (0.6, 1)], [(0, 0.5), (0.5, 0.5)]],
    'F': [[(0.6, 0), (0, 0), (0, 1)], [(0, 0.48), (0.5, 0.48)]],
    'G': [arc(0.42, 0.5, 0.42, 0.5, -50, -360) + [(0.84, 0.55), (0.48, 0.55)]],
    'H': [[(0, 0), (0, 1)], [(0.7, 0), (0.7, 1)], [(0, 0.5), (0.7, 0.5)]],
    'I': [[(0, 0), (0, 1)]],
    'J': [[(0.5, 0)] + arc(0.25, 0.75, 0.25, 0.25, 0, 170)],
    'K': [[(0, 0), (0, 1)], [(0.62, 0), (0, 0.58)], [(0.2, 0.4), (0.66, 1)]],
    'L': [[(0, 0), (0, 1), (0.58, 1)]],
    'M': [[(0, 1), (0, 0), (0.42, 0.7), (0.84, 0), (0.84, 1)]],
    'N': [[(0, 1), (0, 0), (0.7, 1), (0.7, 0)]],
    'O': [arc(0.45, 0.5, 0.45, 0.5, -90, 270)],
    'P': [[(0, 0), (0, 1)], [(0, 0)] + arc(0.33, 0.27, 0.28, 0.27, -90, 90) + [(0, 0.54)]],
    'Q': [arc(0.45, 0.5, 0.45, 0.5, -90, 270), [(0.55, 0.7), (0.88, 1.03)]],
    'R': [[(0, 0), (0, 1)],
          [(0, 0)] + arc(0.33, 0.26, 0.28, 0.26, -90, 90) + [(0, 0.52)],
          [(0.28, 0.52), (0.64, 1)]],
    'S': [arc(0.32, 0.25, 0.28, 0.25, -30, -270) + arc(0.32, 0.75, 0.32, 0.25, -90, 150)],
    'T': [[(0, 0), (0.76, 0)], [(0.38, 0), (0.38, 1)]],
    'U': [[(0, 0)] + arc(0.35, 0.65, 0.35, 0.35, 180, 0) + [(0.7, 0)]],
    'V': [[(0, 0), (0.4, 1), (0.8, 0)]],
    'W': [[(0, 0), (0.27, 1), (0.54, 0.2), (0.81, 1), (1.08, 0)]],
    'X': [[(0, 0), (0.7, 1)], [(0.7, 0), (0, 1)]],
    'Y': [[(0, 0), (0.37, 0.48), (0.74, 0)], [(0.37, 0.48), (0.37, 1)]],
    'Z': [[(0, 0), (0.7, 0), (0, 1), (0.7, 1)]],
}

NUMBERS = {
    '0': [arc(0.35, 0.5, 0.35, 0.5, -90, 270)],
    '1': [[(0, 0.2), (0.25, 0), (0.25, 1)]],
    '2': [arc(0.32, 0.3, 0.3, 0.3, -170, 30) + [(0, 1), (0.64, 1)]],
    '3': [arc(0.28, 0.25, 0.28, 0.25, -150, 90) + arc(0.28, 0.74, 0.32, 0.26, -90, 150)],
    '4': [[(0.5, 1), (0.5, 0), (0, 0.7), (0.7, 0.7)]],
    '5': [[(0.55, 0), (0.08, 0), (0.04, 0.45)] + arc(0.28, 0.68, 0.32, 0.32, -130, 145)],
    '6': [[(0.5, 0), (0.12, 0.45)] + arc(0.32, 0.7, 0.32, 0.3, -160, 200)],
    '7': [[(0, 0), (0.64, 0), (0.22, 1)]],
    '8': [arc(0.32, 0.25, 0.27, 0.25, 90, 450), arc(0.32, 0.75, 0.32, 0.25, -90, 270)],
    '9': [arc(0.32, 0.3, 0.32, 0.3, 0, 360) + [(0.55, 1)]],
}

OTHER_WAYS = [
    ('A', [arc(0.35, 0.35, 0.35, 0.35, 180, 360) + [(0.7, 1)], [(0, 0.35), (0, 1)], [(0, 0.6), (0.7, 0.6)]]),
    ('B', [[(0, 0), (0, 1)], [(0, 0)] + arc(0.3, 0.22, 0.2, 0.22, -90, 90) + [(0.1, 0.44)], [(0.1, 0.44)] + arc(0.4, 0.72, 0.35, 0.28, -90, 90) + [(0, 1)]]),
    ('D', [[(0.15, 0), (0.15, 1)], [(0, 0.03)] + arc(0.3, 0.5, 0.5, 0.5, -90, 90) + [(0, 0.97)]]),
    ('E', [arc(0.4, 0.25, 0.35, 0.25, -40, -270) + arc(0.4, 0.75, 0.4, 0.25, -90, -320)]),
    ('F', [[(0, 0), (0.7, 0)], [(0.1, 0), (0.1, 1)], [(0.1, 0.4), (0.5, 0.4)]]),
    ('G', [arc(0.4, 0.5, 0.4, 0.5, -60, -350) + [(0.8, 0.5)], [(0.45, 0.6), (0.95, 0.6)]]),
    ('H', [[(0, 0), (0, 1)], [(0.5, 0), (0.5, 1)], [(0, 0.5), (0.5, 0.5)]]),
    ('K', [[(0, 0), (0, 1)], [(0.6, 0.1), (0, 0.6), (0.65, 1)]]),
    ('N', [[(0, 0), (0, 1)], [(0, 0.05), (0.6, 0.95)], [(0.6, 0), (0.6, 1)]]),
    ('P', [[(0.1, 0), (0.1, 1)], [(0, 0.05)] + arc(0.35, 0.22, 0.3, 0.22, -90, 90) + [(0.1, 0.44)]]),
    ('R', [[(0, 0), (0, 1)], [(0, 0)] + arc(0.33, 0.22, 0.28, 0.22, -90, 90) + [(0, 0.45), (0.7, 1)]]),
    ('S', [[(0.6, 0.05)] + arc(0.3, 0.22, 0.25, 0.22, -90, -230) + arc(0.3, 0.75, 0.3, 0.25, -50, 110) + [(0, 0.95)]]),
    ('C', [arc(0.45, 0.5, 0.45, 0.5, -75, -285)]),
    ('U', [[(0, 0)] + arc(0.3, 0.7, 0.3, 0.3, 180, 0) + [(0.6, 0)], [(0.6, 0), (0.7, 1)]]),
    ('V', [[(0, 0), (0.25, 1), (0.6, 0)]]),
    ('W', [[(0, 0), (0.25, 1), (0.5, 0), (0.75, 1), (1, 0)]]),
    ('W', [[(0, 0), (0.25, 1), (0.5, 0.5), (0.75, 1), (1, 0)]]),
    ('M', [[(0, 1), (0.05, 0), (0.45, 1), (0.85, 0), (0.9, 1)]]),
    ('M', [[(0, 1), (0, 0), (0.45, 0.4), (0.9, 0), (0.9, 1)]]),
    ('Y', [[(0, 0), (0.35, 0.35), (0.7, 0)], [(0.35, 0.35), (0.35, 1)]]),
    ('1', [[(0, 0.3), (0.4, 0), (0.4, 1)]]),
    ('2', [[(0, 0.15)] + arc(0.3, 0.2, 0.25, 0.2, -130, 40) + [(0, 1), (0.8, 0.95)]]),
    ('3', [[(0, 0), (0.55, 0), (0.25, 0.4)] + arc(0.28, 0.7, 0.32, 0.3, -90, 150)]),
    ('4', [[(0.4, 0), (0, 0.6), (0.7, 0.6)], [(0.45, 0.3), (0.45, 1)]]),
    ('6', [[(0.35, 0)] + arc(0.4, 0.6, 0.4, 0.4, 200, 90) + arc(0.35, 0.75, 0.3, 0.22, 90, -180)]),
    ('8', [[(0.6, 0.1)] + arc(0.3, 0.2, 0.25, 0.2, -60, -230) + [(0.55, 0.65)] + arc(0.3, 0.8, 0.28, 0.2, 0, 180) + [(0.6, 0.1)]]),
    ('9', [arc(0.25, 0.25, 0.25, 0.25, 0, 360) + [(0.5, 0.6), (0.4, 1)]]),
    ('5', [[(0.6, 0), (0.05, 0)], [(0.05, 0), (0.05, 0.4)] + arc(0.25, 0.68, 0.35, 0.3, -110, 140)]),
    ('I', [[(0, 0), (0.5, 0)], [(0.25, 0), (0.25, 1)], [(0, 1), (0.5, 1)]]),
    ('J', [[(0.1, 0), (0.8, 0)], [(0.5, 0)] + arc(0.25, 0.75, 0.25, 0.25, 0, 170)]),
    ('G', [arc(0.42, 0.5, 0.42, 0.5, -50, -320) + [(0.75, 0.55), (0.4, 0.55)], [(0.75, 0.55), (0.75, 1)]]),
    ('M', [[(0, 1), (0.15, 0), (0.45, 0.7), (0.75, 0), (0.9, 1)]]),
    ('Y', [[(0, 0), (0.35, 0.5)], [(0.7, 0), (0.1, 1)]]),
    ('U', [[(0, 0)] + arc(0.33, 0.65, 0.33, 0.35, 180, 0) + [(0.66, 0), (0.66, 1)]]),
    ('W', [[(0, 0)] + arc(0.25, 0.75, 0.25, 0.25, 180, 0) + [(0.5, 0.2)] + arc(0.75, 0.75, 0.25, 0.25, 180, 0) + [(1, 0)]]),
    ('Z', [[(0, 0), (0.7, 0), (0, 1), (0.7, 1)], [(0.15, 0.5), (0.55, 0.5)]]),
    ('Q', [arc(0.45, 0.45, 0.45, 0.45, -90, 270), [(0.4, 0.6), (0.95, 1.05)]]),
    ('1', [[(0, 0), (0, 1)]]),
    ('1', [[(0, 0.2), (0.25, 0), (0.25, 1)], [(0, 1), (0.5, 1)]]),
    ('4', [[(0.05, 0), (0, 0.5), (0.65, 0.5)], [(0.6, 0), (0.6, 1)]]),
    ('7', [[(0, 0), (0.64, 0), (0.22, 1)], [(0.15, 0.5), (0.6, 0.5)]]),
    ('9', [arc(0.3, 0.25, 0.3, 0.25, 0, 360) + [(0.6, 1)]]),
]


class LetterReader:
    def __init__(self):
        self.letters = [(name, self.get_shape(lines)) for name, lines in LETTERS.items()]
        self.numbers = [(name, self.get_shape(lines)) for name, lines in NUMBERS.items()]
        for name, lines in OTHER_WAYS:
            group = self.numbers if name.isdigit() else self.letters
            group.append((name, self.get_shape(lines)))

    def get_shape(self, lines, turn=0.0, count=32):
        pieces = []
        for line in lines:
            line = np.array(line, dtype=float)
            pieces.append((line[:-1], line[1:]))
        starts = np.concatenate([piece[0] for piece in pieces])
        ends = np.concatenate([piece[1] for piece in pieces])

        if turn:
            c, s = math.cos(turn), math.sin(turn)
            matrix = np.array([[c, s], [-s, c]])
            starts, ends = starts @ matrix, ends @ matrix

        both = np.concatenate([starts, ends])
        low = both.min(axis=0)
        size = np.maximum(both.max(axis=0) - low, 0.001)
        scale = np.maximum(size, size.max() * 0.45)
        middle = low + size / 2
        starts = (starts - middle) / scale
        ends = (ends - middle) / scale

        steps = ends - starts
        lengths = np.hypot(steps[:, 0], steps[:, 1])
        total = np.cumsum(lengths)
        places = (np.arange(count) + 0.5) * total[-1] / count
        index = np.minimum(np.searchsorted(total, places), len(lengths) - 1)
        part = 1 - (total[index] - places) / np.maximum(lengths[index], 1e-9)
        points = starts[index] + steps[index] * part[:, None]

        angle = 2 * np.arctan2(steps[index, 1], steps[index, 0])
        slope = 0.18 * np.stack([np.cos(angle), np.sin(angle)], axis=1)
        weight = np.ones((count, 1))
        return np.concatenate([weight, points, slope], axis=1).astype(np.float32)

    def compare(self, a, b):
        return cv2.EMD(a, b, cv2.DIST_L2)[0]

    def read(self, lines, numbers=False):
        group = self.numbers if numbers else self.letters
        shapes = [self.get_shape(lines, turn) for turn in (-0.2, 0.0, 0.2)]
        best_name, best_score = None, 999.0
        for name, shape in group:
            for i, mine in enumerate(shapes):
                score = self.compare(mine, shape) + (0.0 if i == 1 else 0.01)
                if score < best_score:
                    best_name, best_score = name, score
        return best_name, best_score


class AirWriter:
    def __init__(self, config: Config):
        self.config = config
        self.colors = [
            (255, 255, 0),
            (255, 0, 255),
            (0, 255, 255),
            (0, 255, 0),
            (0, 80, 255),
            (255, 255, 255),
        ]
        self.color_index = 0
        self.strokes = []
        self.drawing = False
        self.lost_frames = 0
        self.pen_pos = None
        self.space_mode = False
        self.pen_down = False
        self.reader = LetterReader()
        self.numbers = False
        self.last_write = 0.0
        self.glow = None
        self.core = None

    def is_writing_pose(self, landmarks):
        wrist = landmarks[0]
        index_tip = math.dist(landmarks[8], wrist)
        index_joint = math.dist(landmarks[6], wrist)
        middle_tip = math.dist(landmarks[12], wrist)
        needed = 1.1 if self.drawing else 1.25
        return index_tip > index_joint and index_tip > middle_tip * needed

    def pick_hand(self, landmarks_list):
        hands = landmarks_list or []
        if not self.space_mode:
            hands = [hand for hand in hands if self.is_writing_pose(hand)] or hands
        if not hands:
            return None
        if self.pen_pos is None:
            return hands[0]
        return min(hands, key=lambda hand: math.dist(hand[8], self.pen_pos))

    def move_pen(self, tip):
        if self.pen_pos is None:
            self.pen_pos = tip
            return
        distance = math.dist(tip, self.pen_pos)
        if distance > self.config.pen_max_jump:
            self.lift_pen()
            self.pen_pos = tip
            return
        k = min(0.9, 0.2 + distance / self.config.pen_steadiness)
        x = self.pen_pos[0] + (tip[0] - self.pen_pos[0]) * k
        y = self.pen_pos[1] + (tip[1] - self.pen_pos[1]) * k
        self.pen_pos = (x, y)

    def update(self, landmarks_list):
        if not self.config.enable_writing:
            self.lift_pen()
            self.pen_pos = None
            return

        hand = self.pick_hand(landmarks_list)
        if hand is None:
            self.lost_frames += 1
            if self.lost_frames >= self.config.pen_lift_frames:
                self.lift_pen()
                self.pen_pos = None
            return

        self.move_pen(hand[8])

        if self.space_mode:
            writing = self.pen_down
        else:
            writing = self.is_writing_pose(hand)

        if not writing:
            self.lost_frames += 1
            if self.space_mode or self.lost_frames >= self.config.pen_lift_frames:
                self.lift_pen()
            return

        self.lost_frames = 0
        self.add_point()

    def add_point(self):
        self.last_write = time.time()
        point = (int(self.pen_pos[0]), int(self.pen_pos[1]))
        color = self.colors[self.color_index]

        if not self.drawing:
            self.drawing = True
            self.strokes.append({"color": color, "points": [point], "checked": False, "locked": False})
            if self.space_mode and self.core is not None:
                self.draw_segment(point, point, color)
            return

        points = self.strokes[-1]["points"]
        if math.dist(point, points[-1]) >= 2:
            points.append(point)
            if self.core is not None:
                self.draw_segment(points[-2], points[-1], color)

    def lift_pen(self):
        if self.drawing and not self.space_mode and len(self.strokes[-1]["points"]) < 3:
            self.strokes.pop()
            self.redraw()
        self.drawing = False

    def press_space(self):
        self.lift_pen()
        self.space_mode = True
        self.pen_down = not self.pen_down

    def use_gesture(self):
        self.lift_pen()
        self.space_mode = False
        self.pen_down = False

    def draw_segment(self, pt1, pt2, color, size=None):
        size = size or self.config.pen_thickness
        glow_color = tuple(int(c * 0.35) for c in color)
        cv2.line(self.glow, pt1, pt2, glow_color, size * 3, cv2.LINE_AA)
        cv2.line(self.core, pt1, pt2, color, size, cv2.LINE_AA)

    def redraw(self):
        if self.core is None:
            return
        self.glow[:] = 0
        self.core[:] = 0
        for item in self.strokes:
            size = self.config.letter_thickness if "raw" in item else self.config.pen_thickness
            for points in item.get("lines") or [item["points"]]:
                if len(points) == 1:
                    self.draw_segment(points[0], points[0], item["color"], size)
                for i in range(1, len(points)):
                    self.draw_segment(points[i - 1], points[i], item["color"], size)

    def get_raw(self, item):
        return item.get("raw") or [item]

    def get_box(self, items):
        points = [p for item in items for raw in self.get_raw(item) for p in raw["points"]]
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        return min(xs), min(ys), max(xs), max(ys)

    def is_old(self, item):
        return "raw" in item or item["checked"]

    def same_letter(self, a, b):
        if self.is_old(a) and self.is_old(b):
            return False
        ax1, ay1, ax2, ay2 = self.get_box([a])
        bx1, by1, bx2, by2 = self.get_box([b])
        size = max(ax2 - ax1, ay2 - ay1, bx2 - bx1, by2 - by1, 1)
        if max(ay1, by1) - min(ay2, by2) > size * 0.25:
            return False
        overlap = min(ax2, bx2) - max(ax1, bx1)
        if overlap > max(min(ax2 - ax1, bx2 - bx1), 1) * 0.4:
            return True
        a_points = np.array([p for raw in self.get_raw(a) for p in raw["points"]], dtype=float)
        b_points = np.array([p for raw in self.get_raw(b) for p in raw["points"]], dtype=float)
        gaps = np.hypot(a_points[:, None, 0] - b_points[None, :, 0],
                        a_points[:, None, 1] - b_points[None, :, 1])
        return gaps.min() < size * 0.15

    def make_groups(self):
        groups = []
        for item in self.strokes:
            if item.get("locked"):
                continue
            near = [g for g in groups if any(self.same_letter(item, other) for other in g)]
            groups = [g for g in groups if g not in near]
            groups.append([other for g in near for other in g] + [item])
        return [g for g in groups if any(not self.is_old(item) for item in g)]

    def fix_letters(self):
        if not self.config.enable_fix or self.drawing:
            return
        if all(self.is_old(item) for item in self.strokes):
            return
        if time.time() - self.last_write < self.config.fix_delay:
            return
        for group in sorted(self.make_groups(), key=lambda g: self.get_box(g)[0]):
            self.fix_group(group)
        self.redraw()

    def fix_group(self, group):
        raw = [stroke for item in group for stroke in self.get_raw(item)]
        for stroke in raw:
            stroke["checked"] = True

        box = self.get_box(raw)
        if max(box[2] - box[0], box[3] - box[1]) < 30:
            return

        name, score = self.reader.read([stroke["points"] for stroke in raw], self.numbers)
        if score > self.config.fix_max_score:
            print("[VFX] Could not read that letter")
            return

        self.strokes = [item for item in self.strokes if not any(item is old for old in group)]
        self.strokes.append(self.make_letter(name, raw, box))
        print(f"[VFX] Fixed letter: {name}")

    def make_letter(self, name, raw, box):
        shape = NUMBERS[name] if self.numbers else LETTERS[name]
        middle_x = (box[0] + box[2]) / 2
        middle_y = (box[1] + box[3]) / 2
        raw_height = max(box[3] - box[1], 30)
        height = raw_height * self.config.letter_size
        top = middle_y - height / 2

        row = []
        for item in self.strokes:
            if "raw" in item:
                x, y, w, h = item["place"]
                if abs(y + h / 2 - middle_y) < raw_height * 0.6 and 0.5 < height / h < 1.8:
                    row.append(item)
        if row:
            nearest = min(row, key=lambda item: abs(item["place"][0] - middle_x))
            top, height = nearest["place"][1], nearest["place"][3]

        width = max(p[0] for line in shape for p in line) * height
        left = middle_x - width / 2

        before = [item for item in row if item["place"][0] + item["place"][2] / 2 < middle_x]
        if before:
            last = max(before, key=lambda item: item["place"][0])
            last_end = last["place"][0] + last["place"][2]
            ends = [end for end in (last_end, last["old_end"]) if end <= middle_x]
            gap = box[0] - max(ends, default=last_end)
            new_word = gap > raw_height * 0.8
            left = last_end + height * (0.8 if new_word else 0.25)

        self.move_raw(raw, middle_x, middle_y, left + width / 2, top + height / 2, height / raw_height)

        lines = [[(int(left + x * height), int(top + y * height)) for x, y in line] for line in shape]
        return {"color": raw[-1]["color"], "raw": raw, "lines": lines,
                "place": (left, top, width, height), "old_end": box[2]}

    def move_raw(self, raw, old_x, old_y, new_x, new_y, scale):
        for stroke in raw:
            stroke["points"] = [(int(new_x + (x - old_x) * scale), int(new_y + (y - old_y) * scale))
                                for x, y in stroke["points"]]

    def next_color(self):
        self.lift_pen()
        self.color_index = (self.color_index + 1) % len(self.colors)

    def undo(self):
        self.drawing = False
        if self.strokes:
            last = self.strokes.pop()
            if "raw" in last:
                for stroke in last["raw"]:
                    stroke["locked"] = True
                    self.strokes.append(stroke)
        self.redraw()

    def clear(self):
        self.drawing = False
        self.strokes = []
        self.redraw()

    def draw(self, frame):
        if self.core is None or self.core.shape != frame.shape:
            self.glow = np.zeros_like(frame)
            self.core = np.zeros_like(frame)
            self.redraw()

        cv2.add(frame, self.glow, dst=frame)
        cv2.add(frame, self.core, dst=frame)

        color = self.colors[self.color_index]
        if self.pen_pos is not None:
            center = (int(self.pen_pos[0]), int(self.pen_pos[1]))
            if self.drawing:
                cv2.circle(frame, center, self.config.pen_thickness + 3, (255, 255, 255), -1, cv2.LINE_AA)
            else:
                cv2.circle(frame, center, self.config.pen_thickness + 8, color, 2, cv2.LINE_AA)
        if self.config.enable_writing:
            cv2.circle(frame, (frame.shape[1] - 35, 35), 16, color, -1, cv2.LINE_AA)
        return frame


class HandVFXApp:
    def __init__(self):
        self.config = Config()
        self.hand_tracker = HandTracker(self.config)
        self.neon_renderer = NeonRenderer(self.config)
        self.beam_effect = BeamEffect(self.config)
        self.shield_effect = MagicShieldEffect(self.config)
        self.air_writer = AirWriter(self.config)
        self.last_time = time.time()
        self.frame_count = 0
        self.threads_button = (0, 0, 0, 0)

        print("[VFX] Opening webcam...")
        if sys.platform == "win32":
            backend = cv2.CAP_DSHOW
        elif sys.platform == "darwin":
            backend = cv2.CAP_AVFOUNDATION
        else:
            backend = cv2.CAP_ANY
        self.cap = cv2.VideoCapture(0, backend)
        if not self.cap.isOpened():
            print("[VFX] First backend failed, trying default backend...")
            self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            print("[VFX] ERROR: Could not open webcam on index 0, trying index 1...")
            self.cap = cv2.VideoCapture(1)

        if not self.cap.isOpened():
            print("[VFX] ERROR: No webcam found. Exiting.")
            self.cap = None
            return

        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        print("[VFX] Webcam opened successfully.")

        cv2.namedWindow("Hand VFX System", cv2.WINDOW_NORMAL)
        cv2.setMouseCallback("Hand VFX System", self.handle_mouse)
        print("[VFX] Window created.")

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        current_time = time.time()
        dt = current_time - self.last_time
        self.last_time = current_time

        self.neon_renderer.update(dt)

        landmarks_list = self.hand_tracker.detect_hands(frame)

        if landmarks_list:
            hand_colors = [
                self.config.colors['primary'],
                self.config.colors['secondary'],
            ]
            for hand_idx, landmarks in enumerate(landmarks_list):
                color = hand_colors[hand_idx % len(hand_colors)]
                self.neon_renderer.draw_hand_skeleton(frame, landmarks, color)
                self.neon_renderer.draw_hand_aura(frame, landmarks, color)

        if self.config.enable_beam:
            self.beam_effect.update(dt, landmarks_list)
            frame = self.beam_effect.draw(frame)

        self.shield_effect.update(dt, landmarks_list)
        frame = self.shield_effect.draw(frame)

        if self.config.cinematic_darkening > 0:
            tint = np.full_like(frame, (10, 5, 20), dtype=np.uint8)
            cv2.addWeighted(frame, 1.0 - self.config.cinematic_darkening,
                            tint, self.config.cinematic_darkening, 0, dst=frame)

        self.air_writer.update(landmarks_list)
        self.air_writer.fix_letters()
        frame = self.air_writer.draw(frame)

        if self.config.bloom_intensity > 0:
            bloom = cv2.GaussianBlur(frame, (21, 21), 0)
            cv2.addWeighted(frame, 1.0, bloom, self.config.bloom_intensity, 0, dst=frame)

        self.draw_info(frame)
        self.draw_threads_button(frame)
        return frame

    def draw_info(self, frame: np.ndarray):
        lines = [
            "Hand VFX  |  q: quit",
            f"Aura: {'ON' if self.config.enable_aura else 'OFF'} (a)  "
            f"Threads: {'ON' if self.config.enable_beam else 'OFF'} (b)  "
            f"Shield: {'ON' if self.config.enable_shield else 'OFF'} (s)",
            f"Write: {'ON' if self.config.enable_writing else 'OFF'} (w)  "
            "c: color  z: undo  x: clear",
            f"Pen: {self.get_pen_text()}  |  SPACE: pen down/up  m: finger mode",
            f"Auto-fix: {'ON' if self.config.enable_fix else 'OFF'} (f)  "
            f"Reading: {'NUMBERS' if self.air_writer.numbers else 'LETTERS'} (n)",
        ]
        y = 28
        for text in lines:
            cv2.putText(frame, text, (10, y),
                                               cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
            y += 24

    def get_pen_text(self):
        if not self.air_writer.space_mode:
            return "FINGER"
        return "DOWN" if self.air_writer.pen_down else "UP"

    def draw_threads_button(self, frame: np.ndarray):
        w = frame.shape[1]
        x1, y1, x2, y2 = w - 185, 65, w - 15, 105
        self.threads_button = (x1, y1, x2, y2)

        if self.config.enable_beam:
            text = "Threads: ON"
            color = (0, 150, 0)
        else:
            text = "Threads: OFF"
            color = (0, 0, 170)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 1)
        cv2.putText(frame, text, (x1 + 18, y1 + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    def toggle_threads(self):
        self.config.enable_beam = not self.config.enable_beam
        print(f"[VFX] Threads: {'ON' if self.config.enable_beam else 'OFF'}")

    def handle_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            x1, y1, x2, y2 = self.threads_button
            if x1 <= x <= x2 and y1 <= y <= y2:
                self.toggle_threads()

    def handle_key(self, key: int):
        if key == ord('a'):
            self.config.enable_aura = not self.config.enable_aura
            print(f"[VFX] Aura: {'ON' if self.config.enable_aura else 'OFF'}")
        elif key == ord('b'):
            self.toggle_threads()
        elif key == ord('s'):
            self.config.enable_shield = not self.config.enable_shield
            print(f"[VFX] Shield: {'ON' if self.config.enable_shield else 'OFF'}")
        elif key == ord('w'):
            self.config.enable_writing = not self.config.enable_writing
            print(f"[VFX] Writing: {'ON' if self.config.enable_writing else 'OFF'}")
        elif key == ord(' '):
            self.air_writer.press_space()
        elif key == ord('f'):
            self.config.enable_fix = not self.config.enable_fix
        elif key == ord('n'):
            self.air_writer.numbers = not self.air_writer.numbers
        elif key == ord('m'):
            self.air_writer.use_gesture()
        elif key == ord('c'):
            self.air_writer.next_color()
        elif key == ord('z'):
            self.air_writer.undo()
        elif key == ord('x'):
            self.air_writer.clear()

    def run(self):
        if self.cap is None:
            print("[VFX] Cannot run — no camera available.")
            return

        print("[VFX] Starting. Controls: q=quit  a=aura  b=threads  s=shield  w=write  space=pen down/up  m=finger mode  f=auto-fix  n=letters/numbers  c=color  z=undo  x=clear")

        ret, frame = self.cap.read()
        if not ret or frame is None:
            print("[VFX] ERROR: Could not read first frame.")
            self.cap.release()
            return
        print("[VFX] First frame received. Entering main loop.")

        try:
            while True:
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    print("[VFX] WARNING: Frame read failed, retrying...")
                    continue

                frame = cv2.flip(frame, 1)
                processed = self.process_frame(frame)

                cv2.imshow("Hand VFX System", processed)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("[VFX] Quit key pressed.")
                    break
                self.handle_key(key)

                self.frame_count += 1

        except KeyboardInterrupt:
            print("[VFX] Interrupted by user.")

        finally:
            self.cap.release()
            cv2.destroyAllWindows()
            print("[VFX] Application closed.")


def main():
    app = HandVFXApp()
    app.run()


if __name__ == "__main__":
    main()