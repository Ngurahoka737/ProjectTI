import argparse
import math
import os
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from ultralytics import YOLO


Point = Tuple[float, float]


@dataclass
class TrackState:
    points: Deque[Point]
    timestamps: Deque[float]
    zigzag_count: int = 0
    first_seen: float = 0.0
    last_alert_time: float = 0.0


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def center_of_box(x1: float, y1: float, x2: float, y2: float) -> Point:
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def distance(p1: Point, p2: Point) -> float:
    return float(math.hypot(p1[0] - p2[0], p1[1] - p2[1]))


def point_in_polygon(point: Point, polygon: List[Point]) -> bool:
    if len(polygon) < 3:
        return False

    x, y = point
    inside = False
    n = len(polygon)

    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]

        intersects = ((y1 > y) != (y2 > y)) and (
            x < (x2 - x1) * (y - y1) / ((y2 - y1) + 1e-9) + x1
        )
        if intersects:
            inside = not inside

    return inside


def angle_between(v1: Point, v2: Point) -> float:
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    n1 = math.hypot(v1[0], v1[1])
    n2 = math.hypot(v2[0], v2[1])
    if n1 == 0 or n2 == 0:
        return 0.0
    cos_theta = max(-1.0, min(1.0, dot / (n1 * n2)))
    return math.degrees(math.acos(cos_theta))


def compute_speed(points: Deque[Point], timestamps: Deque[float]) -> float:
    if len(points) < 2 or len(timestamps) < 2:
        return 0.0
    dist = distance(points[0], points[-1])
    dt = max(1e-6, timestamps[-1] - timestamps[0])
    return dist / dt


def detect_zigzag(points: Deque[Point], angle_threshold: float) -> bool:
    if len(points) < 4:
        return False

    p1, p2, p3 = points[-4], points[-3], points[-2]
    v1 = (p2[0] - p1[0], p2[1] - p1[1])
    v2 = (p3[0] - p2[0], p3[1] - p2[1])
    return angle_between(v1, v2) >= angle_threshold


def draw_zone(frame: np.ndarray, zone_points: List[Point]) -> None:
    if len(zone_points) < 3:
        return
    pts = np.array(zone_points, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(frame, [pts], isClosed=True, color=(255, 180, 0), thickness=2)
    cv2.putText(
        frame,
        "Restricted Zone",
        (int(zone_points[0][0]), int(zone_points[0][1] - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 180, 0),
        2,
        cv2.LINE_AA,
    )


def ensure_output_dir(path: str) -> None:
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)


def run_detection(config: dict) -> None:
    model_name = config.get("model", "yolov8n.pt")
    source = config.get("source", 0)

    thresholds = config.get("thresholds", {})
    suspicious_speed = float(thresholds.get("suspicious_speed_px_per_sec", 260.0))
    zigzag_angle = float(thresholds.get("zigzag_angle_deg", 65.0))
    zigzag_min_count = int(thresholds.get("zigzag_min_count", 3))
    loitering_seconds = float(thresholds.get("loitering_seconds", 12.0))
    stationary_radius = float(thresholds.get("stationary_radius_px", 55.0))
    alert_cooldown = float(thresholds.get("alert_cooldown_seconds", 4.0))

    zone_cfg = config.get("restricted_zone", {})
    zone_enabled = bool(zone_cfg.get("enabled", False))
    zone_points = [tuple(map(float, p)) for p in zone_cfg.get("points", [])]

    save_cfg = config.get("save", {})
    save_enabled = bool(save_cfg.get("enabled", True))
    output_path = save_cfg.get("output_path", "outputs/suspicious_output.mp4")

    display_cfg = config.get("display", {})
    show_window = bool(display_cfg.get("show_window", True))
    draw_paths = bool(display_cfg.get("draw_paths", True))

    model = YOLO(model_name)
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka sumber video: {source}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)

    writer: Optional[cv2.VideoWriter] = None
    if save_enabled:
        ensure_output_dir(output_path)
        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

    track_states: Dict[int, TrackState] = defaultdict(
        lambda: TrackState(points=deque(maxlen=20), timestamps=deque(maxlen=20))
    )

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        now = time.time()
        results = model.track(
            frame,
            persist=True,
            classes=[0],
            conf=0.35,
            tracker="bytetrack.yaml",
            verbose=False,
        )

        if zone_enabled:
            draw_zone(frame, zone_points)

        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            if boxes.id is not None:
                ids = boxes.id.int().cpu().tolist()
                xyxy = boxes.xyxy.cpu().tolist()
                confs = boxes.conf.cpu().tolist()

                for track_id, box, conf in zip(ids, xyxy, confs):
                    x1, y1, x2, y2 = box
                    cx, cy = center_of_box(x1, y1, x2, y2)

                    state = track_states[track_id]
                    if state.first_seen == 0.0:
                        state.first_seen = now

                    state.points.append((cx, cy))
                    state.timestamps.append(now)

                    speed = compute_speed(state.points, state.timestamps)
                    if detect_zigzag(state.points, zigzag_angle):
                        state.zigzag_count += 1

                    suspicious_reasons: List[str] = []
                    if speed > suspicious_speed:
                        suspicious_reasons.append(f"HighSpeed {speed:.1f}px/s")

                    if state.zigzag_count >= zigzag_min_count:
                        suspicious_reasons.append(f"ZigZag x{state.zigzag_count}")

                    if len(state.points) >= 2:
                        drift = distance(state.points[0], state.points[-1])
                        dwell_time = now - state.first_seen
                        if drift < stationary_radius and dwell_time >= loitering_seconds:
                            if (not zone_enabled) or point_in_polygon((cx, cy), zone_points):
                                suspicious_reasons.append(f"Loitering {dwell_time:.1f}s")

                    is_suspicious = len(suspicious_reasons) > 0
                    color = (0, 0, 255) if is_suspicious else (0, 220, 0)

                    cv2.rectangle(
                        frame,
                        (int(x1), int(y1)),
                        (int(x2), int(y2)),
                        color,
                        2,
                    )

                    label = f"ID {track_id} | {conf:.2f}"
                    if is_suspicious:
                        reason_text = " ; ".join(suspicious_reasons)
                        label = f"SUSPICIOUS | {reason_text}"

                        if now - state.last_alert_time >= alert_cooldown:
                            print(f"[ALERT] Track {track_id}: {reason_text}")
                            state.last_alert_time = now

                    cv2.putText(
                        frame,
                        label,
                        (int(x1), max(20, int(y1) - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        color,
                        2,
                        cv2.LINE_AA,
                    )

                    if draw_paths and len(state.points) > 1:
                        pts = np.array(state.points, dtype=np.int32).reshape((-1, 1, 2))
                        cv2.polylines(frame, [pts], False, color, 2)

        cv2.putText(
            frame,
            "Press q to exit",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        if writer is not None:
            writer.write(frame)

        if show_window:
            cv2.imshow("Suspicious Movement Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deteksi pergerakan mencurigakan menggunakan YOLO + tracking"
    )
    parser.add_argument("--config", type=str, default="config.yaml", help="Path config YAML")
    return parser.parse_args()


if __name__ == "__main__":
    if sys.version_info >= (3, 14):
        raise RuntimeError(
            "Python 3.14 terdeteksi. Gunakan Python 3.11/3.12 karena OpenCV/YOLO belum stabil untuk 3.14."
        )

    args = parse_args()
    cfg = load_config(args.config)
    run_detection(cfg)
