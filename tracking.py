import argparse
from dataclasses import dataclass, field
from itertools import permutations
from pathlib import Path
import mediapipe as mp
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile

import cv2
import numpy as np

from hand_gestures import GestureLatch,classify_gesture

ROOT = Path(__file__).resolve().parent
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
DEFAULT_MODEL = ROOT / "models" / "hand_landmarker.task"
MINT, VIOLET, WHITE, DARK = (185, 255, 65), (255, 160, 210), (245, 247, 250), (25, 20, 18)
CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)

class AppError(RuntimeError):
    pass

def ensure_model(path=DEFAULT_MODEL):
    path = Path(path).expanduser().resolve()
    if path.is_file():
        if not zipfile.is_zipfile(path):
            raise AppError(f"Invalid model bundle: {path}. Remove it and run again.")
        return path
    temp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading Google's pretrained Hand Landmark to {path} ...", flush=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".download",delete=False) as output:
             temp = Path(output.name)
             with urllib.request.urlopen(MODEL_URL, timeout=30) as response:
                 while chunk:= response.read(1024 * 1024):
                     output.write(chunk)
        if not zipfile.is_zipfile(temp):
            raise AppError("The downloaded model is not a valid MediaPipe task bundle")
        temp.replace(path)
        return path
    except(OSError, urllib.error.URLError) as exc:
        raise AppError(f"Could not download model:{exc}\n Download {MODEL_URL}\n"
                       f"Save it as {path}, or pass --model /path/to/hand_landmarker.task ") from exc
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def create_landmarker(model):
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model),
                                          delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    landmarker = ( mp.tasks.vision.HandLandmarker.create_from_options(options))
    return landmarker


def camera_help(index):
    return (f"Cannot read camera {index}. Close other camera apps and try --camera 1.\n")

@dataclass
class HandState:
    points: np.ndarray
    seen: float
    gesture: GestureLatch = field(default_factory=GestureLatch)

class HandTracks:
    def __init__(self):
        self.tracks = {}
        self.next_id = 0

    def update(self, points, now):
        self.tracks = {k: v for k, v in self.tracks.items() if now - v.seen < 0.3}
        keys = list(self.tracks)
        choices = keys + [None] * len(points)
        best, best_cost = [None] * len(points), float("inf")
        for assignment in permutations(range(len(choices)), len(points)):
            candidates = [choices[i] for i in assignment]
            cost = 0.0
            for p, key in zip(points, candidates):
                distance = 0.18 if key is None else np.linalg.norm(
                    p[[0, 5, 9, 17], :2].mean(axis=0) -
                    self.tracks[key].points[[0, 5, 9, 17], :2].mean(axis=0))
                cost += distance
            if cost < best_cost:
                best, best_cost = candidates, cost
        output = []
        for p, key in zip(points, best):
            if key is None:
                key = self.next_id
                self.next_id += 1
                self.tracks[key] = HandState(p.copy(), now)
            state = self.tracks[key]
            dt = max(now - state.seen, 1e-3)
            motion = float(np.linalg.norm(p[:, :2] - state.points[:, :2], axis=1).mean())
            tau = 0.025 if motion < 0.025 else 0.004
            alpha = 1 - np.exp(-dt / tau)
            state.points = state.points + alpha * (p - state.points)
            state.seen = now
            output.append(state)
        return output