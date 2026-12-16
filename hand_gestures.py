from dataclasses import dataclass
import numpy as np


def angle(a, b, c):
    u = a - b
    v = c - b
    cosine = np.dot(u, v) / (
        np.linalg.norm(u) * np.linalg.norm(v) + 1e-8
    )
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))

def front_facing_peace(image_points):
    p = np.asarray(image_points, dtype=float)
    if p.shape != (21, 2) or not np.isfinite(p).all():
        return False
    palm = p[9] - p[0]
    length = np.linalg.norm(palm)
    if length < 1e-6:
        return False
    width_ratio= np.linalg.norm(p[5] - p[17]) / length #Normalising to avoid distance frpm camera
    if not 0.45 < width_ratio < 1.8:
        return False
    axis = palm / length
    extended, tucked = [], []
    for mcp, pip, dip, tip in ((5, 6, 7, 8), (9, 10, 11, 12),
                               (13, 14, 15, 16), (17, 18, 19, 20)):
        axial_tip = np.dot(p[tip] - p[mcp], axis) / length
        axial_pip = np.dot(p[pip] - p[mcp], axis) / length
        chain = sum(np.linalg.norm(p[b] - p[a])
                    for a, b in ((mcp, pip), (pip, dip), (dip, tip)))
        straightness = np.linalg.norm(p[tip] - p[mcp]) / max(chain, 1e-6)
        extended.append(axial_tip > 0.65 and axial_pip > 0.2 and straightness > 0.8)
        folded_toward_wrist = axial_tip < -0.15 and axial_tip < axial_pip - 0.15
        tucked.append(axial_tip < 0.4 and
                      (straightness < 0.75 or angle(p[mcp], p[pip], p[tip]) < 125
                       or folded_toward_wrist))
    separation = np.linalg.norm(p[8] - p[12]) / length
    return bool(extended[0] and extended[1] and tucked[2] and tucked[3]
                and separation > 0.30)

def ok_shape(points):
    palm = points[9] - points[0]
    scale = np.linalg.norm(palm)
    if scale < 1e-6:
        return False
    axis = palm / scale
    index_chain = sum(np.linalg.norm(points[b] - points[a])
                      for a, b in ((5, 6), (6, 7), (7, 8)))
    index_ratio = np.linalg.norm(points[8] - points[5]) / max(index_chain, 1e-6)
    if index_ratio >= 0.9 or angle(points[5], points[6], points[8]) >= 165:
        return False
    for mcp, pip, dip, tip in ((9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
        chain = sum(np.linalg.norm(points[b] - points[a])
                    for a, b in ((mcp, pip), (pip, dip), (dip, tip)))
        reach = np.linalg.norm(points[tip] - points[mcp]) / max(chain, 1e-6)
        raised = np.dot(points[tip] - points[mcp], axis) / scale
        if reach < 0.6 or raised < 0.35 or angle(points[mcp], points[pip], points[tip]) < 110:
            return False
    return True

def visible_open_palm(image_points):
    p = np.asarray(image_points, dtype=float)
    if p.shape != (21, 2) or not np.isfinite(p).all():
        return False
    scale = np.linalg.norm(p[9] - p[0])
    if scale < 1e-6:
        return False
    for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
        reach = np.linalg.norm(p[tip] - p[0]) / max(np.linalg.norm(p[pip] - p[0]), 1e-6)
        if angle(p[mcp], p[pip], p[tip]) < 155 or reach < 1.12:
            return False
    return bool(angle(p[2], p[3], p[4]) > 140 and
                np.linalg.norm(p[4] - p[5]) / scale > 0.35 and
                np.linalg.norm(p[4] - p[8]) / scale > 0.5)


def is_ok_sign(world, image_points=None):
    world = np.asarray(world, dtype=float)
    if world.shape != (21, 3) or not np.isfinite(world).all():
        return False
    scale = np.linalg.norm(world[9] - world[0])
    gap = np.linalg.norm(world[4] - world[8]) / scale
    if gap < 0.35 and ok_shape(world):
        return True
    if image_points is None or gap > 1.0:
        return False
    image = np.asarray(image_points, dtype=float)
    if image.shape != (21, 2) or not np.isfinite(image).all():
        return False
    image_scale = np.linalg.norm(image[9] - image[0])
    if image_scale < 1e-6:
        return False
    loop = (image[[2, 3, 4, 8, 7, 6, 5]] - image[0]) / image_scale
    loop_area = abs(np.dot(loop[:, 0], np.roll(loop[:, 1], 1)) -                #Shoelace formula
                    np.dot(loop[:, 1], np.roll(loop[:, 0], 1))) / 2
    return bool(loop_area > 0.06 and
                np.linalg.norm(image[4] - image[8]) / image_scale < 0.25 and
                ok_shape(image))


def classify_gesture(points, image_points=None):
    p = np.asarray(points, dtype=float)
    if p.shape != (21, 3) or not np.isfinite(p).all():
        return None
    scale = np.linalg.norm(p[0] - p[9])
    if scale < 1e-6:
        return None
    extended, folded = [], []
    for mcp, pip, dip, tip in ((5, 6, 7, 8), (9, 10, 11, 12),
                               (13, 14, 15, 16), (17, 18, 19, 20)):
        bend = angle(p[mcp], p[pip], p[tip])
        reach = np.linalg.norm(p[tip] - p[0]) / max(
            np.linalg.norm(p[pip] - p[0]), 1e-6)
        extended.append(bend > 155 and reach > 1.12)
        folded.append(bend < 120 and reach < 1.10)

    thumb_straight = angle(p[2], p[3], p[4]) > 150
    thumb_spread = np.linalg.norm(p[4] - p[5]) / scale > 0.55
    thumb_tucked = np.linalg.norm(p[4] - p[9]) / scale < 0.85
    if is_ok_sign(p, image_points):
        return "OK sign"
    if all(extended) and thumb_straight and thumb_spread:
        return "Open palm"
    if image_points is not None and visible_open_palm(image_points):
        return "Open palm"
    thumb_out = thumb_straight and np.linalg.norm(p[4] - p[5]) / scale > 0.5
    if all(folded) and thumb_tucked and not thumb_out:
        return "Closed fist"
    separation = np.linalg.norm(p[8] - p[12]) / scale
    if extended[0] and extended[1] and folded[2] and folded[3] and separation > 0.35:
        return "Peace sign"
    if image_points is not None and front_facing_peace(image_points):
        return "Peace sign"
    return None



@dataclass
class GestureLatch:
    label: str | None = None
    candidate: str | None = None
    candidate_since: float = 0.0
    last_supported: float = 0.0
    confirm_seconds: float = 0.16
    release_seconds: float = 0.35

    def update(self, candidate, now):
        if candidate != self.candidate:
            self.candidate = candidate
            self.candidate_since = now
        if candidate is not None and candidate == self.label:
            self.last_supported = now
        if candidate is not None and now - self.candidate_since >= self.confirm_seconds:
            self.label = candidate
            self.last_supported = now
        if now - self.last_supported > self.release_seconds:
            self.label = None
        return self.label