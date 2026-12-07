from dataclasses import dataclass

import cv2
import numpy as np

from .data import Box, clip_box
from .detector import normalize_image


@dataclass(frozen=True)
class PerspectiveCandidate:
    points: np.ndarray
    box: Box
    ratio: float
    family: str
    quality: float


def ordered_corners(points: np.ndarray) -> np.ndarray:
    corners = np.asarray(points, dtype=np.float32).reshape(4, 2)
    corners = np.roll(corners, -int(corners.sum(axis=1).argmin()), axis=0)
    if cv2.contourArea(corners, oriented=True) < 0:
        corners = corners[[0, 3, 2, 1]]
    return corners


def shape_candidate(points: np.ndarray, family: str, area: float, scale: float,
                    image_shape: tuple) -> PerspectiveCandidate | None:
    corners = ordered_corners(points)
    top = corners[1] - corners[0]
    bottom = corners[2] - corners[3]
    widths = np.linalg.norm([top, bottom], axis=1)
    heights = np.linalg.norm([corners[3] - corners[0], corners[2] - corners[1]], axis=1)
    if min(widths) < 27 or min(heights) < 8:
        return None
    ratio = float(widths.sum() / heights.sum())
    slope = abs(float(np.degrees(np.arctan2(top[1] + bottom[1], top[0] + bottom[0]))))
    if not (2.45 <= ratio <= 6.5 and 6 <= slope <= 35 and min(top[0], bottom[0]) > 0):
        return None
    width_balance = float(min(widths) / max(widths))
    height_balance = float(min(heights) / max(heights))
    fill = area / max(1., cv2.contourArea(corners))
    if min(width_balance, height_balance) < .55 or fill < .62:
        return None
    original = corners / scale
    x, y, w, h = cv2.boundingRect(original)
    box = clip_box((x, y, x + w, y + h), image_shape)
    quality = width_balance + height_balance + min(fill, 1.)
    return PerspectiveCandidate(original, box, ratio, family, quality)


def contour_masks(gray: np.ndarray):
    enhanced = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(gray)
    for view in (gray, enhanced):
        for low, high in ((30, 90), (55, 150)):
            yield 'edges', cv2.Canny(view, low, high)
        for level in (155, 185, 210, 225):
            yield 'brightness', cv2.threshold(view, level, 255, cv2.THRESH_BINARY)[1]
        yield 'local', cv2.adaptiveThreshold(view, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                             cv2.THRESH_BINARY, 31, -4)


def locate_perspective(image: np.ndarray, limit: int = 96) -> list[PerspectiveCandidate]:
    gray, scale = normalize_image(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    height, width = gray.shape
    if min(height, width) < 32:
        return []
    candidates = {}
    for family, mask in contour_masks(gray):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            _, _, w, h = cv2.boundingRect(contour)
            if w < 27 or h < 8 or w * h > .18 * width * height:
                continue
            area = cv2.contourArea(contour)
            if area < 155:
                continue
            hull = cv2.convexHull(contour)
            for shape in (contour, hull):
                perimeter = cv2.arcLength(shape, True)
                for tolerance in (.012, .022, .034):
                    polygon = cv2.approxPolyDP(shape, tolerance * perimeter, True)
                    if len(polygon) != 4 or not cv2.isContourConvex(polygon):
                        continue
                    candidate = shape_candidate(polygon, family, area, scale, image.shape)
                    if candidate is None:
                        continue
                    key = (family, *np.rint(candidate.points.ravel()).astype(int))
                    if key not in candidates or candidate.quality > candidates[key].quality:
                        candidates[key] = candidate
    return sorted(candidates.values(), key=lambda item: item.quality, reverse=True)[:limit]


def rectify(image: np.ndarray, candidate: PerspectiveCandidate, scale: float = 1.) -> np.ndarray:
    corners = candidate.points
    center = corners.mean(axis=0)
    points = center + scale * (corners - center)
    height, width = 48, round(48 * candidate.ratio)
    target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    transform = cv2.getPerspectiveTransform(points, target)
    return cv2.warpPerspective(image, transform, (width, height), borderMode=cv2.BORDER_REPLICATE)
