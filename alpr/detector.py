from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .data import Box, clip_box, crop_box, iou


MAX_SIDE = 760
WINDOW = (64, 32)
HOG = cv2.HOGDescriptor(WINDOW, (16, 16), (8, 8), (8, 8), 9)


@dataclass(frozen=True)
class Candidate:
    box: Box
    margin: float


def normalize_image(gray: np.ndarray) -> tuple[np.ndarray, float]:
    scale = min(1.0, MAX_SIDE / max(gray.shape))
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return gray, scale


def kernel(w: int, h: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_RECT, (w, h))


def plate_boxes(gray: np.ndarray) -> list[Box]:
    h, w = gray.shape
    if min(h, w) < 12:
        return []
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    masks = []
    edges = cv2.Canny(smooth, 45, 140)
    masks.append(edges)
    masks.append(cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel(5, 3)))
    for level in (100, 145, 185, 220):
        _, bright = cv2.threshold(smooth, level, 255, cv2.THRESH_BINARY)
        bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, kernel(3, 3))
        masks.append(cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel(9, 5)))

    for width, height in ((13, 5), (29, 9)):
        dark_letters = cv2.morphologyEx(smooth, cv2.MORPH_BLACKHAT, kernel(width, height))
        gradient = cv2.convertScaleAbs(cv2.Sobel(dark_letters, cv2.CV_32F, 1, 0, ksize=3))
        gradient = cv2.morphologyEx(gradient, cv2.MORPH_CLOSE, kernel(width, height))
        gradient = cv2.GaussianBlur(gradient, (5, 3), 0)
        _, text = cv2.threshold(gradient, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        text = cv2.morphologyEx(text, cv2.MORPH_OPEN, kernel(5, 3))
        masks.append(text)
        masks.append(cv2.morphologyEx(text, cv2.MORPH_CLOSE, kernel(5, 2 * height + 1)))

    seen = set()
    boxes = []
    for index, mask in enumerate(masks):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            if not (20 <= bw <= .98 * w and 10 <= bh <= .63 * h and .55 <= bw / bh <= 8.5):
                continue
            if bw * bh > .30 * w * h or cv2.contourArea(contour) < .14 * bw * bh:
                continue
            # Các cụm ký tự thường nằm lọt trong khung biển số.
            padding_x, padding_y = ((.03, .08) if index < 6 else (.10, .15))
            px, py = max(1, round(bw * padding_x)), max(1, round(bh * padding_y))
            box = clip_box((x - px, y - py, x + bw + px, y + bh + py), gray.shape)
            key = tuple(round(coordinate / 4) for coordinate in box)
            if key not in seen:
                seen.add(key)
                boxes.append(box)
    return boxes


def features(gray: np.ndarray, box: Box) -> np.ndarray:
    crop = crop_box(gray, box)
    h, w = crop.shape
    small = cv2.resize(crop, WINDOW, interpolation=cv2.INTER_AREA)
    contrast = cv2.normalize(small, None, 0, 255, cv2.NORM_MINMAX)
    shape_and_light = np.array([np.log(w / h) * .45, np.log(w * h) * .04,
                                small.mean() / 255, small.std() / 128], dtype=np.float32)
    return np.concatenate((HOG.compute(contrast).reshape(-1), shape_and_light))


class Detector:
    def __init__(self, model_file: Path) -> None:
        if not model_file.is_file():
            raise ValueError(f'Thiếu mô hình định vị {model_file}. Chạy train_detector.py để huấn luyện.')
        with np.load(model_file, allow_pickle=False) as model:
            self.weights = model['weights']
            self.bias = model['bias'].item()

    def locate(self, image: np.ndarray, limit: int = 12) -> list[Candidate]:
        gray, scale = normalize_image(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        boxes = plate_boxes(gray)
        if not boxes:
            return []
        matrix = np.stack([features(gray, box) for box in boxes])
        scores = np.einsum('ij,j->i', matrix, self.weights) + self.bias
        selected = []
        for index in scores.argsort()[::-1]:
            box = clip_box(tuple(round(v / scale) for v in boxes[index]), image.shape)
            if all(iou(box, candidate.box) < .78 for candidate in selected):
                selected.append(Candidate(box, float(scores[index])))
                if len(selected) == limit:
                    break
        return selected
