import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .data import Box, crop_box, iou
from .detector import Detector
from .ocr import OCR


DEFAULT_CONFIDENCE = .67
STANDARD_FORMAT = re.compile(r'\d{2}[A-Z][A-Z0-9]?\d{4,5}')


@dataclass(frozen=True)
class Reading:
    box: Box
    text: str
    confidence: float


def plausible(text: str) -> bool:
    return (bool(re.fullmatch(r'\d{2}[A-Z0-9]{5,8}', text))
            and any(c.isalpha() for c in text) and sum(c.isdigit() for c in text) >= 4)


class Recognizer:
    def __init__(self, models: Path, confidence: float) -> None:
        self.detector = Detector(models / 'detector.npz')
        self.ocr = OCR(models / 'ocr.pt')
        self.confidence = confidence

    def recognize(self, image: np.ndarray, cropped: bool = False) -> list[Reading]:
        if cropped:
            h, w = image.shape[:2]
            text, score = self.ocr.read([image])[0]
            return [Reading((0, 0, w, h), text, score)] if text and score >= self.confidence else []

        candidates = [candidate for candidate in self.detector.locate(image, limit=12) if candidate.margin >= -.40]
        raw = self.ocr.read([crop_box(image, candidate.box) for candidate in candidates])
        accepted = []
        for candidate, (text, confidence) in zip(candidates, raw):
            if confidence >= self.confidence and plausible(text):
                format_bonus = .12 if STANDARD_FORMAT.fullmatch(text) else 0.0
                rank = confidence + .20 * np.clip(candidate.margin, -1.0, 2.0) + format_bonus
                accepted.append((rank, Reading(candidate.box, text, confidence)))
        selected = []
        for _, reading in sorted(accepted, key=lambda item: item[0], reverse=True):
            if all(iou(reading.box, existing.box) < .40 for existing in selected):
                selected.append(reading)
        return selected


def draw(image: np.ndarray, box: Box, label: str, confirmed: bool = True) -> None:
    x1, y1, x2, y2 = box
    color = (86, 224, 124) if confirmed else (80, 195, 245)
    cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), color, 2)
    scale = max(.42, min(.85, image.shape[1] / 1150))
    (w, h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    tx = min(x1, max(0, image.shape[1] - (w + 8)))
    top = y1 - h - baseline - 8 if y1 > h + baseline + 8 else y1
    cv2.rectangle(image, (tx, top), (tx + w + 8, top + h + baseline + 8), color, cv2.FILLED)
    cv2.putText(image, label, (tx + 4, top + h + 4), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (18, 32, 24), 1, cv2.LINE_AA)
