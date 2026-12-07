from pathlib import Path

import cv2
import numpy as np
import torch

from .ocr import HEIGHT, WIDTH, OCRNet, OCRReading, decode_tokens, tensor


def unfold_rows(crop: np.ndarray) -> np.ndarray:
    """Place both printed rows along one OCR sequence, with overlap at the uncertain row boundary."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    height = gray.shape[0]
    upper_end = min(height, max(1, round(.53 * height)))
    lower_start = min(height - 1, round(.43 * height))
    upper_width = round(.44 * WIDTH)
    upper = cv2.resize(gray[:upper_end], (upper_width, HEIGHT), interpolation=cv2.INTER_LINEAR)
    lower = cv2.resize(gray[lower_start:], (WIDTH - upper_width, HEIGHT), interpolation=cv2.INTER_LINEAR)
    return cv2.normalize(np.hstack((upper, lower)), None, 0, 255, cv2.NORM_MINMAX)


class TwoRowOCR:
    def __init__(self, weights: Path) -> None:
        if not weights.is_file():
            raise ValueError(f'Thiếu mô hình OCR biển hai dòng {weights}.')
        self.model = OCRNet()
        self.model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
        self.model.eval()

    @torch.inference_mode()
    def read_evidence(self, crops: list[np.ndarray]) -> list[OCRReading]:
        if not crops:
            return []
        images = np.stack([unfold_rows(crop) for crop in crops])
        probabilities = self.model(tensor(images))[:, 0].softmax(dim=-1)
        readings = []
        for rows in probabilities:
            text, scores = decode_tokens(rows)
            readings.append(OCRReading(text, sum(scores) / max(1, len(scores)), min(scores, default=0.)))
        return readings
