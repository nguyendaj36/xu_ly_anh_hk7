from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from .data import ALPHABET


HEIGHT, WIDTH = 48, 144
CLASSES = len(ALPHABET) + 1  # CTC giữ chỉ số 0 cho ký tự trống.
LAYOUT_RATIO = 2.35


def prepare(crop: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    gray = cv2.resize(gray, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    return cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)


def tensor(images: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(images).float().unsqueeze(1).div_(127.5).sub_(1)


def conv(in_channels: int, out_channels: int, stride: tuple[int, int]) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class OCRNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            conv(1, 16, (2, 2)),
            conv(16, 24, (2, 2)),
            conv(24, 40, (2, 1)),
            conv(40, 48, (2, 1)),
            conv(48, 48, (1, 1)),
        )
        self.context = nn.Sequential(
            nn.Conv1d(48 * 3, 96, 5, padding=2),
            nn.BatchNorm1d(96),
            nn.ReLU(inplace=True),
            nn.Conv1d(96, 96, 5, padding=2),
            nn.BatchNorm1d(96),
            nn.ReLU(inplace=True),
            nn.Conv1d(96, CLASSES * 3, 1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.features(images).flatten(1, 2)
        logits = self.context(features).unflatten(1, (3, CLASSES))
        return logits.permute(0, 1, 3, 2)  # (ảnh, dòng, bước thời gian, ký tự)


def decode(probabilities: torch.Tensor) -> tuple[str, float]:
    scores, tokens = probabilities.max(dim=1)
    text = []
    confidences = []
    previous = 0
    for token, score in zip(tokens.tolist(), scores.tolist()):
        if token and token != previous:
            text.append(ALPHABET[token - 1])
            confidences.append(score)
        elif token and score > confidences[-1]:
            confidences[-1] = score
        previous = token
    return ''.join(text), sum(confidences) / max(1, len(confidences))


def decode_plate(rows: torch.Tensor, two_rows: bool) -> tuple[str, float]:
    if not two_rows:
        return decode(rows[0])
    top, top_score = decode(rows[1])
    bottom, bottom_score = decode(rows[2])
    score = (len(top) * top_score + len(bottom) * bottom_score) / max(1, len(top + bottom))
    return top + bottom, score if top and bottom else 0.0


class OCR:
    def __init__(self, weights: Path) -> None:
        if not weights.is_file():
            raise ValueError(f'Thiếu mô hình OCR {weights}. Chạy train_ocr.py để huấn luyện.')
        self.model = OCRNet()
        self.model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
        self.model.eval()

    @torch.inference_mode()
    def read(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        if not crops:
            return []
        images = np.stack([prepare(crop) for crop in crops])
        probabilities = self.model(tensor(images)).softmax(dim=-1)
        return [decode_plate(rows, crop.shape[1] / crop.shape[0] < LAYOUT_RATIO)
                for crop, rows in zip(crops, probabilities)]
