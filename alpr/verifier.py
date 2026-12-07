from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from .data import Box, crop_box


PATCH_SIZE = (96, 48)


def context_crop(image: np.ndarray, box: Box, padding: tuple[float, float] = (.10, .15)) -> np.ndarray:
    x1, y1, x2, y2 = box
    dx = round((x2 - x1) * padding[0])
    dy = round((y2 - y1) * padding[1])
    if padding[0] < 0:
        dx = min(-1, dx)
    if padding[1] < 0:
        dy = min(-1, dy)
    return crop_box(image, (x1 - dx, y1 - dy, x2 + dx, y2 + dy))


def prepare_patch(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return cv2.resize(gray, PATCH_SIZE, interpolation=cv2.INTER_AREA)


def patch_tensor(images: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(images).unsqueeze(1).float().mul_(2 / 255).sub_(1)


class PlateVerifierNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        layers = []
        for inputs, outputs in ((1, 8), (8, 16), (16, 24), (24, 32)):
            layers.extend((nn.Conv2d(inputs, outputs, 3, stride=2, padding=1, bias=False),
                           nn.BatchNorm2d(outputs), nn.ReLU(inplace=True)))
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((2, 4)))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(32 * 2 * 4, 32), nn.ReLU(inplace=True),
                                        nn.Dropout(.15), nn.Linear(32, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images)).squeeze(1)


class PlateVerifier:
    def __init__(self, model_file: Path) -> None:
        if not model_file.is_file():
            raise ValueError(f'Thiếu mô hình kiểm tra biển số {model_file}. Cần đủ bộ mô hình để chạy nhận dạng.')
        checkpoint = torch.load(model_file, map_location='cpu', weights_only=True)
        self.model = PlateVerifierNet()
        self.model.load_state_dict(checkpoint['state'])
        self.model.eval()
        self.threshold = float(checkpoint['threshold'])
        if not 0 < self.threshold < 1:
            raise ValueError(f'Ngưỡng bộ kiểm tra vùng biển bị lỗi: {model_file}')

    @torch.inference_mode()
    def score(self, crops: list[np.ndarray]) -> list[float]:
        if not crops:
            return []
        images = np.stack([prepare_patch(crop) for crop in crops])
        return self.model(patch_tensor(images)).sigmoid().tolist()
