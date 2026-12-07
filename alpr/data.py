import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


Box = tuple[int, int, int, int]
ROOT = Path(__file__).resolve().parent.parent
GROUPS = ('one_row', 'two_rows', 'two_rows_label_xe_may')
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
ALPHABET = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'


@dataclass(frozen=True)
class Sample:
    path: Path
    text: str
    box: Box
    group: str

    @property
    def split(self) -> str:
        # Giữ mọi ảnh có cùng chuỗi biển số trong cùng một tập.
        bucket = int(hashlib.sha256(self.text.encode('ascii')).hexdigest()[:8], 16) % 100
        return 'train' if bucket < 80 else 'val' if bucket < 90 else 'test'


def dataset(root: Path) -> list[Sample]:
    samples = []
    for group in GROUPS:
        for path in sorted((root / group).glob('*.jpg')):
            fields = path.stem.split('_')
            if len(fields) != 8 or not re.fullmatch(r'[A-Za-z0-9]{3,12}', fields[3]):
                continue
            try:
                x1, y1, x2, y2 = map(int, fields[4:])
            except ValueError:
                continue
            if x2 > x1 and y2 > y1:
                samples.append(Sample(path, fields[3].upper(), (x1, y1, x2, y2), group))
    if not samples:
        raise ValueError(f'Không tìm thấy ảnh VNLP có nhãn trong {root}')
    return samples


def read_image(path: Path, mode: int = cv2.IMREAD_COLOR) -> np.ndarray:
    try:
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), mode)
    except cv2.error as exc:
        raise ValueError(f'Không đọc được ảnh {path}') from exc
    if image is None:
        raise ValueError(f'Không đọc được ảnh {path}')
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f'Không mã hóa được ảnh {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded.tofile(path)


def clip_box(box: Box, shape: tuple[int, ...]) -> Box:
    x1, y1, x2, y2 = box
    h, w = shape[:2]
    return max(0, x1), max(0, y1), min(w, x2), min(h, y2)


def crop_box(image: np.ndarray, box: Box) -> np.ndarray:
    x1, y1, x2, y2 = clip_box(box, image.shape)
    if x2 <= x1 or y2 <= y1:
        raise ValueError('Khung biển số nằm ngoài ảnh')
    return image[y1:y2, x1:x2]


def iou(a: Box, b: Box) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    overlap = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union else 0.0
