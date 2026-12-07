import argparse
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch

from alpr.data import GROUPS, ROOT, dataset, iou, read_image
from alpr.pipeline import DEFAULT_CONFIDENCE, Recognizer


def demo_images(data: Path, models: Path):
    recognizer = Recognizer(models, DEFAULT_CONFIDENCE)
    samples = [sample for sample in dataset(data) if sample.split == 'val']
    rng = random.Random(42)
    for group in GROUPS:
        candidates = [sample for sample in samples if sample.group == group]
        rng.shuffle(candidates)
        for sample in candidates[:60]:
            image = read_image(sample.path)
            x1, y1, x2, y2 = sample.box
            is_long = (x2 - x1) / (y2 - y1) >= 2.35
            if is_long != (group == 'one_row'):
                continue
            if any(reading.text == sample.text and iou(reading.box, sample.box) >= .5
                   for reading in recognizer.recognize(image, recover_tilt=False)):
                print(f'Ảnh trình diễn {group}: {sample.path.name}')
                yield image
                break
        else:
            raise ValueError(f'Không chọn được ảnh trình diễn phù hợp ở nhóm {group}.')


def letterbox(image: np.ndarray, width: int, height: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(width / w, height / h) * .92
    scaled = cv2.resize(image, (round(w * scale), round(h * scale)))
    h, w = scaled.shape[:2]
    x, y = (width - w) // 2, (height - h) // 2
    canvas = np.full((height, width, 3), 28, dtype=np.uint8)
    canvas[y:y+h, x:x+w] = scaled
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description='Tạo clip kiểm thử cơ học từ các ảnh mẫu.')
    parser.add_argument('images', nargs='*', type=Path, help='Danh sách ảnh, mặc định chọn từ VNLP')
    parser.add_argument('--data', type=Path, default=ROOT / 'detection')
    parser.add_argument('--models', type=Path, default=ROOT / 'models')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs' / 'demo_input.mp4')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if args.output.suffix.lower() != '.mp4':
        parser.error('Đầu ra cần có đuôi .mp4.')
    images = [read_image(path) for path in args.images] if args.images else list(demo_images(args.data, args.models))
    width, height, fps = 640, 480, 20
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not writer.isOpened():
        raise ValueError(f'Không mở được bộ ghi {args.output}')
    try:
        gap = np.full((height, width, 3), 28, dtype=np.uint8)
        for index, image in enumerate(images):
            if index:
                for _ in range(fps):
                    writer.write(gap)
            canvas = letterbox(image, width, height)
            for frame in range(2 * fps):
                phase = frame / (2 * fps - 1)
                transform = cv2.getRotationMatrix2D((width / 2, height / 2), 0, 1 + .025 * phase)
                transform[:, 2] += (12 * phase - 6, 4 * math.sin(2 * math.pi * phase))
                moved = cv2.warpAffine(canvas, transform, (width, height), borderValue=(28, 28, 28))
                writer.write(moved)
    finally:
        writer.release()
    print(f'Đã tạo {args.output} từ {len(images)} ảnh ({fps} FPS).')


if __name__ == '__main__':
    main()
