import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from alpr.data import IMAGE_EXTENSIONS, ROOT, read_image
from alpr.negative_samples import text_scene
from alpr.pipeline import DEFAULT_CONFIDENCE, Recognizer


def run(negatives, model):
    counts = Counter(no_plate=0, needs_review=0, false_confirmed=0)
    flagged = []
    for name, image in negatives:
        observations = model.inspect(image)
        if any(item.reading is not None for item in observations):
            status = 'false_confirmed'
            flagged.append(name)
        elif observations:
            status = 'needs_review'
        else:
            status = 'no_plate'
        counts[status] += 1
    return dict(counts, images=sum(counts.values()), false_confirmed_images=flagged)


def main():
    parser = argparse.ArgumentParser(description='Kiểm tra báo nhầm trên ảnh đã rà soát là không có biển số.')
    parser.add_argument('--dir', type=Path, action='append', default=[], help='Một thư mục ảnh không có biển')
    parser.add_argument('--image', type=Path, action='append', default=[], help='Một ảnh không có biển')
    parser.add_argument('--synthetic', type=int, default=160)
    parser.add_argument('--seed', type=int, default=90210)
    parser.add_argument('--models', type=Path, default=ROOT / 'models')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs' / 'evaluation_negatives.json')
    args = parser.parse_args()
    if args.synthetic < 0:
        parser.error('--synthetic không được âm.')
    try:
        for folder in args.dir:
            if not folder.is_dir():
                raise ValueError(f'Không tìm thấy thư mục {folder}')
        cv2.setNumThreads(1)
        torch.set_num_threads(2)
        model = Recognizer(args.models, DEFAULT_CONFIDENCE)
        rng = np.random.default_rng(args.seed)
        files = sorted({path.resolve() for path in args.image}.union(
            path.resolve() for folder in args.dir for path in folder.rglob('*')
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS))
        actual = run(((path.name, read_image(path)) for path in files), model)
        synthetic = run(((f'synthetic-{index + 1}', cv2.cvtColor(text_scene(rng), cv2.COLOR_GRAY2BGR))
                         for index in range(args.synthetic)), model)
        report = dict(real=actual, synthetic=synthetic, seed=args.seed,
                      visual_threshold=model.verifier.threshold, ocr_threshold=DEFAULT_CONFIDENCE)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(json.dumps(report, indent=2, ensure_ascii=False))
    except (OSError, ValueError, cv2.error) as exc:
        parser.exit(1, f'Lỗi: {exc}\n')


if __name__ == '__main__':
    main()
