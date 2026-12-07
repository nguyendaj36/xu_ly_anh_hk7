import argparse
import json
import random
import statistics
import time
from pathlib import Path

import cv2
import torch

from alpr.data import GROUPS, ROOT, crop_box, dataset, iou, read_image
from alpr.pipeline import DEFAULT_CONFIDENCE, Recognizer


def edit_distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for index, char in enumerate(a, start=1):
        next_row = [index]
        for j, other in enumerate(b, start=1):
            next_row.append(min(next_row[-1] + 1, row[j] + 1, row[j - 1] + (char != other)))
        row = next_row
    return row[-1]


def metrics(records: list[dict]) -> dict:
    n = len(records)
    if not n:
        return {'images': 0}
    return {
        'images': n,
        'detector_top1_recall_iou50': sum(row['top1'] for row in records) / n,
        'detector_top5_recall_iou50': sum(row['top5'] for row in records) / n,
        'ocr_labeled_crop_exact': sum(row['ocr_exact'] for row in records) / n,
        'ocr_labeled_crop_cer': sum(row['edits'] for row in records) / sum(row['length'] for row in records),
        'end_to_end_exact_iou50': sum(row['end_to_end'] for row in records) / n,
        'median_processing_ms': statistics.median(row['ms'] for row in records),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Đánh giá định vị và OCR trên tập VNLP có nhãn.')
    parser.add_argument('--data', type=Path, default=ROOT / 'detection')
    parser.add_argument('--models', type=Path, default=ROOT / 'models')
    parser.add_argument('--split', choices=('val', 'test'), default='test')
    parser.add_argument('--per-group', type=int, default=150, help='0 dùng mọi mẫu trong tập đã chọn')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs' / 'evaluation.json')
    parser.add_argument('--confidence', type=float, default=DEFAULT_CONFIDENCE)
    args = parser.parse_args()
    if args.per_group < 0 or not 0 <= args.confidence <= 1:
        parser.error('Kiểm tra giới hạn mẫu và điểm OCR.')
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    recognizer = Recognizer(args.models, args.confidence)
    samples = [sample for sample in dataset(args.data) if sample.split == args.split]
    rng = random.Random(args.seed)
    results = {group: [] for group in GROUPS}
    skipped = 0
    for group in GROUPS:
        chosen = [sample for sample in samples if sample.group == group]
        if args.per_group and len(chosen) > args.per_group:
            chosen = rng.sample(chosen, args.per_group)
        for sample in chosen:
            try:
                image = read_image(sample.path)
                crop = crop_box(image, sample.box)
            except (OSError, ValueError):
                skipped += 1
                continue
            candidates = recognizer.detector.locate(image, limit=5)
            predicted, _ = recognizer.read_crop(crop)
            started = time.perf_counter()
            readings = recognizer.recognize(image)
            elapsed = (time.perf_counter() - started) * 1000
            results[group].append(dict(
                top1=bool(candidates and iou(candidates[0].box, sample.box) >= .5),
                top5=any(iou(candidate.box, sample.box) >= .5 for candidate in candidates),
                ocr_exact=predicted == sample.text, edits=edit_distance(predicted, sample.text),
                length=len(sample.text), ms=elapsed,
                end_to_end=any(reading.text == sample.text and iou(reading.box, sample.box) >= .5
                               for reading in readings),
            ))
        print(f'{group}: {len(results[group])} ảnh.', flush=True)

    summary = {'split': args.split, 'seed': args.seed, 'ocr_threshold': args.confidence,
               'visual_threshold': recognizer.verifier.threshold, 'skipped': skipped,
               'overall': metrics([row for group in results.values() for row in group]),
               'groups': {group: metrics(rows) for group, rows in results.items()}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
