import argparse
import csv
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import cv2
import torch

from alpr.counting import normalize_plate
from alpr.data import ROOT
from alpr.pipeline import DEFAULT_CONFIDENCE, Recognizer
from alpr.video import DEFAULT_MIN_HITS
from main import run_video


def read_rows(path: Path, required: set[str]) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f'{path.name} thiếu các cột: {", ".join(sorted(missing))}')
        return list(reader)


def load_benchmark(manifest: Path, labels: Path) -> tuple[dict, dict]:
    clips = {}
    for row in read_rows(manifest, {'clip_id', 'video', 'split', 'condition'}):
        key = row['clip_id']
        if not re.fullmatch(r'[A-Za-z0-9_-]+', key) or key in clips:
            raise ValueError(f'Mã clip trùng hoặc không hợp lệ: {key}')
        if row['split'] not in {'val', 'test'} or not row['video'] or not row['condition']:
            raise ValueError(f'Cần video, split val/test và điều kiện quan sát cho {key}.')
        clips[key] = dict(row, path=(manifest.parent / row['video']).resolve())

    references = defaultdict(list)
    seen = set()
    for row in read_rows(labels, {'clip_id', 'appearance_id', 'plate', 'first_frame', 'last_frame', 'status'}):
        key = row['clip_id'], row['appearance_id']
        if key[0] not in clips or not key[1] or key in seen:
            raise ValueError(f'Mốc tham chiếu trùng hoặc không thuộc clip: {key}')
        seen.add(key)
        start, end = int(row['first_frame']), int(row['last_frame'])
        plate = normalize_plate(row['plate'])
        if end < start or start < 0 or row['status'] not in {'readable', 'unreadable'}:
            raise ValueError(f'Khoảng khung hoặc trạng thái không hợp lệ: {key}')
        if bool(plate) != (row['status'] == 'readable'):
            raise ValueError(f'Cần chuỗi biển cho readable và để trống cho unreadable: {key}')
        references[key[0]].append(dict(row, plate=plate, first_frame=start, last_frame=end))
    return clips, references


def overlap(first: dict, second: dict) -> int:
    start = max(first['first_frame'], second['first_frame'])
    end = min(first['last_frame'], second['last_frame'])
    return max(0, end - start + 1)


def score_clip(references: list[dict], predictions: list[dict]) -> dict:
    readable = [row for row in references if row['status'] == 'readable']
    predictions = [dict(row, plate=normalize_plate(row['plate']), first_frame=int(row['first_frame']),
                        last_frame=int(row['last_frame'])) for row in predictions]
    candidates = []
    for label in readable:
        matches = [(overlap(label, row), index) for index, row in enumerate(predictions)
                   if label['plate'] == row['plate']]
        candidates.append([index for frames, index in sorted(matches, reverse=True) if frames > 0])

    assigned = {}

    def assign(label_index, visited):
        for prediction_index in candidates[label_index]:
            if prediction_index in visited:
                continue
            visited.add(prediction_index)
            if prediction_index not in assigned or assign(assigned[prediction_index], visited):
                assigned[prediction_index] = label_index
                return True
        return False

    for index in range(len(readable)):
        assign(index, set())

    expected = {row['plate'] for row in readable}
    predicted = {row['plate'] for row in predictions}
    matched_labels = set(assigned.values())
    return dict(readable=len(readable), unreadable=len(references) - len(readable),
                predicted_events=len(predictions), correct_events=len(assigned),
                missed_events=len(readable) - len(assigned), unverified_events=len(predictions) - len(assigned),
                expected_unique=len(expected), predicted_unique=len(predicted),
                correct_unique=len(expected & predicted), count_error=len(predicted) - len(expected),
                missing_labels=[row['appearance_id'] for i, row in enumerate(readable) if i not in matched_labels],
                unverified_tracks=[row['track_id'] for i, row in enumerate(predictions) if i not in assigned])


def summarize(rows: list[dict]) -> dict:
    keys = ('readable', 'unreadable', 'predicted_events', 'correct_events', 'missed_events',
            'unverified_events', 'expected_unique', 'predicted_unique', 'correct_unique', 'frames', 'review_events')
    totals = {key: sum(row[key] for row in rows) for key in keys}
    totals['clips'] = len(rows)
    totals['precision'] = totals['correct_events'] / totals['predicted_events'] if totals['predicted_events'] else None
    totals['recall'] = totals['correct_events'] / totals['readable'] if totals['readable'] else None
    totals['unique_count_mae'] = sum(abs(row['count_error']) for row in rows) / len(rows)
    totals['processing_seconds'] = round(sum(row['processing_seconds'] for row in rows), 3)
    return totals


def main():
    parser = argparse.ArgumentParser(description='Đo nhận dạng đúng cả chuỗi biển số theo lượt xuất hiện.')
    parser.add_argument('--manifest', type=Path, required=True, help='CSV danh sách clip')
    parser.add_argument('--labels', type=Path, required=True, help='CSV nhãn đối chiếu theo khung hình')
    parser.add_argument('--split', choices=('val', 'test'), default='test')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs' / 'video_evaluation')
    parser.add_argument('--models', type=Path, default=ROOT / 'models')
    parser.add_argument('--confidence', type=float, default=DEFAULT_CONFIDENCE)
    parser.add_argument('--stride', type=int, default=3)
    parser.add_argument('--min-hits', type=int, default=DEFAULT_MIN_HITS)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1 or min(args.stride, args.threads) < 1 or args.min_hits < 2:
        parser.error('Kiểm tra ngưỡng OCR, số luồng, số khung lấy mẫu và số lần đọc tối thiểu.')
    try:
        clips, references = load_benchmark(args.manifest, args.labels)
        selected = [row for row in clips.values() if row['split'] == args.split]
        if not selected or not any(ref['status'] == 'readable' for row in selected for ref in references[row['clip_id']]):
            raise ValueError(f'Tập {args.split} chưa có clip với nhãn đọc được.')
        cv2.setNumThreads(1)
        torch.set_num_threads(args.threads)
        recognizer = Recognizer(args.models, args.confidence)
        rows = []
        groups = defaultdict(list)
        for clip in selected:
            key = clip['clip_id']
            target = args.output_dir / key
            started = time.perf_counter()
            frames, fps, _, _ = run_video(clip['path'], target, recognizer, args.stride, args.min_hits)
            elapsed = time.perf_counter() - started
            if any(row['last_frame'] >= frames for row in references[key]):
                raise ValueError(f'Nhãn của {key} vượt quá khung hình cuối ({frames - 1}).')
            predictions = read_rows(target / 'events.csv', {'track_id', 'plate', 'first_frame', 'last_frame'})
            by_status = json.loads((target / 'video_summary.json').read_text(encoding='utf-8'))
            row = dict(clip_id=key, condition=clip['condition'], frames=frames, source_fps=fps,
                       processing_seconds=round(elapsed, 3), review_events=by_status['review_appearances'],
                       **score_clip(references[key], predictions))
            rows.append(row)
            groups[clip['condition']].append(row)

        report = dict(split=args.split, confidence=args.confidence, stride=args.stride, min_hits=args.min_hits,
                      visual_threshold=recognizer.verifier.threshold,
                      overall=summarize(rows), conditions={name: summarize(group) for name, group in groups.items()},
                      clips=rows)
        result = args.output_dir / 'evaluation_video.json'
        result.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(f'Đã ghi kết quả đánh giá tại {result}')
    except (OSError, ValueError, cv2.error) as exc:
        parser.exit(1, f'Lỗi: {exc}\n')


if __name__ == '__main__':
    main()
