import argparse
import csv
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import cv2
import torch

from alpr.counting import UNIQUE_FIELDS, unique_plates
from alpr.data import IMAGE_EXTENSIONS, ROOT, read_image, write_image
from alpr.pipeline import DEFAULT_CONFIDENCE, Recognizer, draw
from alpr.video import DEFAULT_MIN_HITS, process_video


BOX_FIELDS = ('x1', 'y1', 'x2', 'y2')
IMAGE_FIELDS = ('image', 'status', 'plate', 'confidence', *BOX_FIELDS, 'visual_score', 'weakest_symbol')
TRACK_FIELDS = ('first_frame', 'last_frame', 'start_s', 'end_s', 'matching_reads', 'observations', 'weak_reads', 'uncorroborated_reads',
                'agreement', 'evidence_first_frame', 'evidence_last_frame', 'review_frame', *BOX_FIELDS, 'status')
EVENT_FIELDS = ('track_id', 'plate', *TRACK_FIELDS, 'confidence')
REVIEW_FIELDS = ('track_id', *TRACK_FIELDS, 'reason')
VIDEO_EXPORTS = ('annotated.mp4', 'events.csv', 'unique_plates.csv', 'review_events.csv', 'video_summary.json')


def save_csv(path: Path, fields: tuple[str, ...], rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False, mode='w',
                                encoding='utf-8-sig', newline='') as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run_images(source: Path, output: Path, recognizer: Recognizer, cropped: bool,
               progress: Callable[[int, int], None] | None = None) -> tuple[int, int]:
    annotated = output / 'annotated'
    batch = source.is_dir()
    if batch:
        sources = [path for path in sorted(source.rglob('*'))
                   if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
                   and not path.resolve().is_relative_to(annotated.resolve())]
    else:
        sources = [source] if source.is_file() and source.suffix.lower() in IMAGE_EXTENSIONS else []
    if not sources:
        raise ValueError(f'Không tìm thấy ảnh hỗ trợ trong {source}')

    rows = []
    total, recognized = 0, 0
    for index, path in enumerate(sources, 1):
        relative = path.relative_to(source) if batch else Path(path.name)
        try:
            image = read_image(path)
        except (OSError, ValueError) as exc:
            if not batch:
                raise
            print(f'Bỏ qua {relative}: {exc}')
            rows.append(dict(image=relative.as_posix(), status='read_error'))
            if progress is not None:
                progress(index, len(sources))
            continue
        target = annotated / relative
        if path.resolve() == target.resolve():
            raise ValueError('Hãy chọn thư mục đầu ra khác thư mục ảnh gốc.')
        total += 1
        observations = recognizer.inspect(image, cropped)
        if not observations:
            rows.append(dict(image=relative.as_posix(), status='no_plate'))
        for item in observations:
            row = dict(image=relative.as_posix(), visual_score=round(item.visual_score, 4),
                       **dict(zip(BOX_FIELDS, item.box)))
            if item.reading is None:
                draw(image, item.box, 'CHUA XAC NHAN', confirmed=False)
                rows.append(dict(row, status='needs_review'))
            else:
                reading = item.reading
                draw(image, reading.box, f'{reading.text}  {reading.confidence:.0%}')
                rows.append(dict(row, status='recognized', plate=reading.text,
                                 confidence=round(reading.confidence, 4), weakest_symbol=round(reading.weakest_symbol, 4)))
                recognized += 1
        write_image(target, image)
        if progress is not None:
            progress(index, len(sources))
        elif batch and total % 100 == 0:
            print(f'Đã xử lý {total}/{len(sources)} ảnh.', flush=True)
    save_csv(output / 'results.csv', IMAGE_FIELDS, rows)
    print(f'Đã xử lý {total}/{len(sources)} ảnh, đọc được {recognized} biển số. Kết quả tại {output}')
    return total, recognized


def run_video(source: Path, output: Path, recognizer: Recognizer, stride: int, min_hits: int,
              progress: Callable[[int, int], None] | None = None) -> tuple[int, float, int, int]:
    if source.resolve() in {(output / name).resolve() for name in VIDEO_EXPORTS}:
        raise ValueError('Hãy chọn thư mục đầu ra khác tệp gốc.')
    start = time.perf_counter()
    original = source.stat()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.alpr_', dir=output) as directory:
        stage = Path(directory)
        frames, fps, events, review = process_video(source, stage / 'annotated.mp4', recognizer, stride, min_hits, progress)
        current = source.stat()
        if (original.st_size, original.st_mtime_ns) != (current.st_size, current.st_mtime_ns):
            raise ValueError('Tệp video đầu vào đã thay đổi trong khi xử lý. Hãy chạy lại với tệp ổn định.')
        plates = unique_plates(events)
        save_csv(stage / 'events.csv', EVENT_FIELDS, events)
        save_csv(stage / 'unique_plates.csv', UNIQUE_FIELDS, plates)
        save_csv(stage / 'review_events.csv', REVIEW_FIELDS, review)
        status = 'confirmed' if events else 'needs_review' if review else 'no_plate'
        summary = dict(status=status, source=source.name, frames=frames, fps=fps, confirmed_appearances=len(events),
                       confirmed_unique_plates=len(plates), review_appearances=len(review), stride=stride, min_hits=min_hits)
        (stage / 'video_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        for name in VIDEO_EXPORTS:
            os.replace(stage / name, output / name)
    elapsed = time.perf_counter() - start
    print(f'Đã xử lý {frames} khung ({fps:.2f} FPS nguồn) trong {elapsed:.2f}s, '
          f'tự động ghi {len(events)} lượt và {len(plates)} biển số duy nhất. '
          f'Cần xem lại: {len(review)} lượt. Kết quả tại {output}')
    if status == 'no_plate':
        print('Không phát hiện biển số trong video.')
    return frames, fps, len(events), len(plates)


def main() -> None:
    parser = argparse.ArgumentParser(description='Nhận dạng biển số Việt Nam với OpenCV và OCR.')
    sub = parser.add_subparsers(dest='mode', required=True)
    images = sub.add_parser('image', help='Nhận dạng một ảnh hoặc thư mục ảnh')
    video = sub.add_parser('video', help='Nhận dạng biển số trong một tệp video')
    for mode in (images, video):
        mode.add_argument('source', type=Path)
        mode.add_argument('--output-dir', type=Path)
        mode.add_argument('--models', type=Path, default=ROOT / 'models')
        mode.add_argument('--confidence', type=float, default=DEFAULT_CONFIDENCE,
                          help='Điểm OCR tối thiểu trong khoảng 0–1')
        mode.add_argument('--threads', type=int, default=2)
    images.add_argument('--cropped', action='store_true', help='Ảnh đầu vào đã được cắt đúng vùng biển số')
    video.add_argument('--stride', type=int, default=3, help='Nhận dạng mỗi N khung hình')
    video.add_argument('--min-hits', type=int, default=DEFAULT_MIN_HITS, help='Số lần đọc cùng chuỗi để xác nhận một lượt')
    args = parser.parse_args()
    if args.threads < 1 or not 0 <= args.confidence <= 1:
        parser.error('Số luồng phải từ 1 và --confidence phải trong khoảng 0–1.')
    if args.mode == 'video' and (args.stride < 1 or args.min_hits < 2):
        parser.error('--stride phải từ 1 và --min-hits phải từ 2.')
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    output = (args.output_dir or ROOT / 'outputs' / args.mode).resolve()
    try:
        recognizer = Recognizer(args.models, args.confidence)
        if args.mode == 'image':
            run_images(args.source, output, recognizer, args.cropped)
        else:
            run_video(args.source, output, recognizer, args.stride, args.min_hits)
    except (OSError, ValueError, cv2.error) as exc:
        parser.exit(1, f'Lỗi: {exc}\n')


if __name__ == '__main__':
    main()
