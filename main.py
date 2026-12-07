import argparse
import csv
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import torch

from alpr.data import IMAGE_EXTENSIONS, ROOT, read_image, write_image
from alpr.pipeline import DEFAULT_CONFIDENCE, Recognizer, draw
from alpr.video import process_video


IMAGE_FIELDS = ('image', 'status', 'plate', 'confidence', 'x1', 'y1', 'x2', 'y2')
EVENT_FIELDS = ('track_id', 'plate', 'first_frame', 'last_frame', 'start_s', 'end_s', 'matching_reads', 'confidence')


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


def run_images(source: Path, output: Path, recognizer: Recognizer, cropped: bool) -> None:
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
    for path in sources:
        relative = path.relative_to(source) if batch else Path(path.name)
        try:
            image = read_image(path)
        except (OSError, ValueError) as exc:
            if not batch:
                raise
            print(f'Bỏ qua {relative}: {exc}')
            rows.append(dict(image=relative.as_posix(), status='read_error'))
            continue
        target = annotated / relative
        if path.resolve() == target.resolve():
            raise ValueError('Hãy chọn thư mục đầu ra khác thư mục ảnh gốc.')
        total += 1
        readings = recognizer.recognize(image, cropped)
        if not readings:
            rows.append(dict(image=relative.as_posix(), status='no_read'))
        for reading in readings:
            draw(image, reading.box, f'{reading.text}  {reading.confidence:.0%}')
            rows.append(dict(image=relative.as_posix(), status='recognized', plate=reading.text,
                             confidence=round(reading.confidence, 4), **dict(zip(IMAGE_FIELDS[4:], reading.box))))
        recognized += len(readings)
        write_image(target, image)
        if batch and total % 100 == 0:
            print(f'Đã xử lý {total}/{len(sources)} ảnh.', flush=True)
    save_csv(output / 'results.csv', IMAGE_FIELDS, rows)
    print(f'Đã xử lý {total}/{len(sources)} ảnh, đọc được {recognized} biển số. Kết quả tại {output}')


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
    video.add_argument('--min-hits', type=int, default=2, help='Số lần đọc cùng chuỗi để ghi nhận một lượt')
    args = parser.parse_args()
    if args.threads < 1 or not 0 <= args.confidence <= 1:
        parser.error('Số luồng phải từ 1 và --confidence phải trong khoảng 0–1.')
    if args.mode == 'video' and min(args.stride, args.min_hits) < 1:
        parser.error('--stride và --min-hits phải từ 1.')
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    output = (args.output_dir or ROOT / 'outputs' / args.mode).resolve()
    try:
        recognizer = Recognizer(args.models, args.confidence)
        if args.mode == 'image':
            run_images(args.source, output, recognizer, args.cropped)
        else:
            if args.source.resolve() == (output / 'events.csv').resolve():
                raise ValueError('Hãy chọn thư mục đầu ra khác tệp gốc.')
            start = time.perf_counter()
            frames, fps, events = process_video(args.source, output / 'annotated.mp4', recognizer,
                                                args.stride, args.min_hits)
            save_csv(output / 'events.csv', EVENT_FIELDS, events)
            elapsed = time.perf_counter() - start
            print(f'Đã xử lý {frames} khung ({fps:.2f} FPS nguồn) trong {elapsed:.2f}s, '
                  f'ghi nhận {len(events)} lượt. Kết quả tại {output}')
    except (OSError, ValueError, cv2.error) as exc:
        parser.exit(1, f'Lỗi: {exc}\n')


if __name__ == '__main__':
    main()
