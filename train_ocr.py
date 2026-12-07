import argparse
import math
import random
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from alpr.data import ALPHABET, GROUPS, ROOT, crop_box, dataset, read_image
from alpr.ocr import LAYOUT_RATIO, OCRNet, decode_plate, prepare, tensor


def labeled_line_break(text: str, group: str) -> int:
    if not (text[:2].isdigit() and text[2].isalpha() and text[-4:].isdigit()):
        return 0
    if len(text) == 7:
        return 3
    if len(text) == 8 and group != 'two_rows_label_xe_may' and text[3:].isdigit():
        return 3
    if len(text) in (8, 9) and (text[3].isalpha() or len(text) == 9):
        return 4
    return 0


def load_samples(samples, jitter: bool, seed: int, teach_rows: bool = False):
    rng = random.Random(seed)
    images, alternatives, labels, layouts, breaks = [], [], [], [], []
    skipped = 0
    for sample in samples:
        try:
            gray = read_image(sample.path, cv2.IMREAD_GRAYSCALE)
            crop = crop_box(gray, sample.box)
            if min(crop.shape) < 8:
                skipped += 1
                continue
            h, w = crop.shape
            two_rows = w / h < LAYOUT_RATIO
            if jitter:
                x1, y1, x2, y2 = sample.box
                noisy_box = (x1 + round(w * rng.uniform(-.14, .05)),
                             y1 + round(h * rng.uniform(-.16, .05)),
                             x2 + round(w * rng.uniform(-.05, .14)),
                             y2 + round(h * rng.uniform(-.05, .16)))
                alternatives.append(prepare(crop_box(gray, noisy_box)))
            images.append(prepare(crop))
            labels.append(sample.text)
            layouts.append(two_rows)
            breaks.append(labeled_line_break(sample.text, sample.group) if teach_rows and two_rows else 0)
        except (OSError, ValueError):
            skipped += 1
    if not images:
        raise ValueError('Không có mẫu OCR hợp lệ trong tập đã chọn.')
    print(f'Đã nạp {len(images)} mẫu, bỏ qua {skipped}.', flush=True)
    return np.stack(images), np.stack(alternatives) if jitter else None, labels, torch.tensor(layouts), breaks


def batches(images, layouts, labels, breaks, sequence, size, alternatives=None, rng=None):
    for start in range(0, len(sequence), size):
        indices = sequence[start:start + size]
        batch = images[indices]
        if alternatives is not None:
            replace = rng.random(len(indices)) < .40
            batch[replace] = alternatives[indices[replace]]
        yield tensor(batch), layouts[indices], [labels[index] for index in indices], [breaks[index] for index in indices]


def ctc_loss(logits, layout, labels, breaks, loss_function):
    log_probs = logits.log_softmax(dim=-1)
    _, _, steps, classes = logits.shape
    has_break = any(breaks)
    if has_break:
        log_probs = nn.functional.pad(log_probs, (0, 1), value=-100)
        classes += 1
    separator = logits.new_full((len(labels), 1, classes), -100)
    separator[:, :, 0] = 0
    row_boundary = separator.clone()
    if has_break:
        supervised = torch.tensor([bool(offset) for offset in breaks])
        row_boundary[supervised, :, 0] = -100
        row_boundary[supervised, :, -1] = 0
    single = torch.cat((log_probs[:, 0], separator.expand(-1, steps + 1, -1)), dim=1)
    double = torch.cat((log_probs[:, 1], row_boundary, log_probs[:, 2]), dim=1)
    paths = torch.where(layout[:, None, None], double, single)
    encoded = []
    for label, offset in zip(labels, breaks):
        codes = [ALPHABET.index(char) + 1 for char in label]
        if offset:
            codes.insert(offset, classes - 1)
        encoded.append(codes)
    targets = torch.tensor([code for codes in encoded for code in codes])
    target_lengths = torch.tensor([len(codes) for codes in encoded])
    input_lengths = torch.where(layout, 2 * steps + 1, steps)
    return loss_function(paths.transpose(0, 1).contiguous(), targets, input_lengths, target_lengths)


@torch.inference_mode()
def validate(model, images, layouts, labels, breaks, batch_size):
    model.eval()
    correct = 0
    for x, layout, text, _ in batches(images, layouts, labels, breaks, np.arange(len(images)), batch_size):
        for rows, two_rows, expected in zip(model(x).softmax(dim=-1), layout.tolist(), text):
            correct += decode_plate(rows, two_rows)[0] == expected
    return correct / len(images)


def choose_balanced(samples, limit: int) -> list:
    rng = random.Random(42)
    chosen = []
    for group in GROUPS:
        group_samples = [sample for sample in samples if sample.group == group]
        counts = Counter(sample.text[:3] for sample in group_samples)
        group_samples.sort(key=lambda sample: -math.log(1 - rng.random()) * math.sqrt(counts[sample.text[:3]]))
        chosen.extend(group_samples[:max(1, limit // len(GROUPS))])
    rng.shuffle(chosen)
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description='Huấn luyện CNN–CTC đọc biển số trên VNLP.')
    parser.add_argument('--data', type=Path, default=ROOT / 'detection')
    parser.add_argument('--output', type=Path, default=ROOT / 'models' / 'ocr.pt')
    parser.add_argument('--epochs', type=int, default=18)
    parser.add_argument('--limit', type=int, default=0, help='Số ảnh train tối đa, 0 dùng toàn bộ tập train')
    parser.add_argument('--validation-limit', type=int, default=900)
    parser.add_argument('--batch-size', type=int, default=96)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--resume', type=Path, help='Khởi tạo từ trọng số OCR đã lưu')
    parser.add_argument('--balanced', action='store_true', help='Chia đều mẫu theo nhóm và tăng mẫu có tiền tố hiếm')
    parser.add_argument('--teach-rows', action='store_true', help='Dùng nhãn ranh giới dòng ở những cấu trúc rõ ràng')
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or min(args.limit, args.validation_limit) < 0:
        parser.error('Kiểm tra số epoch, batch, luồng và giới hạn mẫu.')
    if args.balanced and args.limit < len(GROUPS):
        parser.error('--balanced cần --limit với ít nhất một mẫu cho mỗi nhóm.')
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    samples = dataset(args.data)
    train = [sample for sample in samples if sample.split == 'train']
    val = [sample for sample in samples if sample.split == 'val']
    random.Random(42).shuffle(train)
    random.Random(42).shuffle(val)
    train = choose_balanced(train, args.limit) if args.balanced else train[:args.limit or None]
    images, alternatives, labels, layouts, breaks = load_samples(train, True, 42, args.teach_rows)
    val_images, _, val_labels, val_layouts, val_breaks = load_samples(val[:args.validation_limit or None], False, 42)

    model = OCRNet()
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location='cpu', weights_only=True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015 if args.resume is None else .00065)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.00015)
    loss_function = nn.CTCLoss(blank=0, zero_infinity=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    validation = (val_images, val_layouts, val_labels, val_breaks, args.batch_size)
    best = validate(model, *validation) if args.resume else -1.0
    if args.resume:
        print(f'Khởi tạo từ mô hình có val exact={best:.1%}.', flush=True)
        if args.resume.resolve() != args.output.resolve():
            save_checkpoint(model, args.output)

    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        order = rng.permutation(len(images))
        model.train()
        running_loss = 0.0
        for x, layout, text, row_breaks in batches(images, layouts, labels, breaks, order, args.batch_size, alternatives, rng):
            optimizer.zero_grad(set_to_none=True)
            loss = ctc_loss(model(x), layout, text, row_breaks, loss_function)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running_loss += loss.item() * len(text)
        score = validate(model, *validation)
        if score > best:
            best = score
            save_checkpoint(model, args.output)
        schedule.step()
        elapsed = time.perf_counter() - started
        print(f'Epoch {epoch:02}/{args.epochs} | loss {running_loss/len(images):.3f} | '
              f'val exact {score:.1%} | tốt nhất {best:.1%} | {elapsed:.1f}s', flush=True)


def save_checkpoint(model: OCRNet, output: Path) -> None:
    temporary = output.with_suffix('.tmp')
    torch.save(model.state_dict(), temporary)
    temporary.replace(output)


if __name__ == '__main__':
    main()
