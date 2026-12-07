import argparse
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from alpr.data import ALPHABET, GROUPS, ROOT, crop_box, dataset, read_image
from alpr.ocr import LAYOUT_RATIO, OCR, OCRNet, decode, tensor
from alpr.two_row import unfold_rows
from train_ocr import save_checkpoint


def select(samples, split, limits, seed):
    rng = random.Random(seed)
    chosen = []
    for group, limit in zip(GROUPS, limits):
        options = [sample for sample in samples if sample.group == group and sample.split == split
                   and (sample.box[2] - sample.box[0]) / (sample.box[3] - sample.box[1]) < LAYOUT_RATIO]
        chosen.extend(rng.sample(options, min(limit, len(options))))
    rng.shuffle(chosen)
    return chosen


def load(samples, augment, seed):
    rng = np.random.default_rng(seed)
    shapes, photos, texts, alternatives, groups = [], [], [], [], []
    for sample in samples:
        image = read_image(sample.path, cv2.IMREAD_GRAYSCALE)
        crop = crop_box(image, sample.box)
        height, width = crop.shape
        if min(height, width) < 10:
            continue
        exact = unfold_rows(crop)
        shapes.append(exact)
        texts.append(sample.text)
        groups.append(sample.group)
        if not augment:
            photos.append(crop)
            continue
        x1, y1, x2, y2 = sample.box
        jitter = rng.uniform(-.08, .12, size=4)
        varied = crop_box(image, (x1 - round(width * jitter[0]), y1 - round(height * jitter[1]),
                                  x2 + round(width * jitter[2]), y2 + round(height * jitter[3])))
        alternatives.append(unfold_rows(varied))
    if not shapes:
        raise ValueError('Không tìm thấy ảnh biển hai dòng đủ kích thước.')
    return np.stack(shapes), texts, groups, np.stack(alternatives) if augment else photos


@torch.inference_mode()
def evaluate(model, images, texts, groups):
    model.eval()
    guesses = []
    for start in range(0, len(images), 128):
        rows = model(tensor(images[start:start + 128]))[:, 0].softmax(dim=-1)
        guesses.extend(decode(row)[0] for row in rows)
    return per_group(guesses, texts, groups)


def per_group(guesses, texts, groups):
    return {group: sum(guess == text for guess, text, name in zip(guesses, texts, groups) if name == group)
            / sum(name == group for name in groups) for group in set(groups)}


def main():
    parser = argparse.ArgumentParser(description='Huấn luyện OCR riêng cho ảnh biển hai dòng đã nối ngang.')
    parser.add_argument('--data', type=Path, default=ROOT / 'detection')
    parser.add_argument('--base', type=Path, default=ROOT / 'models' / 'ocr.pt')
    parser.add_argument('--output', type=Path, default=ROOT / 'models' / 'ocr_two_row.pt')
    parser.add_argument('--resume', type=Path, help='Tiếp tục từ bộ OCR biển hai dòng đã lưu')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--threads', type=int, default=5)
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1:
        parser.error('Cần ít nhất một epoch và một luồng.')
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    torch.manual_seed(57)
    rng = np.random.default_rng(57)
    samples = dataset(args.data)
    images, texts, _, extra = load(select(samples, 'train', (450, 3600, 4300), 57), True, 57)
    vx, vt, vg, original = load(select(samples, 'val', (50, 180, 220), 58), False, 58)
    baseline = OCR(args.base)
    prior = []
    for start in range(0, len(original), 96):
        prior.extend(text for text, _ in baseline.read(original[start:start + 96]))
    print(f'Mô hình cũ trên tập hiệu chỉnh: {per_group(prior, vt, vg)}', flush=True)
    model = OCRNet()
    model.load_state_dict(torch.load(args.resume or args.base, map_location='cpu', weights_only=True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0008 if args.resume else .0011)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.0002)
    loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)
    codes = [[ALPHABET.index(char) + 1 for char in text] for text in texts]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def weighted(metrics):
        return .50 * metrics.get(GROUPS[2], 0.) + .40 * metrics.get(GROUPS[1], 0.) + .10 * metrics.get(GROUPS[0], 0.)

    best = weighted(evaluate(model, vx, vt, vg)) if args.resume else 0.
    if args.resume:
        save_checkpoint(model, args.output)
    print(f'Huấn luyện trên {len(images)} ảnh, chọn mô hình trên {len(vx)} ảnh.', flush=True)
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        model.train()
        order = rng.permutation(len(images))
        for start in range(0, len(order), 96):
            indices = order[start:start + 96]
            batch = images[indices]
            swap = rng.random(len(indices)) < .4
            batch[swap] = extra[indices[swap]]
            rows = model(tensor(batch))[:, 0].log_softmax(dim=-1).transpose(0, 1).contiguous()
            labels = [codes[index] for index in indices]
            loss = loss_fn(rows, torch.tensor([char for text in labels for char in text]),
                           torch.full((len(indices),), rows.shape[0]), torch.tensor([len(text) for text in labels]))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
        schedule.step()
        metrics = evaluate(model, vx, vt, vg)
        score = weighted(metrics)
        if score > best:
            save_checkpoint(model, args.output)
            best = score
        print(f'Epoch {epoch}: {metrics} | {time.perf_counter() - started:.1f}s', flush=True)


if __name__ == '__main__':
    main()
