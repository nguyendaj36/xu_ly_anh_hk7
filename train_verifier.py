import argparse
import json
import random
from itertools import chain
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from alpr.data import GROUPS, ROOT, IMAGE_EXTENSIONS, dataset, iou, read_image
from alpr.detector import Detector
from alpr.negative_samples import text_scene
from alpr.verifier import PlateVerifierNet, context_crop, patch_tensor, prepare_patch


def overlap_fraction(region, label) -> float:
    width = max(0, min(region[2], label[2]) - max(region[0], label[0]))
    height = max(0, min(region[3], label[3]) - max(region[1], label[1]))
    return width * height / ((label[2] - label[0]) * (label[3] - label[1]))


def examples(samples, detector, negatives, synthetic, seed):
    rng = np.random.default_rng(seed)
    images, labels = [], []

    def add(crop, label):
        images.append(prepare_patch(crop))
        labels.append(label)

    for index, sample in enumerate(samples, 1):
        image = read_image(sample.path)
        candidates = detector.locate(image, limit=22)
        label = sample.box
        add(context_crop(image, label, (0., 0.)), 1)
        add(context_crop(image, label), 1)
        good = [c.box for c in candidates if iou(c.box, label) >= .60 and overlap_fraction(c.box, label) >= .80]
        for box in good[:2]:
            add(context_crop(image, box), 1)
        # Avoid ambiguous negatives that include most of the ground-truth plate in a larger region.
        background = [c.box for c in candidates if iou(c.box, label) < .20 and overlap_fraction(c.box, label) < .20]
        for box in background[:4]:
            add(context_crop(image, box), 0)
        if index % 300 == 0:
            print(f'Đã trích vùng từ {index}/{len(samples)} ảnh VNLP.', flush=True)

    scenes = chain((read_image(file) for file in negatives),
                   (cv2.cvtColor(text_scene(rng), cv2.COLOR_GRAY2BGR) for _ in range(synthetic)))
    for image in scenes:
        for candidate in detector.locate(image, limit=8):
            add(context_crop(image, candidate.box), 0)
    return np.stack(images), np.array(labels, dtype=np.float32)


def select(samples, split, limit, seed):
    rng = random.Random(seed)
    result = []
    for group in GROUPS:
        options = [row for row in samples if row.group == group and row.split == split]
        result.extend(rng.sample(options, min(limit, len(options))))
    rng.shuffle(result)
    return result


def negative_files(directory):
    if directory is None:
        return []
    if not directory.is_dir():
        raise ValueError(f'Không tìm thấy thư mục ảnh âm: {directory}')
    return sorted(file for file in directory.rglob('*') if file.suffix.lower() in IMAGE_EXTENSIONS and file.is_file())


@torch.inference_mode()
def probabilities(model, images, batch_size):
    model.eval()
    return torch.cat([model(patch_tensor(batch)).sigmoid() for batch in np.array_split(images, max(1, (len(images) + batch_size - 1) // batch_size))]).numpy()


def calibrate(scores, labels, false_accept_rate):
    negative = scores[labels == 0]
    positive = scores[labels == 1]
    allowed = int(false_accept_rate * len(negative))
    cutoff = float(np.sort(negative)[::-1][allowed])
    threshold = max(.85, float(np.nextafter(np.float32(cutoff), np.float32(np.inf))))
    return threshold, dict(negative_patches=len(negative), positive_patches=len(positive),
                           false_accepts=int((negative >= threshold).sum()),
                           positive_accepts=int((positive >= threshold).sum()))


def main():
    parser = argparse.ArgumentParser(description='Huấn luyện bộ phân loại vùng có biển hoặc không có biển.')
    parser.add_argument('--data', type=Path, default=ROOT / 'detection')
    parser.add_argument('--detector', type=Path, default=ROOT / 'models' / 'detector.npz')
    parser.add_argument('--output', type=Path, default=ROOT / 'models' / 'plate_verifier.pt')
    parser.add_argument('--report', type=Path, default=ROOT / 'outputs' / 'verifier_training.json')
    parser.add_argument('--negative-train', type=Path)
    parser.add_argument('--negative-val', type=Path)
    parser.add_argument('--per-group', type=int, default=420)
    parser.add_argument('--val-per-group', type=int, default=80)
    parser.add_argument('--synthetic', type=int, default=550)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--threads', type=int, default=5)
    parser.add_argument('--false-accept-rate', type=float, default=.005)
    args = parser.parse_args()
    if min(args.per_group, args.val_per_group, args.synthetic, args.epochs, args.threads) < 1 or not 0 <= args.false_accept_rate < 1:
        parser.error('Giới hạn mẫu, số epoch, số luồng và tỷ lệ báo nhầm phải hợp lệ.')
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    torch.manual_seed(43)
    detector = Detector(args.detector)
    samples = dataset(args.data)
    train_samples = select(samples, 'train', args.per_group, 43)
    val_samples = select(samples, 'val', args.val_per_group, 47)
    train_extra = negative_files(args.negative_train)
    val_extra = negative_files(args.negative_val)
    if {file.resolve() for file in train_extra} & {file.resolve() for file in val_extra}:
        parser.error('Ảnh âm dùng huấn luyện và chọn ngưỡng phải tách riêng.')
    x, y = examples(train_samples, detector, train_extra, args.synthetic, 43)
    vx, vy = examples(val_samples, detector, val_extra, max(1, args.synthetic // 4), 47)
    batch_size = 128
    model = PlateVerifierNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.BCEWithLogitsLoss()
    best = None
    print(f'Huấn luyện trên {len(x)} vùng, hiệu chỉnh trên {len(vx)} vùng.', flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        for indices in torch.randperm(len(x)).split(batch_size):
            inputs = patch_tensor(x[indices.numpy()])
            gain = torch.rand((len(indices), 1, 1, 1)) * .30 + .85
            shift = torch.rand((len(indices), 1, 1, 1)) * .24 - .12
            inputs.mul_(gain).add_(shift).clamp_(-1, 1)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs), torch.from_numpy(y[indices.numpy()]))
            loss.backward()
            optimizer.step()
        schedule.step()
        threshold, report = calibrate(probabilities(model, vx, batch_size), vy, args.false_accept_rate)
        print(f'Epoch {epoch}: ngưỡng {threshold:.4f} {report}', flush=True)
        score = report['positive_accepts'], -report['false_accepts']
        if best is None or score > best:
            best = score
            args.output.parent.mkdir(parents=True, exist_ok=True)
            temporary = args.output.with_suffix('.tmp')
            torch.save({'state': model.state_dict(), 'threshold': threshold}, temporary)
            temporary.replace(args.output)
            args.report.parent.mkdir(parents=True, exist_ok=True)
            report.update(epoch=epoch, threshold=threshold, train_images=len(train_samples), val_images=len(val_samples),
                          train_patches=len(x), train_negative_images=len(train_extra), val_negative_images=len(val_extra),
                          synthetic_train=args.synthetic, synthetic_val=max(1, args.synthetic // 4), target_patch_false_accept_rate=args.false_accept_rate)
            args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
