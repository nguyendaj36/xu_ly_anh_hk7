import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from alpr.data import GROUPS, ROOT, clip_box, dataset, iou, read_image
from alpr.detector import features, normalize_image, plate_boxes


def fit(matrix, labels):
    model = cv2.ml.SVM_create()
    model.setType(cv2.ml.SVM_C_SVC)
    model.setKernel(cv2.ml.SVM_LINEAR)
    model.setC(.15)
    # Với nhãn [-1,+1], OpenCV trả margin dương cho lớp thứ nhất (-1, có biển).
    model.setClassWeights(np.array([1.7, 1.0], dtype=np.float32))
    model.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 2200, 1e-5))
    model.train(np.asarray(matrix, dtype=np.float32), cv2.ml.ROW_SAMPLE, np.asarray(labels, dtype=np.int32))
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description='Huấn luyện SVM lọc vùng ứng viên biển số bằng HOG.')
    parser.add_argument('--data', type=Path, default=ROOT / 'detection')
    parser.add_argument('--output', type=Path, default=ROOT / 'models' / 'detector.npz')
    parser.add_argument('--per-group', type=int, default=550)
    args = parser.parse_args()
    if args.per_group < 1:
        parser.error('--per-group phải lớn hơn 0.')
    cv2.setNumThreads(1)
    rng = random.Random(42)
    samples = [sample for sample in dataset(args.data) if sample.split == 'train']
    chosen = []
    for group in GROUPS:
        group_samples = [sample for sample in samples if sample.group == group]
        chosen.extend(rng.sample(group_samples, min(len(group_samples), args.per_group)))
    rng.shuffle(chosen)

    matrix, labels = [], []
    negative_pool = []
    for index, sample in enumerate(chosen, start=1):
        try:
            gray, scale = normalize_image(read_image(sample.path, cv2.IMREAD_GRAYSCALE))
        except (OSError, ValueError):
            continue
        box = clip_box(tuple(round(v * scale) for v in sample.box), gray.shape)
        if min(box[2] - box[0], box[3] - box[1]) < 5:
            continue
        candidates = [(iou(box, candidate), candidate) for candidate in plate_boxes(gray)]
        positives = [candidate for score, candidate in sorted(candidates, reverse=True) if score >= .64][:4]
        negatives = [candidate for score, candidate in candidates if score < .25]
        rng.shuffle(negatives)
        for candidate in [box, *positives]:
            matrix.append(features(gray, candidate))
            labels.append(-1)
        negative_features = [features(gray, candidate) for candidate in negatives[:30]]
        matrix.extend(negative_features[:5])
        labels.extend([1] * min(5, len(negative_features)))
        negative_pool.append(negative_features[5:])
        if index % 250 == 0:
            print(f'Đã tạo đặc trưng từ {index}/{len(chosen)} ảnh.', flush=True)
    if set(labels) != {-1, 1}:
        raise ValueError('Cần có cả mẫu biển số và mẫu nền để huấn luyện SVM.')
    model = fit(matrix, labels)
    for negatives in negative_pool:
        if not negatives:
            continue
        _, margins = model.predict(np.stack(negatives), flags=cv2.ml.STAT_MODEL_RAW_OUTPUT)
        for index in margins[:, 0].argsort()[-3:]:
            matrix.append(negatives[index])
            labels.append(1)
    model = fit(matrix, labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Với kernel tuyến tính, có thể lưu hàm quyết định w·x + b của SVM.
    rho, alpha, indices = model.getDecisionFunction(0)
    weights = (alpha.ravel() @ model.getSupportVectors()[indices.ravel()]).astype(np.float32)
    temporary = args.output.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, weights=weights, bias=np.float32(-rho))
    temporary.replace(args.output)
    print(f'Đã lưu {args.output} ({len(labels)} vùng mẫu).', flush=True)


if __name__ == '__main__':
    main()
