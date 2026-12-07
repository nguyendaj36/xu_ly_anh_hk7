import string

import cv2
import numpy as np


def text_scene(rng: np.random.Generator, height: int = 320, width: int = 480) -> np.ndarray:
    """Create backgrounds, signs and captions for training and negative examples."""
    small = rng.integers(30, 240, (12, 18), dtype=np.uint8)
    image = cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)
    words = ('CAFE', 'GIAO HANG', 'WELCOME', 'BAO TRI', 'MO CUA', 'PARKING', 'KHU VUC', 'XIN CHAO')
    font = int(rng.choice([cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX]))
    for index in range(int(rng.integers(2, 8))):
        x = int(rng.integers(0, width - 75))
        y = int(rng.integers(8, height - 32))
        w = int(rng.integers(60, min(width - x, 240))) if width - x > 60 else width - x
        h = int(rng.integers(22, 81))
        light = int(rng.integers(140, 256))
        ink = int(rng.integers(3, 76))
        if rng.random() < .20:
            light, ink = ink, light
        if index % 3 == 0:
            cv2.ellipse(image, (x + w // 2, y + h // 2), (w // 2, h // 2), 0, 0, 360, light, -1)
        elif index % 3 == 1:
            cv2.rectangle(image, (x, y), (x + w, y + h), light, -1)
            if rng.random() < .5:
                cv2.rectangle(image, (x, y), (x + w, y + h), ink, 1)
        text = str(rng.choice(words)) if index % 2 else f'{rng.integers(10, 100)}{rng.choice(list(string.ascii_uppercase))} {rng.integers(1000, 100000)}'
        scale = min(1.2, (w - 9) / max(1, cv2.getTextSize(text, font, 1., 1)[0][0]))
        cv2.putText(image, text, (x + 4, min(height - 2, y + h // 2 + 5)), font, scale, ink, 1, cv2.LINE_AA)
        if h > 53:
            extra = str(rng.choice(words))
            cv2.putText(image, extra, (x + 5, min(height - 2, y + h - 8)), font, min(.61, scale), ink, 1, cv2.LINE_AA)
    angle = float(rng.uniform(-18., 18.))
    warp = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.)
    return cv2.warpAffine(image, warp, (width, height), borderMode=cv2.BORDER_REFLECT)
