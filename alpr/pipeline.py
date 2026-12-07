import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .data import Box, iou
from .detector import Candidate, Detector
from .ocr import LAYOUT_RATIO, OCR, OCRReading
from .perspective import locate_perspective, rectify
from .two_row import TwoRowOCR
from .verifier import PlateVerifier, context_crop


DEFAULT_CONFIDENCE = .70
STANDARD_FORMAT = re.compile(r'\d{2}[A-Z][A-Z0-9]?\d{4,5}', flags=re.ASCII)
MIN_SYMBOL_CONFIDENCE = .48
REVIEW_PADDING = ((.04, .06), (.08, .12))


@dataclass(frozen=True)
class Reading:
    box: Box
    text: str
    confidence: float
    visual_score: float
    weakest_symbol: float
    independent_match: bool | None = None


@dataclass(frozen=True)
class Observation:
    box: Box
    visual_score: float
    reading: Reading | None = None


def plausible(text: str) -> bool:
    return bool(STANDARD_FORMAT.fullmatch(text))


def agree_on_plate(guesses: list[OCRReading], threshold: float) -> OCRReading | None:
    matches: dict[str, list[OCRReading]] = {}
    for guess in guesses:
        if plausible(guess.text) and guess.confidence >= max(0., threshold - .05):
            matches.setdefault(guess.text, []).append(guess)
    for group in matches.values():
        if len(group) < 2 or max(guess.weakest for guess in group) < MIN_SYMBOL_CONFIDENCE:
            continue
        strongest = max(group, key=lambda guess: guess.confidence)
        if strongest.confidence >= threshold:
            return strongest
    return None


def compare_layout_models(primary: OCRReading | None, secondary: OCRReading | None) -> OCRReading | None:
    if primary is not None and secondary is not None and primary.text != secondary.text:
        return None
    return primary


class Recognizer:
    def __init__(self, models: Path, confidence: float) -> None:
        self.detector = Detector(models / 'detector.npz')
        self.ocr = OCR(models / 'ocr.pt')
        self.verifier = PlateVerifier(models / 'plate_verifier.pt')
        self.two_row_ocr = TwoRowOCR(models / 'ocr_two_row.pt')
        self.confidence = confidence

    def recognize(self, image: np.ndarray, cropped: bool = False, *, recover_tilt: bool = True) -> list[Reading]:
        return [item.reading for item in self.inspect(image, cropped, recover_tilt=recover_tilt)
                if item.reading is not None]

    def inspect(self, image: np.ndarray, cropped: bool = False, *, recover_tilt: bool = True) -> list[Observation]:
        observations = self.inspect_axis_aligned(image, cropped)
        if cropped or not recover_tilt or any(item.reading is not None for item in observations):
            return observations
        recovered = self.inspect_perspective(image)
        return recovered + [item for item in observations if all(iou(item.box, other.box) < .40 for other in recovered)]

    def inspect_axis_aligned(self, image: np.ndarray, cropped: bool) -> list[Observation]:
        if cropped:
            h, w = image.shape[:2]
            if min(h, w) < 12:
                return []
            candidates = [Candidate((0, 0, w, h), 0.)]
        else:
            candidates = [candidate for candidate in self.detector.locate(image, limit=12) if candidate.margin >= -.40]
        visual_scores = self.verifier.score([context_crop(image, candidate.box) for candidate in candidates])
        verified = [(candidate, score) for candidate, score in zip(candidates, visual_scores)
                    if score >= self.verifier.threshold]
        if not verified:
            return []

        # A tight input crop has no surrounding pixels, so compare it with a small inset.
        padding = ((0., 0.), (-.04, -.06)) if cropped else ((0., 0.), *REVIEW_PADDING)
        variants = [context_crop(image, candidate.box, border) for candidate, _ in verified for border in padding]
        guesses = self.ocr.read_evidence(variants)
        two_rows = {index for index, (candidate, _) in enumerate(verified) if is_two_rows(candidate.box)}
        alternate_indices = [index * len(padding) + offset for index in sorted(two_rows) for offset in range(len(padding))]
        alternate = dict(zip(alternate_indices, self.two_row_ocr.read_evidence([variants[index] for index in alternate_indices])))

        ranked = []
        for index, (candidate, visual_score) in enumerate(verified):
            offset = index * len(padding)
            primary = agree_on_plate(guesses[offset:offset + len(padding)], self.confidence)
            independent_match = None
            if index in two_rows:
                specialised = agree_on_plate([alternate[offset + row] for row in range(len(padding))], self.confidence)
                guess = compare_layout_models(specialised, primary)
                independent_match = guess is not None and primary is not None and primary.text == guess.text
            else:
                guess = primary
            reading = (Reading(candidate.box, guess.text, guess.confidence, visual_score, guess.weakest, independent_match)
                       if guess else None)
            rank = .45 * visual_score + .20 * np.clip(candidate.margin, -1., 2.)
            if reading is not None:
                rank += reading.confidence
            ranked.append((rank, Observation(candidate.box, visual_score, reading)))

        selected = []
        for rank, observation in sorted(ranked, key=lambda item: item[0], reverse=True):
            if any(iou(observation.box, existing.box) >= .40 for existing in selected):
                continue
            reading = observation.reading
            if reading is not None and any(other.reading is not None and other.reading.text != reading.text
                                           and abs(other_rank - rank) <= .10 and iou(observation.box, other.box) >= .50
                                           for other_rank, other in ranked):
                observation = Observation(observation.box, observation.visual_score)
            selected.append(observation)
        return selected

    def inspect_perspective(self, image: np.ndarray) -> list[Observation]:
        candidates = locate_perspective(image)
        bases = [rectify(image, candidate) for candidate in candidates]
        visual_scores = self.verifier.score(bases)
        verified = [(candidate, crop, score) for candidate, crop, score in zip(candidates, bases, visual_scores)
                    if score >= max(.90, self.verifier.threshold)]
        variants = [variant for candidate, base, _ in verified
                    for variant in (base, rectify(image, candidate, 1.06), rectify(image, candidate, .95))]
        guesses = self.ocr.read_evidence(variants)
        readings = []
        for index, (candidate, _, visual) in enumerate(verified):
            guess = agree_on_plate(guesses[3 * index:3 * index + 3], max(.80, self.confidence))
            if guess is not None and guess.weakest >= .60:
                readings.append((candidate, Reading(candidate.box, guess.text, guess.confidence, visual, guess.weakest)))

        # Require a separate contour family and a slightly different geometric fit for the same reading.
        supported = [reading for candidate, reading in readings if any(
            candidate.family != other.family and reading.text == other_reading.text
            and iou(reading.box, other_reading.box) >= .55
            and np.linalg.norm(candidate.points - other.points, axis=1).max() >= 1.
            for other, other_reading in readings)]
        selected = []
        for reading in sorted(supported, key=lambda item: (item.confidence, item.visual_score), reverse=True):
            if any(iou(reading.box, item.box) >= .40 for item in selected):
                continue
            conflict = any(reading.text != other.text and iou(reading.box, other.box) >= .50 for other in supported)
            selected.append(Observation(reading.box, reading.visual_score, None if conflict else reading))
        return selected

    def read_crop(self, image: np.ndarray) -> tuple[str, float]:
        height, width = image.shape[:2]
        model = self.two_row_ocr if is_two_rows((0, 0, width, height)) else self.ocr
        reading = model.read_evidence([image])[0]
        return reading.text, reading.confidence


def is_two_rows(box: Box) -> bool:
    return (box[2] - box[0]) / (box[3] - box[1]) < LAYOUT_RATIO


def draw(image: np.ndarray, box: Box, label: str, confirmed: bool = True) -> None:
    x1, y1, x2, y2 = box
    color = (86, 224, 124) if confirmed else (80, 195, 245)
    cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), color, 2)
    scale = max(.42, min(.85, image.shape[1] / 1150))
    (w, h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    tx = min(x1, max(0, image.shape[1] - (w + 8)))
    top = y1 - h - baseline - 8 if y1 > h + baseline + 8 else y1
    cv2.rectangle(image, (tx, top), (tx + w + 8, top + h + baseline + 8), color, cv2.FILLED)
    cv2.putText(image, label, (tx + 4, top + h + 4), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (18, 32, 24), 1, cv2.LINE_AA)
