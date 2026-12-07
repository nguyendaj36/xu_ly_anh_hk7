import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2

from .data import Box, iou
from .pipeline import Observation, Recognizer, draw


DEFAULT_MIN_HITS = 3
MIN_AGREEMENT = .80
MIN_OBSERVATION_SUPPORT = .25
MIN_CONFIRMATION_SECONDS = .10
MIN_VOTE_CONFIDENCE = .80
MIN_VOTE_SYMBOL = .60


@dataclass
class Vote:
    first_frame: int
    last_frame: int
    hits: int = 0
    total_confidence: float = 0.
    best_frame: int = 0
    best_confidence: float = -1.

    def add(self, frame: int, confidence: float) -> None:
        self.last_frame = frame
        self.hits += 1
        self.total_confidence += confidence
        if confidence > self.best_confidence:
            self.best_frame = frame
            self.best_confidence = confidence


@dataclass
class Track:
    id: int
    box: Box
    first_frame: int
    last_frame: int
    votes: dict[str, Vote] = field(default_factory=dict)
    history: list[tuple[int, Box]] = field(default_factory=list)
    weak_reads: int = 0
    uncorroborated_reads: int = 0
    best_weak_frame: tuple[float, int] | None = None

    def add(self, frame: int, observation: Observation) -> None:
        self.last_frame = frame
        self.box = observation.box
        self.history.append((frame, self.box))
        reading = observation.reading
        if reading is not None:
            weak_character = reading.confidence < MIN_VOTE_CONFIDENCE or reading.weakest_symbol < MIN_VOTE_SYMBOL
            if weak_character or reading.independent_match is False:
                self.weak_reads += 1
                self.uncorroborated_reads += int(reading.independent_match is False)
                if self.best_weak_frame is None or reading.confidence > self.best_weak_frame[0]:
                    self.best_weak_frame = reading.confidence, frame
                return
            if reading.text not in self.votes:
                self.votes[reading.text] = Vote(frame, frame)
            self.votes[reading.text].add(frame, reading.confidence)

    def winner(self) -> tuple[str, Vote | None]:
        return max(self.votes.items(), key=lambda item: (item[1].hits, item[1].total_confidence), default=('', None))

    def check(self, min_hits: int, min_span: int) -> tuple[str, Vote | None, str]:
        plate, vote = self.winner()
        if vote is None and self.uncorroborated_reads:
            return plate, vote, 'second_ocr_missing'
        if vote is None and self.weak_reads:
            return plate, vote, 'weak_characters'
        if vote is None or vote.hits < min_hits:
            return plate, vote, 'insufficient_reads'
        if vote.hits / sum(other.hits for other in self.votes.values()) < MIN_AGREEMENT:
            return plate, vote, 'conflicting_reads'
        if vote.hits / len(self.history) < MIN_OBSERVATION_SUPPORT:
            return plate, vote, 'insufficient_support'
        if vote.last_frame - vote.first_frame < min_span:
            return plate, vote, 'short_span'
        return plate, vote, ''


class Tracker:
    def __init__(self, expire_frames: int, min_hits: int) -> None:
        self.expire_frames = expire_frames
        self.min_hits = min_hits
        self.active: list[Track] = []
        self.finished: list[Track] = []
        self.next_id = 1

    def update(self, frame: int, observations: list[Observation]) -> None:
        alive = []
        for track in self.active:
            if frame - track.last_frame > self.expire_frames:
                self.finished.append(track)
            else:
                alive.append(track)
        self.active = alive
        pairs = []
        for track in self.active:
            for index, observation in enumerate(observations):
                overlap = iou(track.box, observation.box)
                same_text = observation.reading is not None and track.winner()[0] == observation.reading.text
                if overlap >= (.12 if same_text else .30):
                    pairs.append((overlap + .30 * same_text, track.id, index, track))

        used_tracks, used_observations = set(), set()
        for _, track_id, index, track in sorted(pairs, key=lambda pair: pair[:3], reverse=True):
            if track_id in used_tracks or index in used_observations:
                continue
            track.add(frame, observations[index])
            used_tracks.add(track_id)
            used_observations.add(index)
        for index, observation in enumerate(observations):
            if index not in used_observations:
                track = Track(self.next_id, observation.box, frame, frame)
                track.add(frame, observation)
                self.active.append(track)
                self.next_id += 1

    def results(self, fps: float) -> tuple[list[dict], list[dict], dict[int, list[tuple]]]:
        tracks = sorted(self.finished + self.active, key=lambda track: track.id)
        span = math.ceil(MIN_CONFIRMATION_SECONDS * fps)
        checks = {track.id: track.check(self.min_hits, span) for track in tracks}
        conflicts = adjacent_conflicts(tracks, checks, self.expire_frames)
        confirmed, review = [], []
        overlays = {}
        for track in tracks:
            text, vote, reason = checks[track.id]
            if track.id in conflicts:
                reason = 'conflicting_tracks'
            if vote is None and not track.weak_reads and len(track.history) < 2:
                continue  # Keep a single credible OCR read for review, but discard isolated visual proposals.
            if vote is not None:
                review_frame, review_box = next(item for item in track.history if item[0] == vote.best_frame)
            elif track.best_weak_frame is not None:
                review_frame, review_box = next(item for item in track.history if item[0] == track.best_weak_frame[1])
            else:
                review_frame, review_box = track.history[len(track.history) // 2]
            row = dict(track_id=track.id, first_frame=track.first_frame, last_frame=track.last_frame,
                       start_s=round(track.first_frame / fps, 3), end_s=round(track.last_frame / fps, 3),
                       matching_reads=vote.hits if vote else 0, observations=len(track.history),
                       weak_reads=track.weak_reads, uncorroborated_reads=track.uncorroborated_reads,
                       agreement=round(vote.hits / sum(other.hits for other in track.votes.values()), 4) if vote else 0.,
                       evidence_first_frame=vote.first_frame if vote else '', evidence_last_frame=vote.last_frame if vote else '',
                       review_frame=review_frame, **dict(zip(('x1', 'y1', 'x2', 'y2'), review_box)))
            if reason:
                review.append(dict(row, status='needs_review', reason=reason))
                caption = f'#{track.id} CHUA XAC NHAN'
            else:
                confidence = round(vote.total_confidence / vote.hits, 4)
                confirmed.append(dict(row, plate=text, confidence=confidence, status='confirmed'))
                caption = f'#{track.id} {text}'
            for frame, box in track.history:
                overlays.setdefault(frame, []).append((box, caption, not reason))
        return confirmed, review, overlays


def adjacent_conflicts(tracks: list[Track], checks: dict, max_gap: int) -> set[int]:
    """Hold nearby disagreeing fragments for review without merging distinct identifiers."""
    recent = []
    conflicts = set()
    for current in tracks:
        current_text, _, reason = checks[current.id]
        if reason:
            continue
        recent = [track for track in recent if current.first_frame - track.last_frame <= max_gap]
        for previous in recent:
            if current.first_frame <= previous.last_frame or iou(previous.box, current.history[0][1]) < .40:
                continue
            previous_text = checks[previous.id][0]
            if len(current_text) == len(previous_text) and sum(a != b for a, b in zip(current_text, previous_text)) == 1:
                conflicts.update((previous.id, current.id))
        recent.append(current)
    return conflicts


def process_video(source: Path, output: Path, recognizer: Recognizer, stride: int, min_hits: int,
                  progress: Callable[[int, int], None] | None = None):
    if not source.is_file():
        raise ValueError(f'Không tìm thấy video {source}')
    if source.resolve() == output.resolve():
        raise ValueError('Hãy chọn đầu ra khác tệp video gốc.')
    if stride < 1 or min_hits < 2:
        raise ValueError('Bước khung phải từ 1 và mỗi lượt phải có ít nhất 2 lần đọc.')
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError(f'Không mở được video {source}')
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        estimated_total = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        total = int(estimated_total) if math.isfinite(estimated_total) and estimated_total > 0 else 0
        tracker = Tracker(max(stride * 2, round(fps * .65)), min_hits)
        frames = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frames % stride == 0:
                tracker.update(frames, recognizer.inspect(frame, recover_tilt=False))
            frames += 1
            if progress is not None and (frames == 1 or frames % 8 == 0):
                progress(frames, max(frames, total) * 2 if total else 0)
            elif progress is None and frames % 300 == 0:
                print(f'Đã rà soát {frames} khung hình.', flush=True)
    finally:
        capture.release()
    if not frames:
        raise ValueError(f'Video không có khung hình đọc được: {source}')
    if total and total - frames > max(3, round(total * .02)):
        raise ValueError(f'Video đọc thiếu khung hình ({frames}/{total}). Không chốt kết quả từ clip lỗi.')

    confirmed, review, overlays = tracker.results(fps)
    render_video(source, output, fps, frames, stride, overlays, progress)
    return frames, fps, confirmed, review


def render_video(source: Path, output: Path, fps: float, frames: int, stride: int, overlays: dict,
                 progress: Callable[[int, int], None] | None) -> None:
    capture = cv2.VideoCapture(str(source))
    writer = None
    temporary = None
    try:
        if not capture.isOpened():
            raise ValueError(f'Không mở lại được video để ghi kết quả: {source}')
        if progress is not None:
            progress(frames, frames * 2)
        for frame_index in range(frames):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f'Luồng video thay đổi hoặc bị lỗi tại khung {frame_index}.')
            for box, caption, confirmed in overlays.get(frame_index - frame_index % stride, ()):
                draw(frame, box, caption, confirmed)
            h, w = frame.shape[:2]
            if h % 2 or w % 2:
                frame = cv2.copyMakeBorder(frame, 0, h % 2, 0, w % 2, cv2.BORDER_REPLICATE)
                h, w = frame.shape[:2]
            if writer is None:
                output.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(prefix='alpr_', suffix='.mp4', dir=output.parent, delete=False) as handle:
                    temporary = Path(handle.name)
                writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                if not writer.isOpened():
                    raise ValueError(f'Không mở được bộ ghi video MP4 tại {output.parent}')
            writer.write(frame)
            if progress is not None and (frame_index + 1) % 8 == 0:
                progress(frames + frame_index + 1, frames * 2)
        if capture.read()[0]:
            raise ValueError('Video đã thay đổi trong khi xử lý.')
        writer.release()
        writer = None
        if not temporary.stat().st_size:
            raise ValueError('Đầu ra video rỗng.')
        os.replace(temporary, output)
        if progress is not None:
            progress(frames * 2, frames * 2)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if temporary is not None:
            temporary.unlink(missing_ok=True)
