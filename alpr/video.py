import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from .data import Box, iou
from .pipeline import Reading, Recognizer, draw


@dataclass
class Track:
    id: int
    box: Box
    first_frame: int
    last_frame: int
    votes: dict[str, tuple[int, float]] = field(default_factory=dict)

    def add(self, frame: int, reading: Reading) -> None:
        self.last_frame = frame
        self.box = reading.box
        count, total = self.votes.get(reading.text, (0, 0.0))
        self.votes[reading.text] = count + 1, total + reading.confidence

    def winner(self) -> tuple[str, int, float]:
        text, (count, total) = max(self.votes.items(), key=lambda item: item[1])
        return text, count, total / count


class Tracker:
    def __init__(self, expire_frames: int, min_hits: int) -> None:
        self.expire_frames = expire_frames
        self.min_hits = min_hits
        self.active: list[Track] = []
        self.finished: list[Track] = []
        self.next_id = 1

    def update(self, frame: int, readings: list[Reading]) -> None:
        alive = []
        for track in self.active:
            if frame - track.last_frame > self.expire_frames:
                self.finished.append(track)
            else:
                alive.append(track)
        self.active = alive
        pairs = []
        for track in self.active:
            for index, reading in enumerate(readings):
                overlap = iou(track.box, reading.box)
                same_text = track.winner()[0] == reading.text
                if overlap >= (.15 if same_text else .32):
                    pairs.append((overlap + .30 * same_text, track.id, index, track))

        used_tracks, used_readings = set(), set()
        for _, track_id, index, track in sorted(pairs, key=lambda pair: pair[:3], reverse=True):
            if track_id in used_tracks or index in used_readings:
                continue
            track.add(frame, readings[index])
            used_tracks.add(track_id)
            used_readings.add(index)
        for index, reading in enumerate(readings):
            if index not in used_readings:
                track = Track(self.next_id, reading.box, frame, frame)
                track.add(frame, reading)
                self.active.append(track)
                self.next_id += 1

    def draw(self, image: np.ndarray, frame: int, stride: int) -> None:
        for track in self.active:
            if frame - track.last_frame < stride * 2:
                text, hits, _ = track.winner()
                confirmed = hits >= self.min_hits
                label = f'#{track.id} {text}' if confirmed else f'#{track.id} ...'
                draw(image, track.box, label, confirmed)

    def events(self, fps: float) -> list[dict]:
        events = []
        for track in sorted(self.finished + self.active, key=lambda track: track.id):
            text, hits, confidence = track.winner()
            if hits >= self.min_hits:
                events.append(dict(track_id=track.id, plate=text,
                                   first_frame=track.first_frame, last_frame=track.last_frame,
                                   start_s=round(track.first_frame / fps, 3), end_s=round(track.last_frame / fps, 3),
                                   matching_reads=hits, confidence=round(confidence, 4)))
        return events


def process_video(source: Path, output: Path, recognizer: Recognizer, stride: int, min_hits: int):
    if not source.is_file():
        raise ValueError(f'Không tìm thấy video {source}')
    if source.resolve() == output.resolve():
        raise ValueError('Hãy chọn đầu ra khác tệp video gốc.')
    capture = cv2.VideoCapture(str(source))
    writer = None
    temporary = None
    try:
        if not capture.isOpened():
            raise ValueError(f'Không mở được video {source}')
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        tracker = Tracker(max(stride * 2, round(fps * .65)), min_hits)
        frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % stride == 0:
                tracker.update(frame_index, recognizer.recognize(frame))
            tracker.draw(frame, frame_index, stride)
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
            frame_index += 1
            if frame_index % 300 == 0:
                print(f'Đã xử lý {frame_index} khung hình.', flush=True)
        if not frame_index or writer is None or temporary is None:
            raise ValueError(f'Video không có khung hình đọc được: {source}')
        writer.release()
        writer = None
        if not temporary.stat().st_size:
            raise ValueError('Đầu ra video rỗng.')
        os.replace(temporary, output)
        return frame_index, fps, tracker.events(fps)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if temporary is not None:
            temporary.unlink(missing_ok=True)
