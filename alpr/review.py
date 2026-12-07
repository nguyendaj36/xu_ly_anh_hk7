import re

from .counting import unique_plates
from .pipeline import plausible


DECISION_FIELDS = ('track_id', 'decision', 'plate')


def review_decision(track_id: str, decision: str, plate: str = '') -> dict:
    if decision not in {'accepted', 'rejected'}:
        raise ValueError('Lựa chọn đối chiếu không hợp lệ.')
    normalized = re.sub(r'[.\s-]+', '', plate.upper()) if decision == 'accepted' else ''
    if decision == 'accepted' and not plausible(normalized):
        raise ValueError('Hãy nhập đủ chuỗi biển số nhìn thấy trên ảnh, gồm cả chữ và số.')
    return dict(track_id=track_id, decision=decision, plate=normalized)


def reviewed_plates(rows: list[dict], decisions: dict[str, dict]) -> list[dict]:
    accepted = []
    for row in rows:
        decision = decisions.get(str(row['track_id']))
        if decision is None or decision['decision'] != 'accepted':
            continue
        decision = review_decision(str(row['track_id']), 'accepted', decision['plate'])
        accepted.append(dict(track_id=int(row['track_id']), plate=decision['plate'], status='confirmed',
                             first_frame=int(row['first_frame']), last_frame=int(row['last_frame']),
                             start_s=float(row['start_s']), end_s=float(row['end_s'])))
    return unique_plates(accepted)
