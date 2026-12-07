def normalize_plate(text: str) -> str:
    """Ignore visual separators without changing any letters or digits."""
    return ''.join(char.upper() for char in text if char.isascii() and char.isalnum())


UNIQUE_FIELDS = ('plate', 'appearances', 'first_frame', 'last_frame', 'start_s', 'end_s', 'track_ids')


def unique_plates(events: list[dict]) -> list[dict]:
    """Group confirmed appearances by exact normalized plate within one video."""
    grouped = {}
    confirmed = (event for event in events if event.get('status') == 'confirmed')
    for event in sorted(confirmed, key=lambda row: (row['first_frame'], row['track_id'])):
        plate = normalize_plate(event['plate'])
        if not plate:
            continue
        if plate not in grouped:
            grouped[plate] = dict(plate=plate, appearances=0,
                                  first_frame=event['first_frame'], last_frame=event['last_frame'],
                                  start_s=event['start_s'], end_s=event['end_s'], track_ids=[])
        row = grouped[plate]
        row['appearances'] += 1
        if event['last_frame'] > row['last_frame']:
            row['last_frame'] = event['last_frame']
            row['end_s'] = event['end_s']
        row['track_ids'].append(str(event['track_id']))
    return [dict(row, track_ids=';'.join(row['track_ids'])) for row in grouped.values()]
