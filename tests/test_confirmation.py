import unittest

from alpr.counting import unique_plates
from alpr.ocr import OCRReading
from alpr.pipeline import Observation, Reading, agree_on_plate, compare_layout_models
from alpr.review import review_decision, reviewed_plates
from alpr.video import Track, Tracker


BOX = (10, 10, 110, 45)
PLATE = '29A12345'
OTHER = '29A12346'


def observation(text=PLATE, box=BOX):
    reading = Reading(box, text, .97, .99, .85) if text else None
    return Observation(box, .99, reading)


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.tracker = Tracker(expire_frames=16, min_hits=3)

    def test_absent_input_has_no_events_or_overlays(self):
        self.tracker.update(0, [])
        self.assertEqual(self.tracker.results(25), ([], [], {}))

    def test_ocr_consensus_rejects_one_confident_guess(self):
        readings = [OCRReading(PLATE, .96, .85), OCRReading(OTHER, .89, .76), OCRReading('BAO TRI', .99, .90)]
        self.assertIsNone(agree_on_plate(readings, .70))

    def test_ocr_consensus_can_recover_from_a_bad_initial_crop(self):
        readings = [OCRReading(OTHER, .95, .85), OCRReading(PLATE, .69, .53), OCRReading(PLATE, .82, .60)]
        self.assertEqual(agree_on_plate(readings, .70).text, PLATE)

    def test_credible_conflict_between_ocr_models_requires_review(self):
        original = OCRReading(PLATE, .92, .78)
        second = OCRReading(OTHER, .93, .81)
        self.assertIsNone(compare_layout_models(original, second))
        self.assertEqual(compare_layout_models(original, original), original)

    def test_conflicting_ocr_is_never_published(self):
        for frame, text in enumerate([PLATE, PLATE, OTHER, PLATE, OTHER]):
            self.tracker.update(frame * 3, [observation(text)])
        events, review, overlays = self.tracker.results(25)
        self.assertFalse(events)
        self.assertEqual(review[0]['reason'], 'conflicting_reads')
        self.assertNotIn('plate', review[0])
        self.assertTrue(all(PLATE not in caption and OTHER not in caption and not approved
                            for at_frame in overlays.values() for _, caption, approved in at_frame))

    def test_short_burst_and_unreadable_track_are_not_counted(self):
        for index in range(3):
            self.tracker.update(index, [observation(), observation(None, (200, 15, 300, 60))])
        events, review, _ = self.tracker.results(25)
        self.assertFalse(events)
        self.assertEqual({row['reason'] for row in review}, {'short_span', 'insufficient_reads'})

    def test_one_weak_character_does_not_vote_even_with_high_mean_ocr(self):
        weak = Observation(BOX, .99, Reading(BOX, PLATE, .99, .99, .49))
        for frame in (0, 3, 6, 9, 12):
            self.tracker.update(frame, [weak])
        events, review, _ = self.tracker.results(25)
        self.assertFalse(events)
        self.assertEqual(review[0]['reason'], 'weak_characters')
        self.assertEqual(review[0]['weak_reads'], 5)

    def test_two_row_read_requires_second_ocr_for_video_count(self):
        one_model = Observation(BOX, .99, Reading(BOX, PLATE, .99, .99, .89, False))
        for frame in (0, 3, 6, 9, 12):
            self.tracker.update(frame, [one_model])
        events, review, _ = self.tracker.results(25)
        self.assertFalse(events)
        self.assertEqual(review[0]['reason'], 'second_ocr_missing')

    def test_blurry_frame_does_not_override_clear_matching_evidence(self):
        weak_wrong = Observation(BOX, .99, Reading(BOX, OTHER, .96, .99, .49))
        for index, item in enumerate([observation(), weak_wrong, observation(None), observation(), observation()]):
            self.tracker.update(index * 3, [item])
        events, review, _ = self.tracker.results(25)
        self.assertFalse(review)
        self.assertEqual([row['plate'] for row in events], [PLATE])

    def test_single_strong_ocr_read_can_only_be_reviewed(self):
        self.tracker.update(0, [observation()])
        events, review, _ = self.tracker.results(25)
        self.assertFalse(events)
        self.assertEqual(review[0]['reason'], 'insufficient_reads')
        self.assertEqual(unique_plates(review), [])

    def test_returning_plate_counts_once_and_applies_final_overlay(self):
        for frame in (0, 3, 6, 30, 33, 36):
            self.tracker.update(frame, [observation()])
        events, review, overlays = self.tracker.results(25)
        self.assertFalse(review)
        self.assertEqual(len(events), 2)
        plates = unique_plates(events)
        self.assertEqual([(row['plate'], row['appearances']) for row in plates], [(PLATE, 2)])
        self.assertIn(PLATE, overlays[0][0][1])

    def test_review_count_uses_only_explicit_human_decisions(self):
        for frame in (0, 3, 6, 30, 33, 36):
            self.tracker.update(frame, [observation()])
        events, _, _ = self.tracker.results(25)
        self.assertEqual(reviewed_plates(events, {}), [])
        decisions = {'1': review_decision('1', 'accepted', '29-A 123.46'),
                     '2': review_decision('2', 'rejected', PLATE)}
        self.assertEqual([row['plate'] for row in reviewed_plates(events, decisions)], [OTHER])
        with self.assertRaises(ValueError):
            review_decision('1', 'accepted', '29A?1234')

    def test_adjacent_conflicting_fragments_are_held_for_review(self):
        first, second = Track(1, BOX, 0, 0), Track(2, BOX, 12, 12)
        for frame in (0, 3, 6):
            first.add(frame, observation())
        for frame in (12, 15, 18):
            second.add(frame, observation(OTHER))
        self.tracker.finished.extend([first, second])
        events, review, _ = self.tracker.results(25)
        self.assertFalse(events)
        self.assertEqual([row['reason'] for row in review], ['conflicting_tracks', 'conflicting_tracks'])


if __name__ == '__main__':
    unittest.main()
