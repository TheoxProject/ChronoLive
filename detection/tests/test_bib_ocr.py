import cv2
import numpy as np
import pytest

from detection_coureur import BibTrackHistory
from traitement_images import extract_bib_roi, read_bib_number


class FakeOCR:
    def __init__(self, results):
        self.results = results
        self.calls = 0
        self.last_kwargs = None

    def readtext(self, image, **kwargs):
        self.calls += 1
        self.last_kwargs = kwargs
        return self.results


def ocr_result(text, confidence=0.95, box=None):
    if box is None:
        box = [[10, 10], [120, 10], [120, 48], [10, 48]]
    return (box, text, confidence)


def test_extracts_upper_torso_region_for_bib_reading():
    image = np.zeros((300, 200, 3), dtype=np.uint8)
    roi = extract_bib_roi(image, (10, 10, 190, 290))
    assert roi is not None
    assert roi.shape[1] < 180
    assert roi.shape[0] < 280
    assert roi.size > 0


def test_invalid_or_tiny_person_region_has_no_bib_roi():
    image = np.zeros((30, 30, 3), dtype=np.uint8)
    assert extract_bib_roi(image, (10, 10, 12, 14)) is None


def test_reads_numeric_bib_and_limits_ocr_to_digits():
    image = np.full((240, 240, 3), 90, dtype=np.uint8)
    fake_ocr = FakeOCR([ocr_result("1234", 0.91)])
    observation = read_bib_number(image, (35, 15, 180, 220), fake_ocr)
    assert observation.number == "1234"
    assert observation.confidence == pytest.approx(0.91)
    assert fake_ocr.last_kwargs["allowlist"] == "0123456789"
    assert fake_ocr.last_kwargs["paragraph"] is False
    assert fake_ocr.last_kwargs["decoder"] == "greedy"
    assert fake_ocr.last_kwargs["batch_size"] == 1
    assert fake_ocr.last_kwargs["workers"] == 0
    assert fake_ocr.last_kwargs["text_threshold"] == pytest.approx(0.5)
    assert fake_ocr.last_kwargs["low_text"] == pytest.approx(0.3)
    assert fake_ocr.last_kwargs["link_threshold"] == pytest.approx(0.3)
    assert fake_ocr.last_kwargs["mag_ratio"] == pytest.approx(1.0)


def test_ignores_low_confidence_and_non_numeric_candidates():
    image = np.full((240, 240, 3), 90, dtype=np.uint8)
    fake_ocr = FakeOCR([
        ocr_result("135", 0.21),
        ocr_result("ABC", 0.99),
        ocr_result("123456789", 0.99),
    ])
    observation = read_bib_number(image, (35, 15, 180, 220), fake_ocr)
    assert observation.number is None
    assert observation.confidence == 0.0


def test_prefers_highest_confidence_complete_number_as_in_legacy_pipeline():
    image = np.full((240, 240, 3), 90, dtype=np.uint8)
    fake_ocr = FakeOCR([
        ocr_result("12", 0.77),
        ocr_result("348", 0.75),
    ])
    observation = read_bib_number(image, (35, 15, 180, 220), fake_ocr)
    assert observation.number == "12"
    assert observation.confidence == pytest.approx(0.77)


def test_bib_history_requires_repeated_consistent_readings():
    history = BibTrackHistory()
    assert history.add("123", 0.90, 1_000_000)[1] is False
    number, stable, confidence = history.add("123", 0.88, 2_000_000)
    assert number == "123"
    assert stable is False
    number, stable, confidence = history.add("123", 0.92, 3_000_000)
    assert number == "123"
    assert stable is True
    assert confidence == pytest.approx((0.90 + 0.88 + 0.92) / 3)


def test_wrong_single_reading_does_not_overwrite_stable_majority():
    history = BibTrackHistory()
    for sequence in range(3):
        number, stable, _ = history.add("123", 0.90, sequence + 1)
    assert stable and number == "123"
    number, stable, _ = history.add("128", 0.95, 4)
    assert stable and number == "123"


def test_high_confidence_candidate_beats_longer_weak_candidate():
    image = np.full((240, 240, 3), 90, dtype=np.uint8)
    fake_ocr = FakeOCR([
        ocr_result("12345", 0.36),
        ocr_result("789", 0.94),
    ])
    observation = read_bib_number(image, (35, 15, 180, 220), fake_ocr)
    assert observation.number == "789"
