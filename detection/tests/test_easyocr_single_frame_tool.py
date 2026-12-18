import numpy as np
import pytest

from test_easyocr_frame import analyze_single_frame, detect_person_boxes


class FakeTensor:
    def __init__(self, array):
        self.array = np.asarray(array)

    def cpu(self):
        return self

    def numpy(self):
        return self.array


class FakeBoxes:
    def __init__(self, xyxy, conf):
        self.xyxy = FakeTensor(xyxy)
        self.conf = FakeTensor(conf)

    def __len__(self):
        return len(self.xyxy.array)


class FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


class FakeModel:
    def __init__(self, results):
        self.results = results
        self.kwargs = None

    def predict(self, **kwargs):
        self.kwargs = kwargs
        return self.results


class FakeOCR:
    def __init__(self, results):
        self.results = results
        self.calls = 0
        self.kwargs = None

    def readtext(self, image, **kwargs):
        self.calls += 1
        self.kwargs = kwargs
        return self.results


def ocr_result(text, confidence=0.95):
    box = [[10, 10], [100, 10], [100, 45], [10, 45]]
    return (box, text, confidence)


def test_single_frame_person_detection_uses_person_class_and_configured_device():
    model = FakeModel([
        FakeResult(FakeBoxes([[20, 10, 180, 290]], [0.91]))
    ])
    frame = np.zeros((320, 240, 3), dtype=np.uint8)

    people, elapsed = detect_person_boxes(
        frame, model, confidence=0.28, image_size=640, device="cpu"
    )

    assert len(people) == 1
    assert people[0][0] == (20.0, 10.0, 180.0, 290.0)
    assert people[0][1] == pytest.approx(0.91)
    assert model.kwargs["classes"] == [0]
    assert model.kwargs["device"] == "cpu"
    assert elapsed >= 0


def test_single_frame_runs_ocr_once_and_returns_number_for_annotation():
    frame = np.full((320, 240, 3), 120, dtype=np.uint8)
    reader = FakeOCR([ocr_result("123", 0.88)])

    annotated, results, total_ocr_ms = analyze_single_frame(
        frame, reader, [((20, 10, 220, 310), 0.91)]
    )

    assert annotated.shape == frame.shape
    assert len(results) == 1
    assert results[0].observation.number == "123"
    assert results[0].observation.confidence == pytest.approx(0.88)
    assert reader.calls == 1
    assert reader.kwargs["allowlist"] == "0123456789"
    assert results[0].ocr_ms >= 0
    assert total_ocr_ms >= 0


def test_no_text_is_displayed_as_unread_and_not_guessed():
    frame = np.full((320, 240, 3), 120, dtype=np.uint8)
    reader = FakeOCR([])

    annotated, results, _ = analyze_single_frame(
        frame, reader, [((20, 10, 220, 310), 0.91)]
    )

    assert annotated.shape == frame.shape
    assert len(results) == 1
    assert results[0].observation.number is None
    assert results[0].observation.confidence == 0.0
