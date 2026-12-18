import numpy as np

from test_easyocr_camera import analyze_camera_frame_once


class FakeTensor:
    def __init__(self, array):
        self.array = np.asarray(array)

    def cpu(self):
        return self

    def numpy(self):
        return self.array


class FakeBoxes:
    def __init__(self, xyxy, confidence):
        self.xyxy = FakeTensor(xyxy)
        self.conf = FakeTensor(confidence)

    def __len__(self):
        return len(self.xyxy.array)


class FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


class FakeModel:
    def __init__(self, boxes):
        self.boxes = boxes
        self.kwargs = None

    def predict(self, **kwargs):
        self.kwargs = kwargs
        return [FakeResult(self.boxes)]


class FakeOCR:
    def __init__(self, number):
        self.number = number
        self.calls = 0

    def readtext(self, image, **kwargs):
        self.calls += 1
        box = [[10, 10], [80, 10], [80, 40], [10, 40]]
        return [(box, self.number, 0.91)] if self.number else []


def test_live_camera_analysis_detects_person_reads_bib_and_keeps_sequence():
    frame = np.zeros((360, 240, 3), dtype=np.uint8)
    model = FakeModel(FakeBoxes([[20, 10, 220, 350]], [0.94]))
    reader = FakeOCR("257")

    result = analyze_camera_frame_once(
        frame,
        sequence_id=123,
        model=model,
        reader=reader,
        confidence=0.25,
        image_size=640,
        device="cpu",
    )

    assert result.sequence_id == 123
    assert result.person_count == 1
    assert result.person_results[0].observation.number == "257"
    assert reader.calls == 1
    assert result.original_bgr.shape == result.annotated_bgr.shape == frame.shape
    assert result.yolo_ms >= 0
    assert result.ocr_total_ms >= 0
    assert model.kwargs["classes"] == [0]


def test_live_camera_analysis_skips_ocr_when_no_person_is_detected():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    model = FakeModel(FakeBoxes([], []))
    reader = FakeOCR("257")

    result = analyze_camera_frame_once(
        frame,
        sequence_id=7,
        model=model,
        reader=reader,
        device="cpu",
    )

    assert result.sequence_id == 7
    assert result.person_count == 0
    assert result.person_results == []
    assert result.ocr_total_ms == 0.0
    assert reader.calls == 0
