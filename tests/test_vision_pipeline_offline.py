"""Fully offline CPU unit tests for ChronoLive's ported ``vision`` package.

Zero network calls, zero model downloads. Every ML backend is exercised either
through pure helper functions or through in-process fakes injected via
``monkeypatch``.
"""

from __future__ import annotations

import importlib.machinery
import importlib.metadata
import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vision.types import (  # noqa: E402
    BBox,
    BibReadEvent,
    Detection,
    OCRResult,
    TrackState,
    resolve_video_path,
)

GRAY = (114, 114, 114)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def make_rider_frame(
    frame_hw: tuple[int, int],
    rider: tuple[int, int, int, int],
    bib: Optional[tuple[int, int, int, int]],
    digits: str = "",
    jersey_bgr: tuple[int, int, int] = (160, 40, 20),
    background: int = 70,
) -> np.ndarray:
    h, w = frame_hw
    frame = np.full((h, w, 3), background, dtype=np.uint8)
    rx1, ry1, rx2, ry2 = rider
    cv2.rectangle(frame, (rx1, ry1), (rx2 - 1, ry2 - 1), jersey_bgr, thickness=-1)
    if bib is not None:
        bx1, by1, bx2, by2 = bib
        cv2.rectangle(frame, (bx1, by1), (bx2 - 1, by2 - 1), (245, 245, 245), thickness=-1)
        if digits:
            bw, bh = bx2 - bx1, by2 - by1
            scale = 1.0
            thick = 2
            (tw, th), _ = cv2.getTextSize(digits, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
            while (tw > bw - 12 or th > bh - 12) and scale > 0.3:
                scale -= 0.05
                (tw, th), _ = cv2.getTextSize(digits, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
            org = (bx1 + (bw - tw) // 2, by1 + (bh + th) // 2)
            cv2.putText(frame, digits, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (15, 15, 15), thick, cv2.LINE_8)
    return frame


def bbox_contains(outer: BBox, inner: tuple[int, int, int, int], tol: float = 0.5) -> bool:
    x1, y1, x2, y2 = inner
    return (
        outer.x1 <= x1 + tol
        and outer.y1 <= y1 + tol
        and outer.x2 >= x2 - tol
        and outer.y2 >= y2 - tol
    )


def make_track(
    track_id: int = 1,
    frame_idx: int = 0,
    confidence: float = 0.9,
    bib_localized: bool = False,
    rider: BBox = BBox(100, 100, 200, 300),
    bottom_history: Optional[list[tuple[int, float, float]]] = None,
) -> TrackState:
    return TrackState(
        track_id=track_id,
        rider_bbox=rider,
        bib_bbox=BBox(rider.x1 + 10, rider.y1 + 60, rider.x2 - 10, rider.y1 + 140),
        confidence=confidence,
        frame_idx=frame_idx,
        hits=1,
        age=1,
        time_since_update=0,
        bib_localized=bib_localized,
        bottom_history=list(bottom_history or []),
    )


def ocr(text: str, conf: float = 0.9, raw: Optional[str] = None) -> OCRResult:
    return OCRResult(text=text, raw_text=raw if raw is not None else text, confidence=conf, latency_ms=1.0)


def _installed_distributions() -> set[str]:
    names: set[str] = set()
    for dist in importlib.metadata.distributions():
        name = (dist.metadata.get("Name") or "").strip().lower().replace("_", "-")
        if name:
            names.add(name)
    return names


def _fake_module(name: str, **attrs: Any) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
    for k, v in attrs.items():
        setattr(mod, k, v)
    return mod


# --------------------------------------------------------------------------------------
# 1. Dependency hygiene & strict lazy imports
# --------------------------------------------------------------------------------------


def test_no_paddlepaddle_installed() -> None:
    installed = _installed_distributions()
    forbidden = {n for n in installed if n.startswith("paddlepaddle")}
    assert not forbidden, f"Forbidden packages installed: {forbidden}"


def test_not_both_onnxruntime_variants_installed() -> None:
    installed = _installed_distributions()
    assert not ({"onnxruntime", "onnxruntime-gpu"} <= installed), (
        "onnxruntime and onnxruntime-gpu must never coexist in the same venv"
    )


@pytest.mark.parametrize(
    "req_file,allow_gpu_ort",
    [
        ("requirements.txt", False),
        ("requirements-vision-cpu.txt", False),
        ("requirements-vision-cuda.txt", True),
        ("requirements-vision-optional.txt", False),
    ],
)
def test_requirements_files_have_no_forbidden_packages(req_file: str, allow_gpu_ort: bool) -> None:
    path = PROJECT_ROOT / req_file
    assert path.exists(), f"{req_file} missing"
    pkgs: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        name = line
        for sep in ("[", "<", ">", "=", "!", "~", ";", " "):
            name = name.split(sep, 1)[0]
        pkgs.add(name.strip().lower().replace("_", "-"))
    assert not {p for p in pkgs if p.startswith("paddlepaddle")}
    assert "easyocr" not in pkgs
    assert not ({"onnxruntime", "onnxruntime-gpu"} <= pkgs)
    if not allow_gpu_ort:
        assert "onnxruntime-gpu" not in pkgs


HEAVY_MODULES = (
    "torch",
    "torchvision",
    "ultralytics",
    "rfdetr",
    "easyocr",
    "rapidocr",
    "rapidocr_onnxruntime",
    "openvino",
    "onnxruntime",
    "timm",
    "pytorch_lightning",
)

LIGHT_VISION_MODULES = (
    "vision",
    "vision.types",
    "vision.appearance",
    "vision.availability",
    "vision.dataset_logger",
    "vision.bib_localizer",
    "vision.preprocess",
    "vision.tracking",
    "vision.consensus",
    "vision.detectors",
    "vision.detectors.base",
    "vision.detectors.yolo_detector",
    "vision.detectors.rfdetr_detector",
    "vision.ocr",
    "vision.ocr.base",
    "vision.ocr.parseq_backend",
    "vision.ocr.rapidocr_backend",
    "vision.pipeline",
    "vision.sources",
    "vision.worker",
    "vision.review",
)


def test_vision_modules_are_lazy() -> None:
    code = (
        "import importlib, json, sys\n"
        f"mods = {list(LIGHT_VISION_MODULES)!r}\n"
        f"heavy = {list(HEAVY_MODULES)!r}\n"
        "for m in mods:\n"
        "    importlib.import_module(m)\n"
        "print(json.dumps(sorted(h for h in heavy if h in sys.modules)))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    leaked = json.loads(proc.stdout.strip().splitlines()[-1])
    assert leaked == [], f"Heavy modules imported at module import time: {leaked}"


def test_flask_app_startup_imports_zero_ml_or_cv_modules() -> None:
    # Note: pre-existing openpyxl (imported by exports/excel.py) opportunistically
    # imports numpy if present; verify zero ML/CV/WebSocket modules are pulled by app.
    forbidden = list(HEAVY_MODULES) + ["cv2", "scipy", "websockets"]
    code = (
        "import json, sys, app\n"
        f"forbidden = {forbidden!r}\n"
        "print(json.dumps(sorted(m for m in forbidden if m in sys.modules)))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    leaked = json.loads(proc.stdout.strip().splitlines()[-1])
    assert leaked == [], f"Flask startup pulled heavy modules: {leaked}"


def test_registries_complete_without_easyocr() -> None:
    from vision.detectors import LIST_DETECTORS, create_detector
    from vision.ocr import LIST_OCR_ENGINES, create_ocr_backend

    assert LIST_DETECTORS == (
        "yolo26n",
        "yolo26s",
        "yolo11n",
        "yolo26n_openvino",
        "yolo26s_openvino",
        "yolo11n_openvino",
        "rfdetr_nano",
        "rfdetr_small",
    )
    assert LIST_OCR_ENGINES == ("rapidocr_openvino", "rapidocr_onnx", "parseq_tiny", "parseq")
    assert "easyocr" not in LIST_OCR_ENGINES
    for name in LIST_DETECTORS:
        det = create_detector(name)
        assert det.name == name
    for name in LIST_OCR_ENGINES:
        eng = create_ocr_backend(name)
        assert eng.name == name
    with pytest.raises(ValueError):
        create_detector("not_a_detector")
    with pytest.raises(ValueError):
        create_ocr_backend("easyocr")


def test_yolo26_never_aliased_to_yolo11() -> None:
    from vision.detectors.yolo_detector import YOLOBibDetector

    for variant in ("yolo26n", "yolo26s", "yolo11n", "yolo26n_openvino", "yolo26s_openvino", "yolo11n_openvino"):
        det = YOLOBibDetector(variant=variant)
        base = variant.replace("_openvino", "")
        assert Path(det._base_weight_name).stem == base
        assert det.license == "AGPL-3.0"
        assert det.runtime == ("openvino" if variant.endswith("_openvino") else det.runtime)


def test_unloaded_detector_refuses_to_run() -> None:
    from vision.detectors.yolo_detector import YOLOBibDetector

    det = YOLOBibDetector(variant="yolo26n")
    with pytest.raises(RuntimeError):
        det.detect(np.zeros((32, 32, 3), dtype=np.uint8))


# --------------------------------------------------------------------------------------
# 2. Paths & BBox math
# --------------------------------------------------------------------------------------


def test_resolve_video_path_both_directions(tmp_path: Path) -> None:
    (tmp_path / "videoIA.mp4").write_bytes(b"\x00")
    assert resolve_video_path(tmp_path / "video_ia.mp4").name == "videoIA.mp4"
    other = tmp_path / "other"
    other.mkdir()
    (other / "video_ia.mp4").write_bytes(b"\x00")
    assert resolve_video_path(other / "videoIA.mp4").name == "video_ia.mp4"
    assert not resolve_video_path(tmp_path / "missing" / "video_ia.mp4").exists()


def test_bbox_properties_and_crop_from() -> None:
    b = BBox(10.0, 20.0, 50.0, 100.0)
    assert b.width == 40.0 and b.height == 80.0 and b.area == 3200.0
    assert b.center == (30.0, 60.0)
    assert b.bottom_center == (30.0, 100.0)
    c = BBox(-15.0, -5.0, 700.0, 500.0).clamp(640, 480)
    assert c.to_xyxy() == (0.0, 0.0, 640.0, 480.0)
    frame = np.arange(100 * 120 * 3, dtype=np.uint32).reshape(100, 120, 3).astype(np.uint8)
    assert np.array_equal(BBox(10, 20, 30, 60).crop_from(frame), frame[20:60, 10:30])
    assert BBox(200, 200, 300, 300).crop_from(frame).size == 0


# --------------------------------------------------------------------------------------
# 3. Lower-back ROI extraction
# --------------------------------------------------------------------------------------

RIDER = (500, 100, 700, 600)


@pytest.mark.parametrize(
    "bib_rect",
    [
        (535, 300, 615, 370),
        (585, 300, 665, 370),
        (560, 310, 640, 380),
    ],
)
def test_auto_roi_localizes_offcenter_bib_without_clipping(bib_rect: tuple[int, int, int, int]) -> None:
    from vision.preprocess import extract_lower_back_bib_roi

    frame = make_rider_frame((720, 1280), RIDER, bib_rect, digits="4807")
    bbox, localized = extract_lower_back_bib_roi(frame, BBox(*map(float, RIDER)), bib_side="auto")
    assert localized is True
    assert bbox_contains(bbox, bib_rect)
    bw, bh = bib_rect[2] - bib_rect[0], bib_rect[3] - bib_rect[1]
    assert bbox.width <= bw * 1.4 and bbox.height <= bh * 1.4


@pytest.mark.parametrize(
    "side,fracs",
    [
        ("auto", (0.04, 0.08, 0.96, 0.62)),
        ("left", (0.02, 0.08, 0.58, 0.62)),
        ("center", (0.20, 0.08, 0.80, 0.62)),
        ("right", (0.42, 0.08, 0.98, 0.62)),
    ],
)
def test_roi_fallback_without_bib(side: str, fracs: tuple[float, float, float, float]) -> None:
    from vision.preprocess import extract_lower_back_bib_roi

    frame = make_rider_frame((720, 1280), RIDER, None)
    rider_bbox = BBox(*map(float, RIDER))
    bbox, localized = extract_lower_back_bib_roi(frame, rider_bbox, bib_side=side)  # type: ignore[arg-type]
    assert localized is False
    expected = (
        RIDER[0] + fracs[0] * rider_bbox.width,
        RIDER[1] + fracs[1] * rider_bbox.height,
        RIDER[0] + fracs[2] * rider_bbox.width,
        RIDER[1] + fracs[3] * rider_bbox.height,
    )
    assert bbox.to_xyxy() == pytest.approx(expected, abs=1e-6)


# --------------------------------------------------------------------------------------
# 4. Letterboxing & YOLO OpenVINO decoder
# --------------------------------------------------------------------------------------


def test_letterbox_exact_gray_and_unletterbox_roundtrip() -> None:
    from vision.preprocess import letterbox_image, unletterbox_bbox

    img = np.full((100, 200, 3), 255, dtype=np.uint8)
    out, scale, (pl, pt) = letterbox_image(img, target_size=(640, 640))
    assert out.shape == (640, 640, 3) and scale == pytest.approx(3.2) and (pl, pt) == (0, 160)
    assert np.all(out[:160] == GRAY) and np.all(out[480:] == GRAY)
    orig = BBox(128.0, 144.0, 768.0, 648.0)
    _, s, pad = letterbox_image(np.zeros((720, 1280, 3), dtype=np.uint8), (640, 640))
    lb = BBox(orig.x1 * s + pad[0], orig.y1 * s + pad[1], orig.x2 * s + pad[0], orig.y2 * s + pad[1])
    assert unletterbox_bbox(lb, s, pad, 1280, 720).to_xyxy() == pytest.approx(orig.to_xyxy(), abs=1e-6)


def test_yolo_detector_uses_letterbox_114_and_unletterbox(monkeypatch: pytest.MonkeyPatch) -> None:
    import vision.detectors.yolo_detector as yd

    calls: dict[str, Any] = {}
    real_lb = yd.letterbox_image

    def spy_lb(image_bgr, target_size=(640, 640), color=(114, 114, 114)):
        calls["target_size"] = tuple(target_size)
        calls["color"] = tuple(color)
        return real_lb(image_bgr, target_size=target_size, color=color)

    monkeypatch.setattr(yd, "letterbox_image", spy_lb)
    rider = (500, 100, 700, 600)
    frame = make_rider_frame((720, 1280), rider, (560, 310, 640, 380), digits="59")
    scale = 640 / 1280
    pad_top = (640 - 360) // 2
    lb_rider = [rider[0] * scale, rider[1] * scale + pad_top, rider[2] * scale, rider[3] * scale + pad_top]

    det = yd.YOLOBibDetector(variant="yolo26n_openvino", imgsz=640)
    out_e2e = np.array([[*lb_rider, 0.88, 0.0], [10, 10, 20, 20, 0.95, 2.0]], dtype=np.float32)[None]
    det._ov_compiled = lambda inputs: {"out": out_e2e}
    det._ov_output = "out"
    det._ov_mode = True
    det._loaded = True
    dets = det.detect(frame)
    assert calls["target_size"] == (640, 640) and calls["color"] == GRAY
    assert len(dets) == 1
    assert dets[0].rider_bbox is not None
    assert dets[0].rider_bbox.to_xyxy() == pytest.approx(tuple(map(float, rider)), abs=1e-3)
    assert dets[0].bib_localized is True


# --------------------------------------------------------------------------------------
# 5. Sharpness gate & preprocessing
# --------------------------------------------------------------------------------------


def _textured_crop(h: int = 60, w: int = 90, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    crop = np.full((h, w, 3), 240, dtype=np.uint8)
    cv2.putText(crop, "73", (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (10, 10, 10), 3)
    return cv2.subtract(crop, rng.integers(0, 20, size=crop.shape, dtype=np.uint8))


def test_sharpness_gate_rate_cap_and_peak_override() -> None:
    from vision.preprocess import SharpnessGate, compute_laplacian_sharpness

    gate = SharpnessGate(min_sharpness=1.0, peak_override_ratio=1.25)
    crop = _textured_crop()
    for fps in (24.0, 30.0, 60.0):
        gate.reset()
        runs = sum(1 for i in range(int(fps * 4)) if gate.should_run_ocr(7, crop, i / fps)[0])
        assert 10.0 <= runs / 4.0 <= 15.0

    gate.reset()
    soft = cv2.GaussianBlur(crop, (0, 0), 1.6)
    assert compute_laplacian_sharpness(crop) >= 1.25 * compute_laplacian_sharpness(soft)
    assert gate.should_run_ocr(3, soft, 0.0)[0] is True
    assert gate.should_run_ocr(3, crop, 1.0 / 24.0)[2] == "peak_override"


def test_preprocess_bib_crop_clahe_sharpen_letterbox() -> None:
    from vision.preprocess import PreprocessConfig, compute_laplacian_sharpness, preprocess_bib_crop

    crop = _textured_crop(20, 30)
    out = preprocess_bib_crop(crop)
    assert out.shape == (64, 128, 3)
    assert np.all(out[:, :16] == GRAY) and np.all(out[:, -16:] == GRAY)
    big = _textured_crop(80, 120)
    soft = cv2.GaussianBlur(big, (0, 0), 1.2)
    sharp = preprocess_bib_crop(soft, PreprocessConfig(enable_letterbox=False, enable_clahe=False, enable_sharpen=True))
    assert compute_laplacian_sharpness(sharp) > compute_laplacian_sharpness(soft)


# --------------------------------------------------------------------------------------
# 6. ByteTrack & expiry reporting
# --------------------------------------------------------------------------------------


def _det(x1: float, y1: float, w: float = 120.0, h: float = 300.0, conf: float = 0.9) -> Detection:
    rider = BBox(x1, y1, x1 + w, y1 + h)
    bib = BBox(x1 + 20, y1 + 100, x1 + w - 20, y1 + 180)
    return Detection(bbox=bib, confidence=conf, class_id=0, class_name="person", rider_bbox=rider)


def test_bytetrack_continuity_occlusion_and_expiry_ids() -> None:
    from vision.tracking import ByteTrackTracker

    tr = ByteTrackTracker(track_buffer=5)
    for f in range(6):
        st = tr.update([_det(100 + 6 * f, 60)], f, f / 24.0)
        assert len(st) == 1
    tid = st[0].track_id
    # Short occlusion keeps track alive (no expiry)
    for f in range(6, 10):
        assert tr.update([], f, f / 24.0) == []
        assert tr.pop_expired_track_ids() == []
    # 2 more unseen frames exceed track_buffer=5 -> expired ID reported once
    tr.update([], 10, 10 / 24.0)
    tr.update([], 11, 11 / 24.0)
    assert tr.pop_expired_track_ids() == [tid]
    assert tr.pop_expired_track_ids() == []


# --------------------------------------------------------------------------------------
# 7. PARSeq true -inf logit masking & RapidOCR recognition-only flags
# --------------------------------------------------------------------------------------

CHARSET = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!?#"
ITOS = ["[E]"] + list(CHARSET) + ["[B]", "[P]"]


def test_parseq_digit_logit_mask_numpy_and_torch() -> None:
    from vision.ocr.parseq_backend import apply_digit_logit_mask, build_digit_logit_mask

    mask = build_digit_logit_mask(ITOS, eos_id=0)
    assert {ITOS[i] for i in np.nonzero(mask)[0]} == set("0123456789") | {"[E]"}
    logits = np.zeros((2, 3, len(ITOS)), dtype=np.float32)
    logits[..., ITOS.index("a")] = 100.0
    logits[..., ITOS.index("7")] = 1.0
    masked = apply_digit_logit_mask(logits, mask)
    assert np.all(np.isneginf(masked[..., ~mask]))
    assert np.all(np.argmax(masked, axis=-1) == ITOS.index("7"))

    torch = pytest.importorskip("torch")
    t_logits = torch.zeros((1, len(ITOS)))
    t_logits[0, ITOS.index("z")] = 50.0
    t_logits[0, ITOS.index("3")] = 2.0
    t_masked = apply_digit_logit_mask(t_logits, mask)
    probs = torch.softmax(t_masked, dim=-1)
    assert torch.all(probs[0, torch.as_tensor(~mask)] == 0.0)
    assert int(torch.argmax(probs[0])) == ITOS.index("3")


def test_rapidocr_recognition_only_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    import enum
    import vision.ocr.rapidocr_backend as rb

    class EngineType(enum.Enum):
        ONNXRUNTIME = "onnxruntime"
        OPENVINO = "openvino"

    class OCRVersion(enum.Enum):
        PPOCRV6 = "PP-OCRv6"

    class ModelType(enum.Enum):
        TINY = "tiny"

    class LangRec(enum.Enum):
        EN = "en"

    inits: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []

    class FakeOutput:
        txts = ("08",)
        scores = (0.93,)

    class FakeRapidOCR:
        def __init__(self, params=None, **kw):
            inits.append(dict(params or {}))

        def __call__(self, img, **kwargs):
            calls.append(kwargs)
            return FakeOutput()

    fake = _fake_module(
        "rapidocr",
        RapidOCR=FakeRapidOCR,
        EngineType=EngineType,
        OCRVersion=OCRVersion,
        ModelType=ModelType,
        LangRec=LangRec,
        __version__="3.x-fake",
    )
    monkeypatch.setitem(sys.modules, "rapidocr", fake)
    monkeypatch.setattr(rb.RapidOCRBackend, "is_available", lambda self: (True, None))
    for engine, enum_val in (("onnxruntime", EngineType.ONNXRUNTIME), ("openvino", EngineType.OPENVINO)):
        inits.clear()
        calls.clear()
        be = rb.RapidOCRBackend(engine_type=engine)
        assert be.load().status == "available"
        p = inits[0]
        assert p["Global.use_det"] is False and p["Global.use_cls"] is False and p["Global.use_rec"] is True
        assert p["Rec.engine_type"] is enum_val
        res = be.read(np.full((48, 160, 3), 220, dtype=np.uint8))
        assert calls[-1]["use_det"] is False and calls[-1]["use_cls"] is False and calls[-1]["use_rec"] is True
        assert res.text == "08" and res.confidence == pytest.approx(0.93)


# --------------------------------------------------------------------------------------
# 8. Consensus, start-list boost, finish-line interpolation, & pipeline
# --------------------------------------------------------------------------------------


def test_consensus_weight_start_list_leading_zeros_and_crossing() -> None:
    from vision.consensus import TrackConsensus

    cons = TrackConsensus(start_list={"007", "21"}, start_list_boost=1.35, finish_line_y=327.0)
    v = cons.add_vote(make_track(1, 0, confidence=0.8, bib_localized=True), ocr("007", 0.9), 120.0, 0.0)
    assert v is not None and v.text == "007"
    assert v.weight == pytest.approx((120.0 / 200.0) * 0.8 * 0.9 * 1.15)

    # Soft boost flips close unlisted vote, never drops strongly supported unlisted rider
    cons2 = TrackConsensus(start_list={"21"}, start_list_boost=1.35)
    cons2.add_vote(make_track(1, 0, confidence=1.0), ocr("27", 1.0), 80.0, 0.0)
    cons2.add_vote(make_track(1, 1, confidence=1.0), ocr("21", 0.8), 80.0, 0.04)
    assert cons2.get_event(1).bib_number == "21"
    assert cons2.get_event(1).in_start_list is True
    for f in range(3):
        cons2.add_vote(make_track(2, f, confidence=0.9), ocr("999", 0.9), 150.0, f / 24.0)
    ev2 = cons2.get_event(2)
    assert ev2.bib_number == "999" and ev2.in_start_list is False and ev2.status == "confirmed"

    # Linear finish-line crossing interpolation
    c_line = TrackConsensus(finish_line_y=0.5)
    hist: list[tuple[int, float, float]] = []
    for f in range(6):
        bottom = 300.0 + 10.0 * f
        hist.append((f, f / 24.0, bottom))
        t = make_track(frame_idx=f, rider=BBox(100.0, bottom - 200.0, 180.0, bottom), bottom_history=hist)
        c_line.update_track_sighting(t, f / 24.0, frame_height=654)
        c_line.add_vote(t, ocr("64", 0.9), 100.0, f / 24.0, frame_height=654)
    ev_line = c_line.get_event(1)
    assert ev_line.crossing_frame == 3
    assert ev_line.crossing_ts_s == pytest.approx((2 + 0.7) / 24.0)
    assert ev_line.best_frame_ts_s is not None


def test_pipeline_process_frame_and_run_video_offline(tmp_path: Path) -> None:
    from vision.consensus import TrackConsensus
    from vision.pipeline import BibCapturePipeline

    class FakeDet:
        name = "fake_det"
        runtime = "numpy"
        license = "MIT"

        def detect(self, frame_bgr):
            from vision.preprocess import extract_lower_back_bib_roi

            hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
            ys, xs = np.nonzero((hsv[:, :, 1] > 120) & (hsv[:, :, 2] > 100))
            if xs.size < 500:
                return []
            rider = BBox(float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
            bib, loc = extract_lower_back_bib_roi(frame_bgr, rider, bib_side="auto")
            return [Detection(bbox=bib, confidence=0.9, class_id=0, class_name="person", rider_bbox=rider, bib_localized=loc)]

    class FakeOCR:
        name = "fake_ocr"

        def read(self, crop_bgr):
            assert crop_bgr.shape == (64, 128, 3)
            return OCRResult(text="58", raw_text="58", confidence=0.92, latency_ms=0.2)

    video = tmp_path / "synthetic.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (640, 360))
    if not writer.isOpened():
        pytest.skip("mp4v VideoWriter unavailable")
    for f in range(30):
        dx = 4 * f
        writer.write(make_rider_frame((360, 640), (200 + dx, 40, 340 + dx, 320), (235 + dx, 165, 295 + dx, 215), digits="58"))
    writer.release()

    pipe = BibCapturePipeline(FakeDet(), FakeOCR(), consensus=TrackConsensus(finish_line_y=320.0))
    res = pipe.run_video(video, warmup_frames=3)
    assert res.frame_count == 30
    assert res.track_count == 1
    assert res.events[0].bib_number == "58"
    assert res.events[0].votes_count == res.ocr_calls_total
    assert 1 <= len(res.top_crops[res.events[0].track_id]) <= 5


# --------------------------------------------------------------------------------------
# 9. Crouched torso, tilted deskew, white jersey, memory, det fallback & gating
# --------------------------------------------------------------------------------------


def test_high_torso_crouched_cyclist_bib_localized() -> None:
    from vision.preprocess import localize_bib_in_torso

    # Bib sits at y = 0.14..0.30 of rider box (previously sliced at y = 0.28).
    rider = (500, 100, 700, 500)
    bib = (555, 156, 645, 220)
    frame = make_rider_frame((720, 1280), rider, bib, digits="42")
    res = localize_bib_in_torso(frame, BBox(*map(float, rider)), bib_side="auto")
    assert res.localized is True
    assert res.source == "cv"
    assert bbox_contains(res.bib_bbox, bib, tol=4.0)


@pytest.mark.parametrize("tilt_deg", [-25.0, 25.0])
def test_tilted_bib_localized_and_deskewed(tilt_deg: float) -> None:
    from vision.preprocess import extract_and_deskew_bib_crop, localize_bib_in_torso

    frame = np.full((500, 700, 3), 65, dtype=np.uint8)
    rider = (200, 60, 480, 440)
    cv2.rectangle(frame, (rider[0], rider[1]), (rider[2], rider[3]), (160, 45, 20), -1)

    # Render an upright white bib patch with crisp digits, then rotate by -tilt_deg
    # (OpenCV +angle is CCW, so -25 rotates CW so top edge slopes down-right by +25°).
    cx, cy = 340, 200
    bib_w, bib_h = 100, 72
    bib_layer = np.zeros_like(frame)
    bib_mask = np.zeros((500, 700), dtype=np.uint8)
    x1, y1 = cx - bib_w // 2, cy - bib_h // 2
    x2, y2 = x1 + bib_w, y1 + bib_h
    cv2.rectangle(bib_layer, (x1, y1), (x2, y2), (245, 245, 245), -1)
    cv2.putText(bib_layer, "42", (x1 + 16, y2 - 18), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (15, 15, 15), 4)
    cv2.rectangle(bib_mask, (x1, y1), (x2, y2), 255, -1)

    M = cv2.getRotationMatrix2D((cx, cy), -tilt_deg, 1.0)
    rot_layer = cv2.warpAffine(bib_layer, M, (700, 500), flags=cv2.INTER_LINEAR)
    rot_mask = cv2.warpAffine(bib_mask, M, (700, 500), flags=cv2.INTER_NEAREST)
    frame[rot_mask > 127] = rot_layer[rot_mask > 127]

    res = localize_bib_in_torso(frame, BBox(*map(float, rider)), bib_side="auto")
    assert res.localized is True
    assert res.source == "cv"
    assert res.angle_deg == pytest.approx(tilt_deg, abs=6.0)

    deskewed = extract_and_deskew_bib_crop(frame, res.bib_bbox, quad=res.quad, angle_deg=res.angle_deg)
    assert deskewed.size > 0
    # After deskewing, the white bib region should align nearly horizontally (angle close to 0°).
    gray_d = cv2.cvtColor(deskewed, cv2.COLOR_BGR2GRAY)
    white_mask = (gray_d > 180).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    assert cnts
    biggest = max(cnts, key=cv2.contourArea)
    from vision.preprocess import _normalize_oriented_rect

    _, _, _, _, post_angle, _ = _normalize_oriented_rect(cv2.minAreaRect(biggest))
    assert abs(post_angle) <= 7.0


def test_white_jersey_ink_cluster_fallback() -> None:
    from vision.preprocess import localize_bib_in_torso

    # Bright white jersey matches bib white, so Cue A merges them -> Cue B ink cluster catches digits.
    rider = (400, 80, 620, 480)
    bib = (465, 165, 555, 225)
    frame = make_rider_frame(
        (600, 1000),
        rider,
        bib,
        digits="89",
        jersey_bgr=(240, 240, 240),
        background=50,
    )
    res = localize_bib_in_torso(frame, BBox(*map(float, rider)), bib_side="auto")
    assert res.localized is True
    assert res.source == "cv"
    # On a solid white jersey there is no visible outer border, so Cue B tightly wraps the digits + margin.
    cx, cy = res.bib_bbox.center
    assert bib[0] <= cx <= bib[2] and bib[1] <= cy <= bib[3]
    assert res.bib_bbox.width >= 50.0 and res.bib_bbox.height >= 28.0
    assert res.bib_bbox.width <= (bib[2] - bib[0]) * 1.4 and res.bib_bbox.height <= (bib[3] - bib[1]) * 1.4


def test_track_bib_memory_ema_and_expiration() -> None:
    from vision.bib_localizer import TrackBibMemory

    mem = TrackBibMemory(ema_alpha=0.5, max_stale_frames=3)
    rider = BBox(100, 100, 300, 500)
    bib = BBox(160, 180, 240, 240)
    search = BBox(108, 132, 292, 348)
    mem.update(7, rider, bib, angle_deg=12.0, score=0.9, frame_idx=10)

    # Fresh missed frame returns source="mem" shifted with rider.
    rider_shifted = BBox(120, 100, 320, 500)
    pred = mem.predict(7, rider_shifted, frame_idx=12, img_w=1000, img_h=700, search_bbox=search)
    assert pred is not None and pred.source == "mem" and pred.localized is True
    assert pred.bib_bbox.x1 == pytest.approx(180.0, abs=1.0)
    assert pred.angle_deg == pytest.approx(12.0, abs=0.5)

    # Stale after max_stale_frames=3 -> returns None.
    assert mem.predict(7, rider_shifted, frame_idx=14, img_w=1000, img_h=700, search_bbox=search) is None


def test_hybrid_localizer_invokes_text_det_only_on_miss_and_handles_disabled() -> None:
    from vision.bib_localizer import HybridBibLocalizer
    from vision.preprocess import BibLocalizationResult

    calls = {"det": 0}

    class FakeTextDet:
        unavailable_reason = None

        def localize(self, frame_bgr, search_bbox, rider_bbox, track_id, timestamp_s):
            calls["det"] += 1
            return BibLocalizationResult(
                bib_bbox=BBox(150, 170, 230, 230),
                search_bbox=search_bbox,
                localized=True,
                source="det",
                score=0.85,
                angle_deg=10.0,
            )

        def drop(self, track_id):
            pass

        def reset(self):
            pass

        def close(self):
            pass

    frame = np.full((600, 800, 3), 60, dtype=np.uint8)
    loc = HybridBibLocalizer(enable_text_det_fallback=True, text_det_localizer=FakeTextDet())

    # When CV already localized, fallback detector MUST NOT be called.
    t_hit = make_track(1, frame_idx=0, bib_localized=True)
    t_hit.bib_loc_source = "cv"
    r1 = loc.refine_track(frame, t_hit, 0, 0.0)
    assert r1.source == "cv" and calls["det"] == 0

    # When CV misses on a brand-new track with no memory, fallback detector IS called.
    t_miss = make_track(2, frame_idx=1, bib_localized=False)
    r2 = loc.refine_track(frame, t_miss, 1, 0.1)
    assert r2.source == "det" and r2.localized is True and calls["det"] == 1

    # When fallback is disabled, unlocalized track returns source="none".
    loc.set_enable_text_det_fallback(False)
    t_miss2 = make_track(3, frame_idx=2, bib_localized=False)
    r3 = loc.refine_track(frame, t_miss2, 2, 0.2)
    assert r3.source == "none" and r3.localized is False and calls["det"] == 1
    assert loc.stats()["cv"] == 1 and loc.stats()["det"] == 1 and loc.stats()["miss"] == 1


def test_pipeline_skips_unlocalized_ocr_and_isolates_fallback_crop() -> None:
    from vision.consensus import TrackConsensus
    from vision.pipeline import BibCapturePipeline

    ocr_calls = {"n": 0}

    class UnlocDet:
        name = "unloc_det"

        def detect(self, frame_bgr):
            return [
                Detection(
                    bbox=BBox(120, 140, 260, 280),
                    confidence=0.9,
                    class_id=0,
                    class_name="person",
                    rider_bbox=BBox(100, 100, 280, 460),
                    bib_localized=False,
                    bib_loc_source="none",
                )
            ]

    class CountingOCR:
        name = "count_ocr"

        def read(self, crop_bgr):
            ocr_calls["n"] += 1
            return OCRResult(text="99", raw_text="99", confidence=0.9, latency_ms=0.1)

    cons = TrackConsensus()
    pipe = BibCapturePipeline(UnlocDet(), CountingOCR(), consensus=cons, skip_unlocalized_ocr=True)
    frame = np.full((600, 800, 3), 80, dtype=np.uint8)
    rec = pipe.process_frame(frame, 0, 0.0)
    assert ocr_calls["n"] == 0
    assert rec["tracks"][0]["gate_reason"] == "bib_not_localized"
    # Track with 0 localized crops retains 1 torso fallback crop for commissaire review.
    fb_crops = cons.get_top_crops(1, k=5)
    assert len(fb_crops) == 1 and fb_crops[0].get("is_fallback") is True
    # Once a real localized vote crop is added, fallback crop is NOT mixed into top-5 thumbnails.
    cons.add_vote(make_track(1, 1, bib_localized=True), ocr("42", 0.9), 150.0, 0.04, crop_bgr=np.full((40, 60, 3), 240, dtype=np.uint8))
    real_crops = cons.get_top_crops(1, k=5)
    assert len(real_crops) == 1 and not real_crops[0].get("is_fallback")


# --------------------------------------------------------------------------------------
# 10. Compute device parameter (auto / gpu / cpu) & OpenVINO cache
# --------------------------------------------------------------------------------------


def test_normalize_compute_device_and_torch_cpu_override(monkeypatch: pytest.MonkeyPatch) -> None:
    from vision.types import normalize_compute_device, select_torch_device

    assert normalize_compute_device(None) == "auto"
    assert normalize_compute_device("") == "auto"
    assert normalize_compute_device("AUTO") == "auto"
    assert normalize_compute_device("cuda") == "gpu"
    assert normalize_compute_device("GPU") == "gpu"
    assert normalize_compute_device("cpu") == "cpu"
    with pytest.raises(ValueError):
        normalize_compute_device("tpu")

    # Even if CUDA is available, explicit cpu MUST return "cpu".
    fake_torch = _fake_module(
        "torch",
        cuda=_fake_module(
            "cuda",
            is_available=lambda: True,
            get_device_properties=lambda _idx: types.SimpleNamespace(total_memory=4 * 1024**3),
            set_per_process_memory_fraction=lambda _f, device=0: None,
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert select_torch_device("cpu") == "cpu"
    assert select_torch_device("gpu") == "cuda"
    assert select_torch_device("auto") == "cuda"


def test_yolo_openvino_device_mapping_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vision.detectors.yolo_detector as yd

    ov_dir = tmp_path / "yolo26n_openvino_model"
    ov_dir.mkdir()
    (ov_dir / "yolo26n.xml").write_text("<net/>", encoding="utf-8")

    state: dict[str, Any] = {"avail": ["CPU", "GPU"], "compiled_with": [], "props": []}

    class FakeCore:
        @property
        def available_devices(self):
            return state["avail"]

        def set_property(self, props):
            state["props"].append(dict(props))

        def read_model(self, _path):
            return object()

        def compile_model(self, _model, device_name):
            state["compiled_with"].append(device_name)
            return types.SimpleNamespace(output=lambda _i: "out0")

    monkeypatch.setitem(sys.modules, "openvino", _fake_module("openvino", Core=FakeCore))

    # gpu -> GPU + CACHE_DIR set
    det_gpu = yd.YOLOBibDetector("yolo26n_openvino", weights_dir=tmp_path, device="gpu")
    st_gpu = det_gpu.load()
    assert st_gpu.status == "available" and st_gpu.device == "gpu"
    assert state["compiled_with"][-1] == "GPU"
    assert any("CACHE_DIR" in p and ".ov_cache" in p["CACHE_DIR"] for p in state["props"])

    # auto with GPU present -> AUTO
    det_auto = yd.YOLOBibDetector("yolo26n_openvino", weights_dir=tmp_path, device="auto")
    st_auto = det_auto.load()
    assert st_auto.status == "available" and st_auto.device == "auto"
    assert state["compiled_with"][-1] == "AUTO"

    # cpu -> CPU even when GPU is present
    det_cpu = yd.YOLOBibDetector("yolo26n_openvino", weights_dir=tmp_path, device="cpu")
    st_cpu = det_cpu.load()
    assert st_cpu.status == "available" and st_cpu.device == "cpu"
    assert state["compiled_with"][-1] == "CPU"

    # gpu when GPU absent -> graceful fallback to CPU with reason
    state["avail"] = ["CPU"]
    det_fb = yd.YOLOBibDetector("yolo26n_openvino", weights_dir=tmp_path, device="gpu")
    st_fb = det_fb.load()
    assert st_fb.status == "available" and st_fb.device == "cpu"
    assert st_fb.reason is not None and "CPU" in st_fb.reason


def test_rapidocr_onnx_gpu_parameter(monkeypatch: pytest.MonkeyPatch) -> None:
    import enum
    import vision.ocr.rapidocr_backend as rb

    class EngineType(enum.Enum):
        ONNXRUNTIME = "onnxruntime"
        OPENVINO = "openvino"

    class OCRVersion(enum.Enum):
        PPOCRV6 = "PP-OCRv6"

    class ModelType(enum.Enum):
        TINY = "tiny"

    inits: list[dict[str, Any]] = []

    class FakeRapidOCR:
        def __init__(self, params=None, **_kw):
            inits.append(dict(params or {}))

    monkeypatch.setitem(
        sys.modules,
        "rapidocr",
        _fake_module("rapidocr", RapidOCR=FakeRapidOCR, EngineType=EngineType, OCRVersion=OCRVersion, ModelType=ModelType, __version__="3.x"),
    )
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        _fake_module("onnxruntime", get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]),
    )
    monkeypatch.setattr(rb.RapidOCRBackend, "is_available", lambda self: (True, None))

    be_gpu = rb.RapidOCRBackend(engine_type="onnxruntime", device="gpu")
    st_gpu = be_gpu.load()
    assert st_gpu.status == "available" and st_gpu.device == "cuda"
    assert inits[-1]["EngineConfig.onnxruntime.use_cuda"] is True
    assert inits[-1]["Global.use_det"] is False and inits[-1]["Global.use_rec"] is True

    be_cpu = rb.RapidOCRBackend(engine_type="onnxruntime", device="cpu")
    st_cpu = be_cpu.load()
    assert st_cpu.status == "available" and st_cpu.device == "cpu"
    assert inits[-1]["EngineConfig.onnxruntime.use_cuda"] is False
