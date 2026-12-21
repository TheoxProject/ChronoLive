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
    "vision.availability",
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
        ("auto", (0.10, 0.28, 0.90, 0.74)),
        ("left", (0.04, 0.30, 0.58, 0.74)),
        ("center", (0.22, 0.30, 0.78, 0.74)),
        ("right", (0.42, 0.30, 0.96, 0.74)),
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
