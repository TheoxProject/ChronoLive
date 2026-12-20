"""Unit tests for detection model path resolution, device fallback, CLI args, and OCR profile."""

import importlib

import pytest

import config_detection
import detection_coureur
import ocr_engine


def test_resolve_model_path_finds_model_in_models_directory(tmp_path, monkeypatch):
    """Ensure relative model names resolve inside detection/models/."""

    fake_module_dir = tmp_path / "detection"
    fake_models_dir = fake_module_dir / "models"
    fake_model = fake_models_dir / "yolo26s_openvino_model"
    fake_model.mkdir(parents=True)

    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()

    monkeypatch.chdir(other_cwd)
    monkeypatch.setenv("CHRONOLIVE_YOLO_MODEL", "yolo26s_openvino_model")
    monkeypatch.setattr(config_detection, "__file__", str(fake_module_dir / "config_detection.py"))

    importlib.reload(config_detection)
    monkeypatch.setattr(config_detection, "__file__", str(fake_module_dir / "config_detection.py"))

    resolved = config_detection.resolve_model_path()
    assert resolved == fake_model.resolve()


def test_resolve_model_path_supports_explicit_model_spec(tmp_path, monkeypatch):
    """Ensure an explicit model filename resolves inside detection/models/."""

    fake_module_dir = tmp_path / "detection"
    fake_models_dir = fake_module_dir / "models"
    fake_models_dir.mkdir(parents=True)
    explicit_model = fake_models_dir / "yolo26n.pt"
    explicit_model.write_bytes(b"fake-pt")

    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()

    monkeypatch.chdir(other_cwd)
    monkeypatch.setattr(config_detection, "__file__", str(fake_module_dir / "config_detection.py"))

    resolved = config_detection.resolve_model_path("yolo26n.pt")
    assert resolved == explicit_model.resolve()


def test_resolve_yolo_device_falls_back_to_cpu_for_non_openvino_models(tmp_path):
    """Ensure intel:gpu is preserved for OpenVINO IR dirs and falls back to cpu for .pt/.onnx."""

    ov_dir = tmp_path / "yolo26s_openvino_model"
    ov_dir.mkdir()
    (ov_dir / "yolo26s.xml").write_text("<net/>", encoding="utf-8")

    pt_file = tmp_path / "yolo26n.pt"
    pt_file.write_bytes(b"pt")

    onnx_file = tmp_path / "yolo26m.onnx"
    onnx_file.write_bytes(b"onnx")

    assert config_detection.resolve_yolo_device(ov_dir, "intel:gpu") == "intel:gpu"
    assert config_detection.resolve_yolo_device(pt_file, "intel:gpu") == "cpu"
    assert config_detection.resolve_yolo_device(onnx_file, "intel:gpu") == "cpu"
    assert config_detection.resolve_yolo_device(pt_file, "cuda:0") == "cuda:0"


def test_parse_args_accepts_model_and_ocr_model_profile():
    """Ensure detection_coureur CLI accepts --model and --ocr-model-profile."""

    args = detection_coureur._parse_args(
        ["--model", "yolo26m.pt", "--ocr-model-profile", "small"]
    )
    assert args.model == "yolo26m.pt"
    assert args.ocr_model_profile == "small"


def test_create_ocr_engine_forwards_model_profile_and_rejects_invalid(monkeypatch):
    """Ensure create_ocr_engine passes model_profile to RapidOCREngine and validates it."""

    captured = {}

    class FakeRapidOCREngine:
        def __init__(self, *, model_profile="tiny"):
            captured["model_profile"] = model_profile
            self.engine_name = f"rapidocr (openvino · {model_profile})"

    monkeypatch.setattr(ocr_engine, "RapidOCREngine", FakeRapidOCREngine)

    engine, name = ocr_engine.create_ocr_engine(
        preference="rapidocr",
        model_profile="mobile",
    )
    assert captured["model_profile"] == "mobile"
    assert name == "rapidocr (openvino · mobile)"
    assert isinstance(engine, FakeRapidOCREngine)

    with pytest.raises(ValueError):
        ocr_engine.create_ocr_engine(preference="rapidocr", model_profile="invalid")
