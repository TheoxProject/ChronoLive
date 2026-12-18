"""Unit tests for detection model path resolution."""

import importlib

import config_detection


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
