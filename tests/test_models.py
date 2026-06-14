import pytest

from whisperx_project import models


def test_registry_has_all_eight():
    expected = {"tiny", "base", "small", "medium", "large-v1", "large-v2", "large-v3", "large-v3-turbo"}
    assert set(models.MODEL_REGISTRY) == expected


def test_default_model_exists():
    assert models.DEFAULT_MODEL in models.MODEL_REGISTRY


def test_list_models_count():
    infos = models.list_models()
    assert len(infos) == 8
    assert all(isinstance(i, models.ModelInfo) for i in infos)


def test_get_model_valid():
    assert models.get_model("large-v3").key == "large-v3"


def test_get_model_invalid():
    with pytest.raises(KeyError):
        models.get_model("nope")


def test_is_downloaded_validates_key():
    with pytest.raises(KeyError):
        models.is_downloaded("nope")
