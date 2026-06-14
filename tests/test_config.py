from whisperx_project import config


def test_paths_exist():
    assert config.PROJECT_ROOT.exists()
    assert config.MODELS_DIR.exists()
    assert config.MODELS_ASR.exists()
    assert config.MODELS_HF.exists()
    assert config.TRANSCRIPTS_DIR.exists()


def test_models_asr_under_models():
    assert config.MODELS_ASR.parent == config.MODELS_DIR
    assert config.MODELS_HF.parent == config.MODELS_DIR


def test_default_compute_type():
    assert config.default_compute_type("cuda") == "float16"
    assert config.default_compute_type("cpu") == "int8"


def test_detect_device_cpu_explicit():
    assert config.detect_device("cpu") == "cpu"


def test_load_hf_token(monkeypatch):
    monkeypatch.setenv("hf_token_read_only", "hf_test123")
    assert config.load_hf_token() == "hf_test123"


def test_load_hf_token_missing(monkeypatch):
    monkeypatch.delenv("hf_token_read_only", raising=False)
    assert config.load_hf_token() is None
