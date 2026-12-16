def test_torch_sees_gpu():
    import torch

    assert torch.cuda.is_available()


def test_spacy_models_load():
    import spacy

    assert spacy.load("en_core_web_sm")("Apple hired Tim Cook in California.").ents


def test_load_settings_creates_dirs(tmp_path):
    from edt.config import load_settings

    s = load_settings(tmp_path / "d")
    assert s.files_dir.is_dir()
    assert s.db_path.parent.is_dir()
    assert s.chunk_words == 200 and s.chunk_stride == 150


def test_spacy_model_from_env(tmp_path, monkeypatch):
    from edt.config import load_settings

    monkeypatch.setenv("EDT_SPACY_MODEL", "custom_model")
    assert load_settings(tmp_path).spacy_model == "custom_model"
    monkeypatch.delenv("EDT_SPACY_MODEL")
    assert load_settings(tmp_path).spacy_model == "en_core_web_sm"
