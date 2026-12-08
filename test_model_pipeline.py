import pandas as pd
import pytest

import model_pipeline as mp


@pytest.fixture(scope="module")
def data():
    return mp.prepare_data()


@pytest.fixture(scope="module")
def trained(data):
    X_train, _, y_train, _ = data
    return mp.train_model(X_train, y_train)


@pytest.fixture
def tmp_model_path(tmp_path, monkeypatch):
    monkeypatch.setattr(mp, "MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(mp, "MODEL_PATH", str(tmp_path / "models" / "m.pkl"))


# ---------- prepare_data ----------
def test_prepare_data_normal(data):
    X_train, X_test, y_train, y_test = data
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert len(X_train) > len(X_test)


def test_prepare_data_reproducible(data):
    X_train2, _, _, _ = mp.prepare_data()
    assert data[0].equals(X_train2)


# ---------- train_model ----------
def test_train_model_normal(trained):
    assert hasattr(trained, "predict")


def test_train_model_empty_raises():
    with pytest.raises(ValueError):
        mp.train_model(pd.DataFrame(), pd.Series(dtype=int))


# ---------- save_model ----------
def test_save_model_normal(trained, tmp_model_path):
    path = mp.save_model(trained)
    assert path == mp.MODEL_PATH
    assert pd.io.common.file_exists(path)


def test_save_model_creates_missing_dir(trained, tmp_model_path):
    mp.save_model(trained)
    mp.save_model(trained)  # 2e appel : le dossier existe déjà


# ---------- load_model ----------
def test_load_model_normal(trained, data, tmp_model_path):
    mp.save_model(trained)
    loaded = mp.load_model()
    X_test = data[1]
    assert list(loaded.predict(X_test)) == list(trained.predict(X_test))


def test_load_model_missing_raises(tmp_model_path):
    with pytest.raises(FileNotFoundError):
        mp.load_model()


# ---------- evaluate_model ----------
def test_evaluate_model_normal(trained, data):
    _, X_test, _, y_test = data
    results = mp.evaluate_model(trained, X_test, y_test)
    assert 0.0 <= results["accuracy"] <= 1.0
    assert "report" in results


def test_evaluate_model_empty_raises(trained):
    with pytest.raises(ValueError):
        mp.evaluate_model(trained, pd.DataFrame(), pd.Series(dtype=int))


# ---------- predict ----------
def test_predict_normal(trained, data):
    preds = mp.predict(trained, data[1].head(3))
    assert len(preds) == 3


def test_predict_empty_raises(trained):
    with pytest.raises(ValueError):
        mp.predict(trained, pd.DataFrame())


def test_predict_none_raises(trained):
    with pytest.raises(ValueError):
        mp.predict(trained, None)
