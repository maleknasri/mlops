import pytest

from model_pipeline import prepare_data, train_model, predict


def test_prepare_data_shapes():
    X_train, X_test, y_train, y_test = prepare_data()
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert len(X_train) > len(X_test)


def test_train_and_predict():
    X_train, X_test, y_train, _ = prepare_data()
    model = train_model(X_train, y_train)
    preds = predict(model, X_test.head(3))
    assert len(preds) == 3


def test_predict_empty_raises():
    with pytest.raises(ValueError):
        predict(None, [])
