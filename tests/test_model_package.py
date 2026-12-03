"""Test zapisu i odczytu pakietu modelu."""

import pandas as pd

from asi_project.data import encode_target, normalize_input
from asi_project.model import build_baseline_pipeline
from asi_project.model_package import (
    load_model_package,
    predict_model_package,
    save_model_package,
)


def test_model_package_roundtrip(
    toy_frame,
    toy_contract,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("WANDB_MODE", "disabled")

    data = normalize_input(toy_frame)
    X = data[["num", "cat"]]
    y = encode_target(data["label"], toy_contract.positive_class)

    model = build_baseline_pipeline(
        numeric_features=["num"],
        categorical_features=["cat"],
    )
    model.fit(X, y)

    package_dir = save_model_package(
        model=model,
        package_dir=tmp_path / "model",
        model_name="test_model",
        model_type="LogisticRegression",
        allowed_features=["num", "cat"],
        target_column="label",
        positive_class="yes",
        metrics={"f1": 0.5},
        data_fingerprint="test-fingerprint",
    )

    loaded_model, metadata = load_model_package(package_dir)

    assert loaded_model is not None
    assert metadata["package_version"] == "1.0"
    assert metadata["allowed_features"] == ["num", "cat"]
    assert (package_dir / "model.joblib").exists()
    assert (package_dir / "metadata.json").exists()

    single_record = pd.DataFrame(
        {
            "num": [5.0],
            "cat": [" a "],
        }
    )
    prediction = predict_model_package(
        package_dir,
        single_record,
    )

    assert len(prediction) == 1
    assert prediction[0] in {0, 1}
