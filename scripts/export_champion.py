import json
import os
from pathlib import Path
import shutil
from typing import Any

import mlflow
from mlflow import MlflowClient
import numpy as np
import pandas as pd

from app.ml.scorer import InsuranceScorer

MODEL_NAME = os.environ["MLFLOW_MODEL_NAME"]
OUT_DIR = Path(os.environ.get("MODEL_BUNDLE_DIR", "model_bundle"))

MLFLOW_TO_DTYPE = {
    "long": "int64",
    "integer": "int32",
    "double": "float64",
    "float": "float32",
    "boolean": "bool",
    "string": "string",
    "datetime": "datetime64[ns]",
    "binary": "bytes",
}


def _to_json_scalar(val: Any) -> Any:
    return val.item() if isinstance(val, np.generic) else val


def _load_input_example_df(pyfunc_model: mlflow.pyfunc.PyFuncModel, features: list[str]) -> pd.DataFrame | None:
    example = getattr(pyfunc_model, "input_example", None)
    if example is None:
        return None
    df = example.copy() if isinstance(example, pd.DataFrame) else pd.DataFrame(example)
    if all(f in df.columns for f in features):
        return df[features].copy()
    return df


def _extract_source_dtypes(
    pyfunc_model: mlflow.pyfunc.PyFuncModel,
    features: list[str],
    categories: dict[str, list[Any]],
    input_example: pd.DataFrame | None,
) -> dict[str, str]:
    dtypes: dict[str, str] = {}

    input_schema = pyfunc_model.metadata.get_input_schema()
    if input_schema is not None:
        for col in input_schema.inputs:
            if col.name:
                type_name = getattr(col.type, "name", None)
                dtypes[col.name] = MLFLOW_TYPE_MAP_GET(type_name, col.type)

    if input_example is not None:
        for feat in features:
            if feat not in dtypes and feat in input_example.columns:
                dt = input_example[feat].dtype
                if dt == object or isinstance(dt, pd.StringDtype) or isinstance(dt, pd.CategoricalDtype):
                    dtypes[feat] = "string"
                else:
                    dtypes[feat] = str(dt)

    for feat in features:
        if feat not in dtypes:
            dtypes[feat] = "string" if feat in categories else "float64"

    return {feat: dtypes[feat] for feat in features}


def MLFLOW_TYPE_MAP_GET(type_name: str | None, col_type: Any) -> str:
    if type_name in MLFLOW_TO_DTYPE:
        return MLFLOW_TO_DTYPE[type_name]
    if hasattr(col_type, "to_numpy"):
        return str(col_type.to_numpy())
    return "object"


def _build_synthetic_parity_df(
    features: list[str],
    categories: dict[str, list[Any]],
    feature_types: dict[str, str],
    n_rows: int = 5,
) -> pd.DataFrame:
    columns: dict[str, pd.Series] = {}

    for feat in features:
        dtype = feature_types[feat]

        if feat in categories:
            cats = categories[feat]
            if dtype in ("string", "object", "category"):
                vals = []
                for i in range(n_rows):
                    if i == 0:
                        vals.append(None)
                    elif i == 1:
                        vals.append("__UNSEEN_CATEGORY__")
                    else:
                        vals.append(str(cats[i % len(cats)]) if cats else f"cat_{i}")
                # object dtype is accepted by MLflow DataType.string and preserves None
                columns[feat] = pd.Series(vals, dtype=object)
            elif dtype.startswith(("int", "uint")):
                vals = [int(cats[i % len(cats)]) if cats else i for i in range(n_rows)]
                columns[feat] = pd.Series(vals, dtype=dtype)
            else:
                vals = [
                    None if i == 0 else (float(cats[i % len(cats)]) if cats else float(i))
                    for i in range(n_rows)
                ]
                columns[feat] = pd.Series(vals, dtype=dtype)
            continue

        if dtype.startswith(("int", "uint")):
            # Non-nullable numpy integer columns cannot hold None/NaN in MLflow's `long` schema
            columns[feat] = pd.Series(list(range(n_rows)), dtype=dtype)
        elif dtype.startswith("float"):
            vals = [None if i == 0 else float(i * 1.5) for i in range(n_rows)]
            columns[feat] = pd.Series(vals, dtype=dtype)
        elif dtype == "bool":
            columns[feat] = pd.Series([bool(i % 2) for i in range(n_rows)], dtype="bool")
        elif dtype.startswith("datetime64"):
            columns[feat] = pd.Series(pd.date_range("2026-01-01", periods=n_rows, freq="D"))
        else:
            vals = [None if i == 0 else f"val_{i}" for i in range(n_rows)]
            columns[feat] = pd.Series(vals, dtype=object)

    return pd.DataFrame(columns)[features]


def _df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {
            k: (None if pd.isna(v) else _to_json_scalar(v))
            for k, v in row.items()
        }
        for row in df.to_dict(orient="records")
    ]


def export_champion() -> None:
    client = MlflowClient()
    mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
    pyfunc_model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion")
    wrapped = pyfunc_model.unwrap_python_model()

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    bundle_manifest = {}
    for key, models in wrapped.bundles.items():
        model_entries = []
        for idx, m in enumerate(models):
            if hasattr(m, "booster_"):  # LGBMClassifier
                filename = f"{key}_{idx}.txt"
                best_it = getattr(m, "best_iteration_", None)
                num_iter = best_it if (best_it and best_it > 0) else -1
                m.booster_.save_model(str(OUT_DIR / filename), num_iteration=num_iter)
                model_entries.append({"engine": "lightgbm", "file": filename})

            elif hasattr(m, "get_booster"):  # XGBClassifier
                filename = f"{key}_{idx}.ubj"
                booster = m.get_booster()
                best_it = getattr(m, "best_iteration", None)
                if best_it is not None:
                    booster = booster[: best_it + 1]  # Prune trees to best_iteration
                booster.save_model(str(OUT_DIR / filename))
                model_entries.append({"engine": "xgboost", "file": filename})

            else:
                raise TypeError(f"Unsupported model type in bundle {key!r}: {type(m)}")

        bundle_manifest[key] = {
            "weight": float(wrapped.weights[key]),
            "models": model_entries,
        }

    features = list(wrapped.features)
    input_example = _load_input_example_df(pyfunc_model, features)
    feature_types = _extract_source_dtypes(pyfunc_model, features, wrapped.categories, input_example)

    serialized_categories = {
        col: (
            [str(c) for c in cats]
            if feature_types.get(col) in ("string", "object", "category")
            else [_to_json_scalar(c) for c in cats]
        )
        for col, cats in wrapped.categories.items()
    }

    manifest = {
        "model_name": MODEL_NAME,
        "model_version": str(mv.version),
        "features": features,
        "feature_types": feature_types,
        "categories": serialized_categories,
        "threshold": float(wrapped.threshold),
        "bundles": bundle_manifest,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # --- CI Parity Gate ---
    scorer = InsuranceScorer(OUT_DIR)

    # 1. Real input_example parity (exact logged source types)
    if input_example is not None:
        expected_ex = pyfunc_model.predict(input_example, params={"return_proba": True})
        np.testing.assert_allclose(scorer.predict_proba(input_example), expected_ex, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            scorer.predict_proba(_df_to_records(input_example)), expected_ex, rtol=1e-5, atol=1e-5
        )

    # 2. Synthetic edge-case parity (unseen categories, missing values, source numeric dtypes)
    test_df = _build_synthetic_parity_df(features, wrapped.categories, feature_types, n_rows=5)
    expected_syn = pyfunc_model.predict(test_df, params={"return_proba": True})
    np.testing.assert_allclose(scorer.predict_proba(test_df), expected_syn, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        scorer.predict_proba(_df_to_records(test_df)), expected_syn, rtol=1e-5, atol=1e-5
    )

    print(f"Exported {MODEL_NAME} v{mv.version} to {OUT_DIR}/ and passed parity checks.")


if __name__ == "__main__":
    export_champion()
