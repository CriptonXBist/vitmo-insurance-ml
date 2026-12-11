import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb


class InsuranceScorer:
    RAW_MAPPINGS: dict[str, tuple[str, dict[str, int]]] = {
        "Vehicle_Age": (
            "Vehicle_Age_enc",
            {"< 1 Year": 0, "1-2 Year": 1, "> 2 Years": 2},
        ),
        "Vehicle_Damage": (
            "Vehicle_Damage_enc",
            {"No": 0, "Yes": 1},
        ),
        "Gender": (
            "Gender_enc",
            {"Female": 0, "Male": 1},
        ),
    }

    def __init__(self, bundle_dir: str | Path) -> None:
        self.bundle_dir = Path(bundle_dir)
        manifest = json.loads((self.bundle_dir / "manifest.json").read_text(encoding="utf-8"))

        self.model_name: str = manifest["model_name"]
        self.model_version: str = manifest["model_version"]
        self.features: list[str] = manifest["features"]
        self.feature_types: dict[str, str] = manifest.get("feature_types", {})
        self.categories: dict[str, list[Any]] = manifest["categories"]
        self._category_sets: dict[str, set[str]] = {
            col: {str(c) for c in cats} for col, cats in self.categories.items()
        }
        self.threshold: float = float(manifest["threshold"])

        self._bundles: list[tuple[float, list[tuple[str, Any]]]] = []
        for spec in manifest["bundles"].values():
            weight = float(spec["weight"])
            models: list[tuple[str, Any]] = []
            for entry in spec["models"]:
                engine = entry["engine"]
                path = self.bundle_dir / entry["file"]
                if engine == "lightgbm":
                    booster = lgb.Booster(model_file=str(path))
                    models.append((engine, booster))
                elif engine == "xgboost":
                    booster = xgb.Booster()
                    booster.load_model(str(path))
                    booster.set_param({"device": "cpu", "nthread": 1})
                    models.append((engine, booster))
                else:
                    raise ValueError(f"Unsupported engine: {engine}")
            self._bundles.append((weight, models))

    def _apply_raw_transforms(self, df: pd.DataFrame) -> pd.DataFrame:
        for raw_col, (enc_col, mapping) in self.RAW_MAPPINGS.items():
            if enc_col in self.features and enc_col not in df.columns and raw_col in df.columns:
                unknown = set(df[raw_col].dropna().astype(str)) - set(mapping.keys())
                if unknown:
                    raise ValueError(f"Invalid value(s) for '{raw_col}': {sorted(unknown)}")
                df[enc_col] = df[raw_col].map(mapping)
        return df

    def _encode_categorical(self, s: pd.Series, col: str, dtype: str) -> pd.Categorical:
        cats = self.categories[col]
        if dtype in ("string", "object", "category"):
            cat_set = self._category_sets[col]

            def _norm(val: Any) -> str | None:
                if pd.isna(val):
                    return None
                text = str(val)
                if text in cat_set:
                    return text
                # Match integer/numeric input (e.g. 28 or "28") to float-string categories ("28.0")
                try:
                    float_text = str(float(val))
                    if float_text in cat_set:
                        return float_text
                except (ValueError, TypeError):
                    pass
                return text

            return pd.Categorical([_norm(v) for v in s], categories=cats)
        return pd.Categorical(pd.to_numeric(s, errors="raise"), categories=cats)

    def _prepare_df(self, data: list[dict[str, Any]] | pd.DataFrame) -> pd.DataFrame:
        df = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        df = self._apply_raw_transforms(df)

        missing = [c for c in self.features if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required feature(s): {missing}")

        df = df[self.features].copy()
        for col in self.features:
            dtype = self.feature_types.get(col, "string" if col in self.categories else "float64")
            if col in self.categories:
                df[col] = self._encode_categorical(df[col], col, dtype)
            elif dtype.startswith(("int", "uint")):
                num = pd.to_numeric(df[col], errors="raise")
                df[col] = num.astype("float64" if num.isna().any() else dtype)
            elif dtype == "bool":
                df[col] = df[col].astype("bool")
            else:
                df[col] = pd.to_numeric(df[col], errors="raise").astype(dtype)
        return df

    def predict_proba(self, data: list[dict[str, Any]] | pd.DataFrame) -> np.ndarray:
        df = self._prepare_df(data)
        total = np.zeros(len(df), dtype=np.float64)

        for weight, models in self._bundles:
            bundle_sum = np.zeros(len(df), dtype=np.float64)
            for engine, booster in models:
                if engine == "lightgbm":
                    preds = booster.predict(df, num_threads=1)
                else:
                    preds = booster.inplace_predict(df)
                bundle_sum += np.asarray(preds, dtype=np.float64)
            total += weight * (bundle_sum / len(models))

        return total

    def score(self, data: list[dict[str, Any]] | pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        probs = self.predict_proba(data)
        preds = (probs >= self.threshold).astype(int)
        return probs, preds
