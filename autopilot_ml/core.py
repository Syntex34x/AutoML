import io
import os
import json
import joblib
import requests
import numpy as np
import pandas as pd
import optuna
from bs4 import BeautifulSoup
from typing import Union, Dict, Any

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.feature_selection import SelectPercentile, f_classif, f_regression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, mean_squared_error, r2_score

# Models: Classical, Boosters, Neural Nets
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier, XGBRegressor

optuna.logging.set_verbosity(optuna.logging.WARNING)


# -------------------------------------------------------------
# 1. AUTONOMOUS INGESTION ENGINE (Web & Local)
# -------------------------------------------------------------
class AutoWebIngest:
    @staticmethod
    def fetch(source: str, table_idx: int = 0) -> pd.DataFrame:
        if not source.startswith("http://") and not source.startswith("https://"):
            return pd.read_csv(source)

        headers = {"User-Agent": "Mozilla/5.0"}
        res = requests.get(source, headers=headers, timeout=15)
        if res.status_code != 200:
            raise ConnectionError(f"HTTP Error {res.status_code} on fetching {source}")

        if source.endswith(".csv") or "csv" in res.headers.get("Content-Type", ""):
            return pd.read_csv(io.StringIO(res.text))

        # Auto-parse HTML table
        soup = BeautifulSoup(res.text, "html.parser")
        tables = soup.find_all("table")
        if not tables:
            raise ValueError(f"No HTML table structures discovered at {source}")
        return pd.read_html(io.StringIO(str(tables[table_idx])))[0]


# -------------------------------------------------------------
# 2. DETERMINISTIC FEATURE SYNTHESIZER
# -------------------------------------------------------------
class SymbolicFeatureSynthesizer(BaseEstimator, TransformerMixin):
    def __init__(self, max_pairs: int = 4):
        self.max_pairs = max_pairs
        self.num_cols = []

    def fit(self, X, y=None):
        self.num_cols = X.select_dtypes(include=[np.number]).columns.tolist() if isinstance(X, pd.DataFrame) else []
        return self

    def transform(self, X):
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if len(self.num_cols) < 2:
            return df

        for i in range(min(len(self.num_cols), self.max_pairs)):
            c1 = self.num_cols[i]
            for j in range(i + 1, min(len(self.num_cols), self.max_pairs)):
                c2 = self.num_cols[j]
                df[f"{c1}_mult_{c2}"] = df[c1] * df[c2]
                df[f"{c1}_ratio_{c2}"] = df[c1] / (df[c2].abs() + 1e-5)
        return df


# -------------------------------------------------------------
# 3. CORE AUTONOMOUS ENGINE
# -------------------------------------------------------------
class AutoEngine:
    def __init__(self, data: Union[str, pd.DataFrame], target: str, max_trials: int = 20):
        # Ingest
        self.raw_df = AutoWebIngest.fetch(data) if isinstance(data, str) else data.copy()
        self.target_name = target
        if self.target_name not in self.raw_df.columns:
            raise ValueError(f"Target '{self.target_name}' not found in dataset columns.")

        # Task inference
        y_raw = self.raw_df[self.target_name]
        self.task = "classification" if (y_raw.nunique() <= 10 or y_raw.dtype in ["object", "category", "bool"]) else "regression"

        # Cross-validation & Holdout Split (80/20)
        X = self.raw_df.drop(columns=[self.target_name])
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(X, y_raw, test_size=0.20, random_state=42)

        self.max_trials = max_trials
        self.best_pipeline = None
        self.metrics_report_: Dict[str, Any] = {}
        self.leaderboard_ = []

    def _build_pipeline(self, model):
        num_cols = self.X_train.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = self.X_train.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("synth", SymbolicFeatureSynthesizer(max_pairs=4)),
            ("scaler", RobustScaler())
        ])
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ])

        preprocessor = ColumnTransformer(
            transformers=[("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)],
            remainder="drop"
        )
        return Pipeline([
            ("prep", preprocessor),
            ("selector", SelectPercentile(score_func=f_classif if self.task == "classification" else f_regression, percentile=85)),
            ("model", model)
        ])

    def _sample_algorithm(self, trial: optuna.Trial):
        if self.task == "classification":
            algo = trial.suggest_categorical("algo", ["xgboost", "random_forest", "knn", "logistic", "neural_net"])
            if algo == "xgboost":
                return XGBClassifier(n_estimators=trial.suggest_int("xgb_n", 40, 150), max_depth=trial.suggest_int("xgb_d", 3, 7), verbosity=0)
            elif algo == "random_forest":
                return RandomForestClassifier(n_estimators=trial.suggest_int("rf_n", 30, 100), max_depth=trial.suggest_int("rf_d", 4, 12), random_state=42)
            elif algo == "knn":
                return KNeighborsClassifier(n_neighbors=trial.suggest_int("k", 3, 11))
            elif algo == "logistic":
                return LogisticRegression(C=trial.suggest_float("c", 0.01, 10.0, log=True), max_iter=400)
            elif algo == "neural_net":
                return MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=150, random_state=42)
        else:
            algo = trial.suggest_categorical("algo", ["xgb_reg", "rf_reg", "ridge"])
            if algo == "xgb_reg":
                return XGBRegressor(n_estimators=80, max_depth=trial.suggest_int("xgb_d", 3, 7), verbosity=0)
            elif algo == "rf_reg":
                return RandomForestRegressor(n_estimators=60, max_depth=8, random_state=42)
            elif algo == "ridge":
                return Ridge(alpha=trial.suggest_float("alpha", 0.1, 10.0))

    def fit(self):
        print(f"[AutoPilotML] Task: {self.task.upper()} | Samples: {len(self.X_train)} | Features: {self.X_train.shape[1]}")
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42) if self.task == "classification" else KFold(n_splits=3, shuffle=True, random_state=42)

        def objective(trial):
            model = self._sample_algorithm(trial)
            pipe = self._build_pipeline(model)
            scoring = "accuracy" if self.task == "classification" else "r2"
            scores = cross_val_score(pipe, self.X_train, self.y_train, cv=cv, scoring=scoring, n_jobs=-1)
            mean_score = scores.mean()
            self.leaderboard_.append({"trial": trial.number, "algo": trial.params.get("algo"), "score": round(mean_score, 4)})
            return mean_score

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=self.max_trials)

        best_model = self._sample_algorithm(study.best_trial)
        self.best_pipeline = self._build_pipeline(best_model)
        self.best_pipeline.fit(self.X_train, self.y_train)

        # Autonomous diagnostics on test holdout
        self._audit_holdout()
        return self

    def _audit_holdout(self):
        preds = self.best_pipeline.predict(self.X_test)
        if self.task == "classification":
            self.metrics_report_ = {
                "Accuracy": round(float(accuracy_score(self.y_test, preds)), 4),
                "Precision": round(float(precision_score(self.y_test, preds, average='weighted', zero_division=0)), 4),
                "Recall": round(float(recall_score(self.y_test, preds, average='weighted', zero_division=0)), 4),
                "F1-Score": round(float(f1_score(self.y_test, preds, average='weighted', zero_division=0)), 4)
            }
        else:
            self.metrics_report_ = {
                "RMSE": round(float(np.sqrt(mean_squared_error(self.y_test, preds))), 4),
                "R2_Score": round(float(r2_score(self.y_test, preds)), 4)
            }

    def print_diagnostics(self):
        print("\n" + "=" * 48)
        print(f"📊 AUTONOMOUS AUDIT SCORECARD ({self.task.upper()})")
        print("=" * 48)
        for k, v in self.metrics_report_.items():
            print(f" ▸ {k:<25}: {v}")
        print("=" * 48)

    def download_bundle(self, folder: str = "./export_bundle"):
        """Exports model artifact, verification split, audit metrics, and test runner."""
        os.makedirs(folder, exist_ok=True)
        joblib.dump(self.best_pipeline, os.path.join(folder, "model.pkl"))

        # Save test data
        test_df = self.X_test.copy()
        test_df[self.target_name] = self.y_test
        test_df.to_csv(os.path.join(folder, "test_holdout.csv"), index=False)

        # Save metrics
        with open(os.path.join(folder, "audit_metrics.json"), "w") as f:
            json.dump(self.metrics_report_, f, indent=2)

        # Generate runnable verification script
        script = f"""import joblib, pandas as pd
model = joblib.load('model.pkl')
df = pd.read_csv('test_holdout.csv')
X = df.drop(columns=['{self.target_name}'])
preds = model.predict(X)
print("Verification Succeeded! Predictions preview:", preds[:5])
"""
        with open(os.path.join(folder, "verify.py"), "w") as f:
            f.write(script)

        print(f"📦 Production package generated in '{folder}/'")