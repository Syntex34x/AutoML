import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import optuna
from bs4 import BeautifulSoup
import requests
from scipy.stats import ks_2samp
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin, RegressorMixin
from sklearn.model_selection import StratifiedKFold, KFold, train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    mean_squared_error, mean_absolute_error, r2_score
)
from sklearn.preprocessing import RobustScaler, StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    StackingClassifier, StackingRegressor
)
from sklearn.linear_model import LogisticRegression, Ridge, ElasticNet
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from xgboost import XGBClassifier, XGBRegressor

# Suppress internal noise warnings
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

MODEL_KNOWLEDGE_BASE = {
    "Hybrid_Ensemble_Stack": {
        "description": "Stacked Meta-Learner combining out-of-fold predictions of top-performing models.",
        "best_for": "Maximizing generalization and predictive stability across heterogeneous architectures."
    },
    "HistGradientBoosting": {
        "description": "Histogram-based Gradient Boosting with native binning and missing-value support.",
        "best_for": "Mixed continuous and categorical tabular data requiring fast convergence."
    },
    "XGBoost": {
        "description": "Regularized Gradient Boosted Decision Trees.",
        "best_for": "Tabular datasets with complex non-linear feature interactions."
    },
    "RandomForest": {
        "description": "Bagging ensemble of decorrelated decision trees.",
        "best_for": "Noisy tabular records where variance reduction is essential."
    },
    "ExtraTrees": {
        "description": "Extremely Randomized Trees with randomized thresholding.",
        "best_for": "High-dimensional feature spaces requiring minimal variance."
    },
    "ANN_MLP": {
        "description": "Multi-Layer Perceptron neural network with adaptive backpropagation.",
        "best_for": "Complex non-linear classification boundaries."
    },
    "Linear_ElasticNet": {
        "description": "L1/L2 regularized linear or logistic model.",
        "best_for": "Fast inference on linearly separable targets."
    },
    "KNN": {
        "description": "Non-parametric instance-based spatial neighborhood estimator.",
        "best_for": "Geometric spatial locality ground truths."
    }
}

# ==========================================
# 1. Custom Transformers & Scalers
# ==========================================
class DynamicFeatureScaler(BaseEstimator, TransformerMixin):
    def __init__(self, scaler_type: str = "robust"):
        self.scaler_type = scaler_type

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        if self.scaler_type == "standard":
            self.scaler_ = StandardScaler()
        elif self.scaler_type == "minmax":
            self.scaler_ = MinMaxScaler()
        else:
            self.scaler_ = RobustScaler()
        self.scaler_.fit(X)
        return self

    def transform(self, X):
        return self.scaler_.transform(X)


class KMeansFeatureSynthesizer(BaseEstimator, TransformerMixin):
    def __init__(self, n_clusters=5):
        self.n_clusters = n_clusters

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        n_samples = X.shape[0]
        k = min(self.n_clusters, max(2, n_samples // 15))
        self.kmeans_ = KMeans(n_clusters=k, random_state=42, n_init=5)
        self.kmeans_.fit(X)
        return self

    def transform(self, X):
        distances = self.kmeans_.transform(X)
        return np.hstack([X, distances])


class Tabular1DCNNClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, kernel_size=3, hidden_dim=32):
        self.kernel_size = kernel_size
        self.hidden_dim = hidden_dim

    def _conv1d_forward(self, X):
        n_samples, n_features = X.shape
        if n_features < self.kernel_size:
            return X
        convolved = np.zeros((n_samples, n_features - self.kernel_size + 1))
        for i in range(convolved.shape[1]):
            window = X[:, i:i + self.kernel_size]
            convolved[:, i] = np.sum(window * self.filter_weights_, axis=1)
        return np.maximum(0, convolved)

    def fit(self, X, y):
        self.n_features_in_ = X.shape[1]
        np.random.seed(42)
        k = min(self.kernel_size, X.shape[1])
        self.filter_weights_ = np.random.randn(k)
        conv_features = self._conv1d_forward(X)
        combined = np.hstack([X, conv_features])
        self.mlp_ = MLPClassifier(
            hidden_layer_sizes=(self.hidden_dim,),
            max_iter=400,
            early_stopping=True,
            random_state=42
        )
        self.mlp_.fit(combined, y)
        self.classes_ = self.mlp_.classes_
        return self

    def predict(self, X):
        conv_features = self._conv1d_forward(X)
        combined = np.hstack([X, conv_features])
        return self.mlp_.predict(combined)

    def predict_proba(self, X):
        conv_features = self._conv1d_forward(X)
        combined = np.hstack([X, conv_features])
        return self.mlp_.predict_proba(combined)

# ==========================================
# 2. Automated Hygiene & Feature Engineering
# ==========================================
class AutoDataCleaner:
    @staticmethod
    def clean(df: pd.DataFrame, target: str, missing_threshold: float = 0.60) -> pd.DataFrame:
        df = df.copy()

        # Clean string columns
        for col in df.select_dtypes(include=['object']):
            df[col] = df[col].astype(str).str.strip().replace({'': np.nan, 'nan': np.nan, 'None': np.nan, 'null': np.nan})

        # 1. Feature Synthesis: Extract Titles/Honorifics from text columns before dropping
        for col in df.select_dtypes(include=['object']):
            if col != target:
                extracted = df[col].astype(str).str.extract(r' ([A-Za-z]+)\.', expand=False)
                if extracted.notnull().sum() / len(df) > 0.4:
                    top_4 = extracted.value_counts().nlargest(4).index.tolist()
                    df[f"{col}_title"] = extracted.apply(lambda x: x if x in top_4 else 'Other')

        # 2. Synthesize Family / Group interactions if present
        cols_lower = {c.lower(): c for c in df.columns}
        if 'sibsp' in cols_lower and 'parch' in cols_lower:
            s_col = cols_lower['sibsp']
            p_col = cols_lower['parch']
            df['FamilySize'] = pd.to_numeric(df[s_col], errors='coerce').fillna(0) + pd.to_numeric(df[p_col], errors='coerce').fillna(0) + 1
            df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

        # Drop high missing columns
        missing_ratios = df.isnull().mean()
        high_missing = [c for c in missing_ratios[missing_ratios > missing_threshold].index if c != target]
        if high_missing:
            df.drop(columns=high_missing, inplace=True)

        # Drop unique identifiers & constants
        drop_cols = []
        n_rows = len(df)
        for col in df.columns:
            if col == target:
                continue
            if df[col].nunique(dropna=False) <= 1:
                drop_cols.append(col)
                continue
            if df[col].dtype == 'object' and (df[col].nunique() / n_rows > 0.80) and (n_rows > 50):
                drop_cols.append(col)

        if drop_cols:
            df.drop(columns=drop_cols, inplace=True)

        # Datetime transformations
        for col in df.select_dtypes(include=['object']):
            try:
                converted = pd.to_datetime(df[col], format='mixed', errors='raise')
                df[f"{col}_epoch"] = converted.astype('int64') // 10**9
                df[f"{col}_month"] = converted.dt.month
                df[f"{col}_dayofweek"] = converted.dt.dayofweek
                df.drop(columns=[col], inplace=True)
            except Exception:
                pass

        # Collinear drops (|r| > 0.95)
        num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != target]
        if len(num_cols) > 1:
            corr_matrix = df[num_cols].corr().abs()
            upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            collinear_drops = [column for column in upper_tri.columns if any(upper_tri[column] > 0.95)]
            if collinear_drops:
                df.drop(columns=collinear_drops, inplace=True)

        return df

class AutoWebIngest:
    @staticmethod
    def fetch(source, table_idx: int = 0):
        if isinstance(source, pd.DataFrame):
            return source
        if os.path.exists(str(source)):
            return pd.read_csv(source)
        if str(source).startswith("http"):
            if source.endswith(".csv"):
                return pd.read_csv(source)
            resp = requests.get(source, headers={'User-Agent': 'Mozilla/5.0'}, timeout=15)
            soup = BeautifulSoup(resp.text, 'lxml')
            tables = pd.read_html(str(soup))
            if tables:
                return tables[min(table_idx, len(tables) - 1)]
        raise ValueError(f"Unable to ingest data from source: {source}")

# ==========================================
# 3. Main AutoEngine
# ==========================================
class AutoEngine:
    def __init__(self, data, target: str, max_trials: int = 15, cv_folds: int = 5, enable_hybrid_stack: bool = True):
        self.raw_data = AutoWebIngest.fetch(data)
        self.target = target
        self.max_trials = max_trials
        self.cv_folds = cv_folds
        self.enable_hybrid_stack = enable_hybrid_stack

        self.df = AutoDataCleaner.clean(self.raw_data, self.target)

        n_unique = self.df[self.target].nunique()
        self.task_type = "CLASSIFICATION" if n_unique <= 20 else "REGRESSION"

        X = self.df.drop(columns=[self.target])
        y = self.df[self.target]

        self.scale_pos_weight = 1.0
        if self.task_type == "CLASSIFICATION" and n_unique == 2:
            val_counts = y.value_counts()
            minority_count = val_counts.min()
            majority_count = val_counts.max()
            if minority_count > 0:
                self.scale_pos_weight = float(majority_count / minority_count)

        stratify = y if self.task_type == "CLASSIFICATION" else None
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=stratify
        )

        print(f"[AutoPilotML] Task: {self.task_type} | Samples: {len(self.X_train)} | Features: {self.X_train.shape[1]}")

        self.best_pipeline = None
        self.best_model_name = None
        self.best_model_info = {}
        self.feature_importance_ranking = {}
        self.audit_scorecard = {}

    def _build_preprocessor(self, X_sample, scaler_type="robust"):
        num_cols = X_sample.select_dtypes(include=['int64', 'float64']).columns.tolist()
        cat_cols = X_sample.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()

        num_pipe = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', DynamicFeatureScaler(scaler_type=scaler_type))
        ])
        cat_pipe = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        return ColumnTransformer([
            ('num', num_pipe, num_cols),
            ('cat', cat_pipe, cat_cols)
        ])

    def _instantiate_model(self, algo, params):
        if self.task_type == "CLASSIFICATION":
            if algo == "HistGradientBoosting":
                return HistGradientBoostingClassifier(
                    max_iter=params.get("hgb_iter", 100),
                    max_depth=params.get("hgb_depth", 6),
                    learning_rate=params.get("hgb_lr", 0.08),
                    random_state=42
                )
            elif algo == "XGBoost":
                return XGBClassifier(
                    n_estimators=params.get("xgb_n", 120),
                    max_depth=params.get("xgb_d", 5),
                    learning_rate=params.get("xgb_lr", 0.08),
                    scale_pos_weight=self.scale_pos_weight,
                    random_state=42,
                    eval_metric='logloss'
                )
            elif algo == "RandomForest":
                return RandomForestClassifier(
                    n_estimators=params.get("rf_n", 120),
                    max_depth=params.get("rf_depth", 8),
                    class_weight='balanced',
                    random_state=42
                )
            elif algo == "ExtraTrees":
                return ExtraTreesClassifier(
                    n_estimators=params.get("et_n", 120),
                    max_depth=params.get("et_depth", 8),
                    class_weight='balanced',
                    random_state=42
                )
            elif algo == "ANN_MLP":
                layers_map = {"64_32": (64, 32), "128_64": (128, 64), "32_16": (32, 16)}
                layer_choice = layers_map.get(params.get("mlp_layers", "64_32"), (64, 32))
                return MLPClassifier(
                    hidden_layer_sizes=layer_choice,
                    max_iter=400,
                    early_stopping=True,
                    random_state=42
                )
            elif algo == "KNN":
                return KNeighborsClassifier(n_neighbors=params.get("knn_k", 5))
            else:
                return LogisticRegression(max_iter=500, class_weight='balanced', random_state=42)
        else:
            if algo == "HistGradientBoosting":
                return HistGradientBoostingRegressor(max_iter=params.get("hgb_iter", 100), random_state=42)
            elif algo == "XGBoost":
                return XGBRegressor(n_estimators=params.get("xgb_n", 120), random_state=42)
            elif algo == "RandomForest":
                return RandomForestRegressor(n_estimators=params.get("rf_n", 120), random_state=42)
            elif algo == "ExtraTrees":
                return ExtraTreesRegressor(n_estimators=params.get("et_n", 120), random_state=42)
            elif algo == "ANN_MLP":
                return MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=400, early_stopping=True, random_state=42)
            elif algo == "KNN":
                return KNeighborsRegressor(n_neighbors=params.get("knn_k", 5))
            else:
                return ElasticNet(alpha=params.get("enet_a", 0.1), random_state=42)

    def fit(self):
        trial_records = []

        def objective(trial):
            scaler_type = trial.suggest_categorical("scaler_type", ["robust", "standard", "minmax"])
            use_kmeans = trial.suggest_categorical("use_kmeans", [True, False])
            
            if self.task_type == "CLASSIFICATION":
                algo = trial.suggest_categorical(
                    "algorithm", 
                    ["HistGradientBoosting", "XGBoost", "RandomForest", "ExtraTrees", "ANN_MLP", "Linear_ElasticNet", "KNN"]
                )
                params = {"algorithm": algo}
                if algo == "HistGradientBoosting":
                    params.update({
                        "hgb_iter": trial.suggest_int("hgb_iter", 50, 150),
                        "hgb_depth": trial.suggest_int("hgb_depth", 3, 8),
                        "hgb_lr": trial.suggest_float("hgb_lr", 0.02, 0.15, log=True)
                    })
                elif algo == "XGBoost":
                    params.update({
                        "xgb_n": trial.suggest_int("xgb_n", 60, 160),
                        "xgb_d": trial.suggest_int("xgb_d", 3, 7),
                        "xgb_lr": trial.suggest_float("xgb_lr", 0.02, 0.15, log=True)
                    })
                elif algo == "RandomForest":
                    params.update({
                        "rf_n": trial.suggest_int("rf_n", 60, 150),
                        "rf_depth": trial.suggest_int("rf_depth", 4, 10)
                    })
                elif algo == "ExtraTrees":
                    params.update({
                        "et_n": trial.suggest_int("et_n", 60, 150),
                        "et_depth": trial.suggest_int("et_depth", 4, 10)
                    })
                elif algo == "ANN_MLP":
                    params.update({"mlp_layers": trial.suggest_categorical("mlp_layers", ["64_32", "128_64", "32_16"])})
                elif algo == "KNN":
                    params.update({"knn_k": trial.suggest_int("knn_k", 3, 11)})
            else:
                algo = trial.suggest_categorical(
                    "algorithm", 
                    ["HistGradientBoosting", "XGBoost", "RandomForest", "ExtraTrees", "ANN_MLP", "Linear_ElasticNet", "KNN"]
                )
                params = {"algorithm": algo}
                if algo == "HistGradientBoosting":
                    params.update({"hgb_iter": trial.suggest_int("hgb_iter", 50, 150)})
                elif algo == "XGBoost":
                    params.update({"xgb_n": trial.suggest_int("xgb_n", 60, 160)})
                elif algo == "RandomForest":
                    params.update({"rf_n": trial.suggest_int("rf_n", 60, 150)})
                elif algo == "ExtraTrees":
                    params.update({"et_n": trial.suggest_int("et_n", 60, 150)})
                elif algo == "KNN":
                    params.update({"knn_k": trial.suggest_int("knn_k", 3, 11)})
                else:
                    params.update({"enet_a": trial.suggest_float("enet_a", 0.01, 1.0)})

            preprocessor = self._build_preprocessor(self.X_train, scaler_type=scaler_type)
            model = self._instantiate_model(algo, params)

            steps = [('prep', preprocessor)]
            if use_kmeans:
                k_val = trial.suggest_int("k_clusters", 3, 6)
                params["k_clusters"] = k_val
                steps.append(('kmeans_features', KMeansFeatureSynthesizer(n_clusters=k_val)))
            steps.append(('model', model))
            
            pipe = Pipeline(steps)
            cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=42) if self.task_type == "CLASSIFICATION" else KFold(n_splits=self.cv_folds, shuffle=True, random_state=42)

            scores = []
            for train_idx, val_idx in cv.split(self.X_train, self.y_train):
                X_tr, X_val = self.X_train.iloc[train_idx], self.X_train.iloc[val_idx]
                y_tr, y_val = self.y_train.iloc[train_idx], self.y_train.iloc[val_idx]

                pipe.fit(X_tr, y_tr)
                preds = pipe.predict(X_val)
                score = accuracy_score(y_val, preds) if self.task_type == "CLASSIFICATION" else -mean_squared_error(y_val, preds)
                scores.append(score)

            mean_score = float(np.mean(scores))
            trial_records.append((mean_score, algo, params, scaler_type, use_kmeans))
            return mean_score

        pruner = optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=2)
        study = optuna.create_study(direction="maximize", pruner=pruner)
        study.optimize(objective, n_trials=self.max_trials)

        trial_records.sort(key=lambda x: x[0], reverse=True)
        top_candidates = []
        seen_algos = set()
        for score, algo, p, sc_t, km_flag in trial_records:
            if algo not in seen_algos:
                seen_algos.add(algo)
                top_candidates.append((algo, p, sc_t, km_flag))
            if len(top_candidates) >= 3:
                break

        best_scaler = study.best_params.get("scaler_type", "robust")
        preprocessor = self._build_preprocessor(self.X_train, scaler_type=best_scaler)

        if self.enable_hybrid_stack and len(top_candidates) >= 2:
            self._fit_hybrid_stack(top_candidates, preprocessor)
        else:
            self._fit_single_winner(study.best_params, preprocessor)

        self._extract_feature_importance()
        self._run_audit()
        self.print_diagnostics()

    def _fit_single_winner(self, params, preprocessor):
        self.best_model_name = params["algorithm"]
        self.best_model_info = MODEL_KNOWLEDGE_BASE.get(self.best_model_name, {})
        model = self._instantiate_model(self.best_model_name, params)

        steps = [('prep', preprocessor)]
        if params.get("use_kmeans", False):
            steps.append(('kmeans_features', KMeansFeatureSynthesizer(n_clusters=params.get("k_clusters", 4))))
        steps.append(('model', model))

        self.best_pipeline = Pipeline(steps)
        self.best_pipeline.fit(self.X_train, self.y_train)

    def _fit_hybrid_stack(self, top_candidates, preprocessor):
        self.best_model_name = "Hybrid_Ensemble_Stack"
        base_names = [cand[0] for cand in top_candidates]
        self.best_model_info = {
            "description": f"Stacked Meta-Learner combining predictions of top candidates: {', '.join(base_names)}",
            "best_for": "Maximizing out-of-fold generalization across heterogeneous models."
        }

        estimators = []
        for idx, (algo, p, _, _) in enumerate(top_candidates):
            est = self._instantiate_model(algo, p)
            estimators.append((f"{algo.lower()}_{idx}", est))

        if self.task_type == "CLASSIFICATION":
            meta_learner = LogisticRegression(max_iter=500, random_state=42)
            stack = StackingClassifier(estimators=estimators, final_estimator=meta_learner, cv=self.cv_folds, passthrough=False)
        else:
            meta_learner = Ridge(random_state=42)
            stack = StackingRegressor(estimators=estimators, final_estimator=meta_learner, cv=self.cv_folds, passthrough=False)

        steps = [('prep', preprocessor), ('model', stack)]
        self.best_pipeline = Pipeline(steps)
        self.best_pipeline.fit(self.X_train, self.y_train)

    def _extract_feature_importance(self):
        try:
            model = self.best_pipeline.named_steps['model']
            prep = self.best_pipeline.named_steps['prep']
            feature_names = prep.get_feature_names_out()

            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
                sorted_idx = np.argsort(importances)[::-1][:5]
                self.feature_importance_ranking = {
                    str(feature_names[i]).replace("num__", "").replace("cat__", ""): round(float(importances[i]), 4)
                    for i in sorted_idx if i < len(feature_names)
                }
        except Exception:
            pass

    def _run_audit(self):
        preds = self.best_pipeline.predict(self.X_test)
        if self.task_type == "CLASSIFICATION":
            self.audit_scorecard = {
                "accuracy": round(accuracy_score(self.y_test, preds), 4),
                "precision": round(precision_score(self.y_test, preds, average='weighted', zero_division=0), 4),
                "recall": round(recall_score(self.y_test, preds, average='weighted', zero_division=0), 4),
                "f1_score": round(f1_score(self.y_test, preds, average='weighted', zero_division=0), 4)
            }
        else:
            self.audit_scorecard = {
                "r2_score": round(r2_score(self.y_test, preds), 4),
                "rmse": round(np.sqrt(mean_squared_error(self.y_test, preds)), 4),
                "mae": round(mean_absolute_error(self.y_test, preds), 4)
            }

    def print_diagnostics(self):
        print("\n" + "=" * 50)
        print(f"🏆 BEST MODEL SELECTED: {self.best_model_name}")
        print("=" * 50)
        if self.best_model_info:
            print(f" ▸ Mechanism        : {self.best_model_info.get('description', 'N/A')}")
            print(f" ▸ Optimal Use-Case : {self.best_model_info.get('best_for', 'N/A')}")
        if self.scale_pos_weight > 1.2:
            print(f" ▸ Imbalance Ratio  : {self.scale_pos_weight:.2f}:1 (Balanced Loss Configured)")
        
        if self.feature_importance_ranking:
            print("-" * 50)
            print("🔍 TOP 5 PREDICTOR FEATURES")
            print("-" * 50)
            for feat, imp in self.feature_importance_ranking.items():
                print(f" ▸ {feat:<20}: {imp * 100:.2f}% relative weight")
                
        print("-" * 50)
        print(f"📊 HOLDOUT VERIFICATION SCORECARD ({self.task_type})")
        print("-" * 50)
        for metric, val in self.audit_scorecard.items():
            print(f" ▸ {metric.replace('_', ' ').capitalize():<20}: {val}")
        print("=" * 50 + "\n")

    def download_bundle(self, folder: str = "./my_model_bundle"):
        os.makedirs(folder, exist_ok=True)
        joblib.dump(self.best_pipeline, os.path.join(folder, "model.pkl"))

        # Save holdout split
        test_df = self.X_test.copy()
        test_df[self.target] = self.y_test
        test_df.to_csv(os.path.join(folder, "test_holdout.csv"), index=False)

        # 1. Audit Metadata
        bundle_metadata = {
            "best_model": self.best_model_name,
            "task_type": self.task_type,
            "target": self.target,
            "model_insights": self.best_model_info,
            "feature_importances": self.feature_importance_ranking,
            "metrics": self.audit_scorecard
        }
        with open(os.path.join(folder, "audit_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(bundle_metadata, f, indent=4)

        # 2. Verification Harness
        verify_code = f"""import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "model.pkl")
data_path = os.path.join(BASE_DIR, "test_holdout.csv")

print("🔍 Validating model bundle...")
pipeline = joblib.load(model_path)
test_data = pd.read_csv(data_path)
X_test = test_data.drop(columns=['{self.target}'], errors='ignore')

predictions = pipeline.predict(X_test)
print(f"✅ Success! Pipeline verified on {{len(X_test)}} holdout records.")
print(f"Sample Predictions: {{predictions[:5]}}")
"""
        with open(os.path.join(folder, "verify.py"), "w", encoding="utf-8") as f:
            f.write(verify_code)

        # 3. Production FastAPI REST microservice + Web Dashboard
        sample_record = self.X_test.iloc[0:1].to_dict(orient='records')
        sample_json_str = json.dumps(sample_record, indent=2).replace('"', '\\"')

        fastapi_code = f'''import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List, Dict, Any
import uvicorn

app = FastAPI(title="AutoPilotML Microservice", version="1.0.0")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
pipeline = joblib.load(MODEL_PATH)

class PredictionRequest(BaseModel):
    records: List[Dict[str, Any]]

HTML_DASHBOARD = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>AutoPilotML Live Playground</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #0f172a; color: #f8fafc; padding: 40px 20px; }}
        .card {{ max-width: 700px; margin: auto; background: #1e293b; padding: 30px; border-radius: 12px; box-shadow: 0 10px 25px rgba(0,0,0,0.3); }}
        h2 {{ color: #38bdf8; margin-top: 0; }}
        textarea {{ width: 100%; height: 160px; background: #0f172a; color: #38bdf8; border: 1px solid #334155; border-radius: 6px; padding: 12px; font-family: monospace; box-sizing: border-box; }}
        button {{ background: #38bdf8; color: #0f172a; font-weight: bold; border: none; padding: 12px; border-radius: 6px; cursor: pointer; width: 100%; margin-top: 15px; font-size: 16px; }}
        button:hover {{ background: #0ea5e9; }}
        .result {{ margin-top: 20px; padding: 15px; background: #0f172a; border-radius: 6px; border-left: 4px solid #38bdf8; }}
    </style>
</head>
<body>
    <div class="card">
        <h2>🚀 AutoPilotML Live Tester</h2>
        <p style="color: #94a3b8;">Test your deployed model directly in the browser.</p>
        <label style="font-weight: bold; display: block; margin-bottom: 8px;">Input Records (JSON Array):</label>
        <textarea id="payload">{sample_json_str}</textarea>
        <button onclick="runInference()">Run Prediction</button>
        <div id="output" class="result" style="display:none;"></div>
    </div>
    <script>
        async function runInference() {{
            const out = document.getElementById('output');
            try {{
                const records = JSON.parse(document.getElementById('payload').value);
                const res = await fetch('/predict', {{
                    method: 'POST',
                    headers: {{ 'Content-Type': 'application/json' }},
                    body: JSON.stringify({{ records: records }})
                }});
                const json = await res.json();
                out.style.display = 'block';
                if (res.ok) {{
                    out.innerHTML = `<strong>Predictions:</strong> ${{JSON.stringify(json.predictions)}}<br><br><strong>Record Count:</strong> ${{json.record_count}}<br><strong>Status:</strong> ${{json.status}}`;
                }} else {{
                    out.innerHTML = `<span style="color:#ef4444;"><strong>Error:</strong> ${{json.detail}}</span>`;
                }}
            }} catch (e) {{
                out.style.display = 'block';
                out.innerHTML = `<span style="color:#ef4444;"><strong>Invalid JSON:</strong> ${{e.message}}</span>`;
            }}
        }}
    </script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse, tags=["Playground"])
def playground():
    return HTML_DASHBOARD

@app.get("/health", tags=["Monitoring"])
def health_check():
    return {{"status": "healthy", "service": "AutoPilotML Engine"}}

@app.post("/predict", tags=["Inference"])
def predict(payload: PredictionRequest):
    try:
        df = pd.DataFrame(payload.records)
        raw_predictions = pipeline.predict(df)
        preds = raw_predictions.tolist() if hasattr(raw_predictions, "tolist") else list(raw_predictions)
        return {{"status": "success", "record_count": len(preds), "predictions": preds}}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
'''
        with open(os.path.join(folder, "app.py"), "w", encoding="utf-8") as f:
            f.write(fastapi_code)

        # 4. Production Dockerfile
        docker_code = """FROM python:3.10-slim

WORKDIR /app

RUN pip install --no-cache-dir fastapi uvicorn pandas scikit-learn xgboost joblib numpy scipy

COPY model.pkl app.py ./

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
"""
        with open(os.path.join(folder, "Dockerfile"), "w", encoding="utf-8") as f:
            f.write(docker_code)

        # 5. Production Concept Drift Monitor (drift_monitor.py)
        drift_code = f"""import os
import pandas as pd
from scipy.stats import ks_2samp

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def check_drift(reference_file=None, live_file=None, p_threshold=0.05):
    if reference_file is None:
        reference_file = os.path.join(BASE_DIR, "test_holdout.csv")
    if live_file is None:
        live_file = os.path.join(BASE_DIR, "test_holdout.csv")
        
    ref_df = pd.read_csv(reference_file).drop(columns=['{self.target}'], errors='ignore')
    live_df = pd.read_csv(live_file)
    
    num_cols = ref_df.select_dtypes(include=['int64', 'float64']).columns
    drift_detected = {{}}
    
    for col in num_cols:
        if col in live_df.columns:
            stat, p_val = ks_2samp(ref_df[col].dropna(), live_df[col].dropna())
            if p_val < p_threshold:
                drift_detected[col] = f"Drift Detected (p-value: {{p_val:.4f}})"
                
    if drift_detected:
        print("⚠️ DATA DRIFT WARNING: Feature distributions have shifted!")
        for feat, msg in drift_detected.items():
            print(f" ▸ {{feat}}: {{msg}}")
    else:
        print("✅ NO DRIFT DETECTED: Incoming data distribution aligns with training baseline.")

if __name__ == "__main__":
    check_drift()
"""
        with open(os.path.join(folder, "drift_monitor.py"), "w", encoding="utf-8") as f:
            f.write(drift_code)

        print(f"📦 Production package generated in '{folder}/'")
        print(f" ▸ Files: model.pkl, test_holdout.csv, audit_metrics.json, verify.py, app.py (FastAPI + UI), Dockerfile, drift_monitor.py")