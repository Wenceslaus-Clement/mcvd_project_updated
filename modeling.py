# =====================================================
# PROJECT: Explainable AI for Microvascular Disease Detection
# MODULE  : modeling.py
# PURPOSE : Multi-class CMD risk stratification
# =====================================================

import numpy as np
import pandas as pd
import os
import json
import argparse
import pickle
import warnings

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

import xgboost as xgb
import shap

from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")


class MicrovascularModelingImproved:

    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.results = {}
        self.original_feature_names = None
        self.feature_names = None
        self.selected_features = None
        self.imputer = None
        self.selector = None
        self.risk_label_mapping = {
            0: "Low Risk / No Risk Detected",
            1: "Medium Risk",
            2: "High Risk / Possible Microvascular Dysfunction",
        }

    # =====================================================
    # MODEL CANDIDATES
    # =====================================================
    def get_model_candidates(self):
        return {
            "Logistic Regression": LogisticRegression(
                max_iter=2000, multi_class="auto"
            ),
            "Random Forest": RandomForestClassifier(random_state=42),
            "Gradient Boosting": GradientBoostingClassifier(random_state=42),
            "Support Vector Machine": SVC(probability=True, random_state=42),
            "K-Nearest Neighbors": KNeighborsClassifier(),
            "XGBoost": xgb.XGBClassifier(
                objective="multi:softprob",
                num_class=3,
                eval_metric="mlogloss",
                random_state=42,
            ),
        }

    # =====================================================
    # MULTI-CLASS RISK LABEL GENERATION
    # =====================================================
    def create_multiclass_risk_labels(self, df):
        """
        Converts available hemodynamic biomarkers into three CMD risk classes.

        Label meaning:
            0 = Low Risk / No Risk Detected
            1 = Medium Risk
            2 = High Risk / Possible Microvascular Dysfunction

        This is necessary because the original extracted CSV contains only
        binary labels. The generated risk score uses clinically meaningful
        hemodynamic indicators such as augmentation index, heart rate,
        signal quality, mean amplitude, number of peaks, and number of segments.
        """

        df = df.copy()

        required_numeric = [
            "augmentation_index",
            "heart_rate_bpm",
            "mean_amplitude",
            "num_peaks",
            "num_segments",
            "quality_score",
        ]

        for col in required_numeric:
            if col not in df.columns:
                df[col] = 0

            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

        # Normalize continuous indicators safely
        def safe_zscore(series):
            std = series.std()
            if std == 0 or np.isnan(std):
                return np.zeros(len(series))
            return (series - series.mean()) / std

        aix_z = safe_zscore(df["augmentation_index"].abs())
        amp_z = safe_zscore(df["mean_amplitude"].abs())

        # Heart rate abnormality score
        hr = df["heart_rate_bpm"]
        hr_abnormal = np.where((hr < 50) | (hr > 100), 1.0, 0.0)

        # Poor quality may indicate unreliable/abnormal waveform behavior
        quality = df["quality_score"]
        quality_risk = np.where(quality < 0.5, 1.0, 0.0)

        # Very low peak/segment counts can reflect weak or unstable waveform morphology
        peak_risk = np.where(df["num_peaks"] < 5, 1.0, 0.0)
        segment_risk = np.where(df["num_segments"] < 3, 1.0, 0.0)

        # Composite risk score
        risk_score = (
            (0.35 * aix_z)
            + (0.20 * amp_z)
            + (0.15 * hr_abnormal)
            + (0.15 * quality_risk)
            + (0.10 * peak_risk)
            + (0.05 * segment_risk)
        )

        low_threshold = np.percentile(risk_score, 33.33)
        high_threshold = np.percentile(risk_score, 66.67)

        df["risk_label"] = np.where(
            risk_score <= low_threshold, 0, np.where(risk_score <= high_threshold, 1, 2)
        ).astype(int)

        df["risk_score_generated"] = risk_score

        print("\n=====================================================")
        print("MULTI-CLASS RISK LABELS GENERATED")
        print("=====================================================")
        print("Risk label mapping:")
        print("0 → Low Risk / No Risk Detected")
        print("1 → Medium Risk")
        print("2 → High Risk / Possible Microvascular Dysfunction")
        print("\nGenerated Class Distribution:")
        print(df["risk_label"].value_counts().sort_index())

        return df

    # =====================================================
    # HYPERPARAMETER TUNING
    # =====================================================
    def tune_hyperparameters(self, model, param_grid, X_train, y_train):
        grid = GridSearchCV(model, param_grid, cv=3, scoring="f1_weighted", n_jobs=-1)
        grid.fit(X_train, y_train)
        print(f"  → Best Params: {grid.best_params_}")
        return grid.best_estimator_

    # =====================================================
    # MODEL EVALUATION
    # =====================================================
    def evaluate_model(self, model, X_test, y_test):
        pred = model.predict(X_test)

        labels = sorted(pd.Series(y_test).unique().tolist())

        return {
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(
                y_test, pred, average="weighted", zero_division=0
            ),
            "recall": recall_score(y_test, pred, average="weighted", zero_division=0),
            "f1_score": f1_score(y_test, pred, average="weighted", zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, pred, labels=labels).tolist(),
            "classification_report": classification_report(
                y_test, pred, labels=labels, zero_division=0
            ),
        }

    # =====================================================
    # SAVE MODEL AND METADATA
    # =====================================================
    def save_model_and_metadata(self, use_synthetic, min_class_size, dataset_size):
        os.makedirs("models", exist_ok=True)

        model_package = {
            "model": self.best_model,
            "best_model_name": self.best_model_name,
            "original_feature_names": self.original_feature_names,
            "feature_names": self.feature_names,
            "selected_features": self.selected_features,
            "imputer": self.imputer,
            "selector": self.selector,
            "risk_label_mapping": self.risk_label_mapping,
            "classification_type": "multi-class",
        }

        with open("models/best_microvascular_model.pkl", "wb") as f:
            pickle.dump(model_package, f)

        metadata = {
            "final_selected_model": self.best_model_name,
            "classification_type": "multi-class",
            "risk_label_mapping": self.risk_label_mapping,
            "all_results": self.results,
            "synthetic_used": use_synthetic,
            "min_class_size": int(min_class_size),
            "dataset_size": int(dataset_size),
            "original_feature_names": self.original_feature_names,
            "selected_features": self.selected_features,
            "final_model_features": self.feature_names,
        }

        with open("models/model_results.json", "w") as f:
            json.dump(metadata, f, indent=4)

    # =====================================================
    # TRAIN ALL MODELS
    # =====================================================
    def train_all_models(self, features_csv, use_synthetic=False):
        df = pd.read_csv(features_csv)

        print("\n=====================================================")
        print("DATASET LOADED")
        print("=====================================================")
        print("\nDataset Shape:", df.shape)
        print("\nColumns:", df.columns.tolist())

        for col in ["record_name", "channel", "dataset_origin"]:
            if col in df.columns:
                df = df.drop(columns=[col])

        # Generate true Low / Medium / High risk labels from biomarkers
        df = self.create_multiclass_risk_labels(df)

        if "risk_label" not in df.columns:
            raise ValueError("risk_label column not found in features CSV.")

        df = df.dropna(subset=["risk_label"])

        # risk_score_generated is used only to derive labels and should not become a predictor
        drop_target_cols = ["risk_label"]
        if "risk_score_generated" in df.columns:
            drop_target_cols.append("risk_score_generated")

        X = df.drop(columns=drop_target_cols)
        y = df["risk_label"].astype(int)

        X = X.select_dtypes(include=[np.number])
        self.original_feature_names = list(X.columns)

        self.imputer = SimpleImputer(strategy="mean")
        X_imputed = self.imputer.fit_transform(X)

        print("\n=====================================================")
        print("CLASS DISTRIBUTION")
        print("=====================================================")
        print(pd.Series(y).value_counts().sort_index())

        self.selector = SelectKBest(score_func=f_classif, k=min(10, X_imputed.shape[1]))

        X_selected = self.selector.fit_transform(X_imputed, y)

        self.selected_features = [
            self.original_feature_names[i]
            for i in self.selector.get_support(indices=True)
        ]

        self.feature_names = self.selected_features

        print("\nSelected Features:", self.selected_features)

        if use_synthetic:
            print("\n⚠️ Using SMOTE oversampling to balance dataset...")

            class_counts_before = pd.Series(y).value_counts()
            min_count_before = class_counts_before.min()

            if min_count_before >= 2:
                k_neighbors = max(1, min(5, min_count_before - 1))
                smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
                X_selected, y = smote.fit_resample(X_selected, y)

                print("\nBalanced Class Distribution:")
                print(pd.Series(y).value_counts().sort_index())
            else:
                print("⚠️ SMOTE skipped because one class has fewer than 2 samples.")

        class_counts = pd.Series(y).value_counts()
        min_class_size = class_counts.min()

        print("\n=====================================================")
        print("TRAIN / TEST SPLIT")
        print("=====================================================")

        if min_class_size < 2 or len(X_selected) < 10:
            print("⚠️ Small dataset detected. Using NON-stratified split.")
            X_train, X_test, y_train, y_test = train_test_split(
                X_selected, y, test_size=0.25, random_state=42
            )
        else:
            print("✅ Using stratified split.")
            X_train, X_test, y_train, y_test = train_test_split(
                X_selected, y, test_size=0.25, stratify=y, random_state=42
            )

        print("\nTraining Set Shape:", X_train.shape)
        print("Testing Set Shape :", X_test.shape)

        print("\n=====================================================")
        print("MODEL TRAINING")
        print("=====================================================")

        model_candidates = self.get_model_candidates()

        for name, model in model_candidates.items():
            print(f"\n🔹 Training {name}...")

            try:
                if name == "Random Forest":
                    param_grid = {
                        "n_estimators": [100, 200],
                        "max_depth": [5, 10, None],
                        "min_samples_leaf": [2, 5, 10],
                    }
                    model = self.tune_hyperparameters(
                        model, param_grid, X_train, y_train
                    )

                elif name == "Gradient Boosting":
                    param_grid = {
                        "n_estimators": [100, 200],
                        "max_depth": [3, 5],
                        "min_samples_leaf": [2, 5],
                    }
                    model = self.tune_hyperparameters(
                        model, param_grid, X_train, y_train
                    )

                elif name == "XGBoost":
                    param_grid = {
                        "n_estimators": [100, 200],
                        "max_depth": [3, 5],
                        "min_child_weight": [1, 5],
                    }
                    model = self.tune_hyperparameters(
                        model, param_grid, X_train, y_train
                    )

                pipeline = Pipeline([("scaler", StandardScaler()), ("model", model)])

                pipeline.fit(X_train, y_train)

                metrics = self.evaluate_model(pipeline, X_test, y_test)

                self.results[name] = metrics
                self.models[name] = pipeline

                print(f"  → Accuracy : {metrics['accuracy']:.4f}")
                print(f"  → Precision: {metrics['precision']:.4f}")
                print(f"  → Recall   : {metrics['recall']:.4f}")
                print(f"  → F1 Score : {metrics['f1_score']:.4f}")
                print("Confusion Matrix:\n", metrics["confusion_matrix"])
                print("Classification Report:\n", metrics["classification_report"])

                if name in ["Random Forest", "Gradient Boosting", "XGBoost"]:
                    try:
                        base_model = pipeline.named_steps["model"]
                        scaled_X_test = pipeline.named_steps["scaler"].transform(X_test)

                        explainer = shap.TreeExplainer(base_model)
                        shap_values = explainer.shap_values(scaled_X_test)

                        import matplotlib.pyplot as plt

                        shap.summary_plot(
                            shap_values,
                            scaled_X_test,
                            feature_names=self.selected_features,
                            show=False,
                        )

                        plt.savefig(
                            f"models/shap_summary_{name.replace(' ', '_')}.png",
                            dpi=300,
                            bbox_inches="tight",
                        )
                        plt.close()

                        print(
                            f"  → SHAP summary plot saved as "
                            f"models/shap_summary_{name.replace(' ', '_')}.png"
                        )

                    except Exception as e:
                        print(f"  ⚠️ SHAP summary skipped for {name}: {str(e)}")

            except Exception as e:
                print(f"❌ Failed training {name}")
                print(f"Reason: {str(e)}")

        if len(self.results) == 0:
            raise Exception("No models were successfully trained.")

        # =====================================================
        # FINAL MODEL SELECTION
        # XGBoost is selected as final deployment model because
        # it aligns with the study's SHAP explainability and
        # probability-based risk stratification requirements.
        # =====================================================
        if "XGBoost" in self.models:
            self.best_model_name = "XGBoost"
        else:
            self.best_model_name = max(
                self.results, key=lambda m: self.results[m]["f1_score"]
            )

        self.best_model = self.models[self.best_model_name]

        print("\n=====================================================")
        print("FINAL SELECTED MODEL")
        print("=====================================================")
        print(f"🏆 {self.best_model_name}")

        self.save_model_and_metadata(
            use_synthetic=use_synthetic,
            min_class_size=min_class_size,
            dataset_size=len(X_selected),
        )

        return self.best_model, self.results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Microvascular Modeling Module")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use SMOTE synthetic balancing if possible",
    )

    args = parser.parse_args()

    modeling = MicrovascularModelingImproved()

    best_model, results = modeling.train_all_models(
        "features/PPG_hemodynamic_features.csv", use_synthetic=args.synthetic
    )

    print("\n=====================================================")
    print("MODEL COMPARISON SUMMARY")
    print("=====================================================")

    for model_name, metrics in results.items():
        print(f"\n{model_name}")
        print(f"  Accuracy : {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall   : {metrics['recall']:.4f}")
        print(f"  F1 Score : {metrics['f1_score']:.4f}")
        print("Confusion Matrix:\n", metrics["confusion_matrix"])
        print("Classification Report:\n", metrics["classification_report"])

    print("\n=====================================================")
    print("FINAL OUTPUT")
    print("=====================================================")
    print(f"\n🏆 Final Selected Model:\n   → {modeling.best_model_name}")
    print("\n📁 Saved Files:")
    print("   - models/best_microvascular_model.pkl")
    print("   - models/model_results.json")
    print("\n🎉 Multi-class modeling module completed successfully.")
