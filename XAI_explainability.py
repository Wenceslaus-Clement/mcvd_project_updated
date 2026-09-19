# =====================================================
# PROJECT: Explainable AI for Microvascular Disease Detection
# MODULE  : XAI_explainability.py
# Thesis Section: 3.5 Explainable AI (XAI) Layer - SHAP
# =====================================================

import os
import json
import pickle

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt


class MicrovascularXAIExplainerImproved:
    """
    SHAP-based explainability layer.

    This module supports:
    - Loading the best saved model package.
    - Handling binary and multi-class classification.
    - Generating global SHAP explanations.
    - Generating local SHAP explanations.
    - Saving figures, SHAP values, and metadata.
    """

    def __init__(
        self,
        model_path="models/best_microvascular_model.pkl",
        features_path="features/PPG_hemodynamic_features.csv",
    ):
        self.model_path = model_path
        self.features_path = features_path

        self.model_package = None
        self.model = None
        self.base_model = None

        self.X = None
        self.X_shap = None
        self.feature_names = None

        self.explainer = None
        self.is_multiclass = False

        os.makedirs("xai_outputs", exist_ok=True)

    # ------------------ LOADING ------------------
    def load_model_and_data(self):
        with open(self.model_path, "rb") as f:
            loaded = pickle.load(f)

        if isinstance(loaded, dict):
            self.model_package = loaded
            self.model = loaded.get("model")
        else:
            self.model_package = {
                "model": loaded,
                "original_feature_names": None,
                "selected_features": None,
                "feature_names": None,
                "imputer": None,
                "selector": None,
            }
            self.model = loaded

        if self.model is None:
            raise ValueError("No model found inside the saved model file.")

        df = pd.read_csv(self.features_path)

        for col in [
            "risk_label",
            "risk_score_generated",
            "record_name",
            "channel",
            "dataset_origin",
        ]:
            if col in df.columns:
                df = df.drop(columns=[col])

        df = df.select_dtypes(include=[np.number])
        df = df.replace([np.inf, -np.inf], np.nan).fillna(0)

        original_feature_names = self.model_package.get("original_feature_names")
        selected_features = self.model_package.get("selected_features")
        feature_names = self.model_package.get("feature_names")
        imputer = self.model_package.get("imputer")
        selector = self.model_package.get("selector")

        if original_feature_names is not None:
            for col in original_feature_names:
                if col not in df.columns:
                    df[col] = 0

            X_original = df[original_feature_names]

            if imputer is not None:
                X_imputed = imputer.transform(X_original)
            else:
                X_imputed = X_original.values

            if selector is not None:
                X_selected = selector.transform(X_imputed)
            else:
                X_selected = X_imputed

            final_columns = selected_features or feature_names

            if final_columns is None:
                final_columns = [f"feature_{i}" for i in range(X_selected.shape[1])]

            self.X = pd.DataFrame(X_selected, columns=final_columns)

        elif feature_names is not None:
            for col in feature_names:
                if col not in df.columns:
                    df[col] = 0

            self.X = df[feature_names]

        else:
            self.X = df

        self.feature_names = self.X.columns.tolist()

        try:
            self.base_model = self.model.named_steps["model"]
            n_classes = getattr(self.base_model, "n_classes_", 2)
        except Exception:
            self.base_model = self.model
            n_classes = getattr(self.base_model, "n_classes_", 2)

        self.is_multiclass = int(n_classes) > 2

        print(f"✅ Model and features loaded. Multi-class: {self.is_multiclass}")
        print(f"✅ Using {len(self.feature_names)} model-compatible features for SHAP.")

    # ------------------ EXPLAINER ------------------
    def create_explainer(self):
        if self.model is None or self.X is None:
            raise ValueError("Model and data must be loaded before creating explainer.")

        try:
            if (
                hasattr(self.model, "named_steps")
                and "scaler" in self.model.named_steps
            ):
                scaled_values = self.model.named_steps["scaler"].transform(
                    self.X.values
                )
                self.X_shap = pd.DataFrame(scaled_values, columns=self.feature_names)
            else:
                self.X_shap = self.X.copy()

            self.explainer = shap.TreeExplainer(self.base_model)
            print("✅ SHAP TreeExplainer created.")

        except Exception as e:
            print(f"⚠️ TreeExplainer unavailable: {str(e)}")
            print("Creating KernelExplainer instead. This may be slower.")

            background = shap.sample(self.X, min(100, len(self.X)))

            def predict_function(data):
                data_df = pd.DataFrame(data, columns=self.feature_names)

                if hasattr(self.model, "predict_proba"):
                    return self.model.predict_proba(data_df.values)

                return self.model.predict(data_df.values)

            self.X_shap = self.X.copy()
            self.explainer = shap.KernelExplainer(predict_function, background)
            print("✅ SHAP KernelExplainer created.")

    def _get_shap_array_for_plot(self, shap_values):
        """
        Prepare SHAP values for global summary plots.
        """
        if isinstance(shap_values, list):
            return np.mean([np.abs(sv) for sv in shap_values], axis=0)

        shap_values_array = np.asarray(shap_values)

        if shap_values_array.ndim == 3:
            # Multi-class case: use the high-risk class where available.
            target_class = 2 if shap_values_array.shape[2] > 2 else 1
            return shap_values_array[:, :, target_class]

        return shap_values_array

    def _get_local_shap_values(self, shap_values, sample_index=0, pred_class=0):
        """
        Extract local SHAP values for one sample.
        """
        if isinstance(shap_values, list):
            sv = shap_values[int(pred_class)][0]
            base_value = self.explainer.expected_value[int(pred_class)]

        else:
            shap_values_array = np.asarray(shap_values)

            if shap_values_array.ndim == 3:
                target_class = int(pred_class)
                sv = shap_values_array[0, :, target_class]
                base_value = self.explainer.expected_value[target_class]
            elif shap_values_array.ndim == 2:
                sv = shap_values_array[0]
                base_value = self.explainer.expected_value
            else:
                sv = shap_values_array
                base_value = self.explainer.expected_value

        if isinstance(base_value, (list, np.ndarray)):
            base_value = np.asarray(base_value).flatten()[0]

        return sv, base_value

    # ------------------ GLOBAL EXPLANATIONS ------------------
    def global_explanations(self, max_display=15):
        print("\n=== Generating Global SHAP Explanations ===")

        if self.explainer is None:
            raise ValueError("Explainer has not been created.")

        shap_values = self.explainer.shap_values(self.X_shap)
        shap_for_summary = self._get_shap_array_for_plot(shap_values)

        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            shap_for_summary,
            self.X_shap,
            feature_names=self.feature_names,
            show=False,
            max_display=max_display,
        )
        plt.title("SHAP Summary Plot - Global Feature Importance")
        plt.tight_layout()
        plt.savefig("xai_outputs/shap_summary_plot.png", dpi=300, bbox_inches="tight")
        plt.close()

        plt.figure(figsize=(10, 7))
        shap.summary_plot(
            shap_for_summary,
            self.X_shap,
            feature_names=self.feature_names,
            plot_type="bar",
            show=False,
            max_display=max_display,
        )
        plt.title("SHAP Feature Importance (Mean |SHAP Value|)")
        plt.tight_layout()
        plt.savefig(
            "xai_outputs/shap_feature_importance.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        shap_df = pd.DataFrame(shap_for_summary, columns=self.feature_names)
        shap_df.to_csv("xai_outputs/shap_values_global.csv", index=False)

        meta = {
            "num_samples": int(self.X.shape[0]),
            "num_features": int(self.X.shape[1]),
            "feature_names": self.feature_names,
            "is_multiclass": bool(self.is_multiclass),
        }

        with open("xai_outputs/shap_global_metadata.json", "w") as f:
            json.dump(meta, f, indent=4)

        print("✅ Global SHAP explanations saved.")

    # ------------------ LOCAL EXPLANATION ------------------
    def local_explanation(self, sample_index=0):
        print(f"\n=== Local SHAP Explanation for Sample {sample_index} ===")

        if self.explainer is None:
            raise ValueError("Explainer has not been created.")

        if sample_index >= len(self.X):
            raise IndexError(
                f"Sample index {sample_index} is outside dataset length {len(self.X)}."
            )

        x_sample_model = self.X.iloc[[sample_index]]
        x_sample_shap = self.X_shap.iloc[[sample_index]]

        try:
            pred_class = int(self.model.predict(x_sample_model.values)[0])
        except Exception:
            pred_class = 0

        shap_values = self.explainer.shap_values(x_sample_shap)

        sv, base_value = self._get_local_shap_values(
            shap_values,
            sample_index=sample_index,
            pred_class=pred_class,
        )

        explanation = shap.Explanation(
            values=sv,
            base_values=base_value,
            data=x_sample_shap.iloc[0].values,
            feature_names=self.feature_names,
        )

        plt.figure(figsize=(11, 7))
        shap.waterfall_plot(explanation, show=False)
        plt.title(f"SHAP Waterfall Plot - Sample {sample_index}")
        plt.tight_layout()

        out_path = f"xai_outputs/shap_waterfall_sample_{sample_index}.png"
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close()

        contrib = pd.Series(sv, index=self.feature_names).sort_values(
            key=np.abs, ascending=False
        )
        top5 = contrib.head(5)

        print("Top 5 contributing features:")
        print(top5)

        local_df = pd.DataFrame([sv], columns=self.feature_names)
        local_df.to_csv(
            f"xai_outputs/shap_values_sample_{sample_index}.csv", index=False
        )

        return {
            "sample_index": int(sample_index),
            "predicted_class": int(pred_class),
            "top_features": {k: float(v) for k, v in top5.to_dict().items()},
            "image_path": out_path,
        }

    # ------------------ FULL XAI PIPELINE ------------------
    def run_full_xai(self, local_indices=(0, 3, 7)):
        self.load_model_and_data()
        self.create_explainer()
        self.global_explanations()

        local_results = []

        for idx in local_indices:
            if idx < len(self.X):
                res = self.local_explanation(sample_index=idx)
                local_results.append(res)

        with open("xai_outputs/shap_local_summary.json", "w") as f:
            json.dump(local_results, f, indent=4)

        print("\n✅ Full XAI analysis completed.")
        print("   Global + local SHAP outputs saved in 'xai_outputs/'.")


# ====================== Usage Example ======================
if __name__ == "__main__":
    explainer = MicrovascularXAIExplainerImproved(
        model_path="models/best_microvascular_model.pkl",
        features_path="features/PPG_hemodynamic_features.csv",
    )

    explainer.run_full_xai(local_indices=(0, 3, 7))

    print("\n==============================================")
    print("   XAI MODULE EXECUTION SUMMARY")
    print("==============================================")
    print("Global explanations saved:")
    print("  → xai_outputs/shap_summary_plot.png")
    print("  → xai_outputs/shap_feature_importance.png")
    print("  → xai_outputs/shap_values_global.csv")
    print("  → xai_outputs/shap_global_metadata.json")

    print("\nLocal explanations saved for samples 0, 3, and 7:")
    print("  → xai_outputs/shap_waterfall_sample_0.png")
    print("  → xai_outputs/shap_waterfall_sample_3.png")
    print("  → xai_outputs/shap_waterfall_sample_7.png")
    print("  → xai_outputs/shap_values_sample_*.csv")
    print("  → xai_outputs/shap_local_summary.json")

    print("\n🎉 XAI module test completed successfully.")
