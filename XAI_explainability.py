# =====================================================
# PROJECT: Explainable AI for Microvascular Disease Detection
# MODULE  : 5_xai_explainability_improved.py
# Thesis Section: 3.5 Explainable AI (XAI) Layer – SHAP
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
    Improved SHAP-based explainability layer.
    - Works with best saved model
    - Supports binary and multi-class
    - Global + local explanations
    - Saves figures, SHAP values, and metadata
    """

    def __init__(self,
                 model_path="models/best_microvascular_model.pkl",
                 features_path="features/PPG_hemodynamic_features.csv"):
        self.model_path = model_path
        self.features_path = features_path

        self.model = None
        self.X = None
        self.feature_names = None
        self.explainer = None
        self.is_multiclass = False

        os.makedirs("xai_outputs", exist_ok=True)

    # ------------------ LOADING ------------------
    def load_model_and_data(self):
        with open(self.model_path, "rb") as f:
            self.model = pickle.load(f)

        df = pd.read_csv(self.features_path)

        if "risk_label" in df.columns:
            df = df.drop("risk_label", axis=1)

        # Keep only numeric columns
        self.X = df.select_dtypes(include=[np.number])
        self.feature_names = self.X.columns.tolist()

        try:
            n_classes = self.model.named_steps["model"].n_classes_
            self.is_multiclass = n_classes > 2
        except Exception:
            self.is_multiclass = False

        print(f"✅ Model and features loaded. Multi-class: {self.is_multiclass}")
        print(f"✅ Using {len(self.feature_names)} numeric features for SHAP.")

    # ------------------ EXPLAINER ------------------
    def create_explainer(self):
        base_model = self.model
        if isinstance(base_model, dict):
            if "model" in base_model:
                base_model = base_model["model"]
            elif "estimator" in base_model:
                base_model = base_model["estimator"]

        try:
            base_model = base_model.named_steps["model"]
        except Exception:
            pass

        try:
            self.explainer = shap.TreeExplainer(base_model)
            print("✅ SHAP TreeExplainer created.")
        except shap.utils._exceptions.InvalidModelError:
            background = shap.sample(self.X, 100)
            self.explainer = shap.KernelExplainer(base_model.predict, background)
            print("✅ SHAP KernelExplainer created (non-tree model).")

    # ------------------ GLOBAL EXPLANATIONS ------------------
    def global_explanations(self, max_display=15):
        print("\n=== Generating Global SHAP Explanations ===")

        shap_values = self.explainer.shap_values(self.X)

        if isinstance(shap_values, list):
            shap_abs = np.mean([np.abs(sv) for sv in shap_values], axis=0)
            shap_for_summary = shap_abs
        else:
            if shap_values.ndim == 3:
                shap_for_summary = shap_values[:, :, 1]  # class 1 contributions
            else:
                shap_for_summary = shap_values

        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            shap_for_summary,
            self.X,
            feature_names=self.feature_names,
            show=False,
            max_display=max_display
        )
        plt.title("SHAP Summary Plot - Global Feature Importance")
        plt.tight_layout()
        plt.savefig("xai_outputs/shap_summary_plot.png", dpi=300, bbox_inches="tight")
        plt.close()

        plt.figure(figsize=(10, 7))
        shap.summary_plot(
            shap_for_summary,
            self.X,
            feature_names=self.feature_names,
            plot_type="bar",
            show=False,
            max_display=max_display
        )
        plt.title("SHAP Feature Importance (Mean |SHAP Value|)")
        plt.tight_layout()
        plt.savefig("xai_outputs/shap_feature_importance.png", dpi=300, bbox_inches="tight")
        plt.close()

        shap_df = pd.DataFrame(shap_for_summary, columns=self.feature_names)
        shap_df.to_csv("xai_outputs/shap_values_global.csv", index=False)

        meta = {
            "num_samples": int(self.X.shape[0]),
            "num_features": int(self.X.shape[1]),
            "feature_names": self.feature_names
        }
        with open("xai_outputs/shap_global_metadata.json", "w") as f:
            json.dump(meta, f, indent=4)

        print("✅ Global SHAP explanations saved.")

    # ------------------ LOCAL EXPLANATION ------------------
    def local_explanation(self, sample_index=0):
        print(f"\n=== Local SHAP Explanation for Sample {sample_index} ===")

        x_sample = self.X.iloc[[sample_index]]
        shap_values = self.explainer.shap_values(x_sample)

        if isinstance(shap_values, list):
            try:
                pred_class = self.model.predict(x_sample)[0]
            except Exception:
                pred_class = 0
            sv = shap_values[pred_class][0]
            base_value = self.explainer.expected_value[pred_class]
            if isinstance(base_value, (list, np.ndarray)):
                base_value = base_value[0]
        else:
            if shap_values.ndim == 2:
                sv = shap_values[0]
            elif shap_values.ndim == 3:
                sv = shap_values[0, :, 1]  # class 1
            else:
                sv = shap_values
            base_value = self.explainer.expected_value
            if isinstance(base_value, (list, np.ndarray)):
                base_value = base_value[0]

        explanation = shap.Explanation(
            values=sv,
            base_values=base_value,
            data=x_sample.iloc[0],
            feature_names=self.feature_names
        )

        plt.figure(figsize=(11, 7))
        shap.waterfall_plot(explanation, show=False)
        plt.title(f"SHAP Waterfall Plot - Sample {sample_index}")
        plt.tight_layout()
        out_path = f"xai_outputs/shap_waterfall_sample_{sample_index}.png"
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close()

        contrib = pd.Series(sv, index=self.feature_names).sort_values(key=np.abs, ascending=False)
        top5 = contrib.head(5)

        print("Top 5 contributing features:")
        print(top5)

        local_df = pd.DataFrame([sv], columns=self.feature_names)
        local_df.to_csv(f"xai_outputs/shap_values_sample_{sample_index}.csv", index=False)

        return {
            "sample_index": sample_index,
            "top_features": top5.to_dict(),
            "image_path": out_path
        }

    # ------------------ FULL XAI PIPELINE ------------------
    def run_full_xai(self, local_indices=(0, 5)):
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
        features_path="features/PPG_hemodynamic_features.csv"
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
