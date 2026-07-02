# =====================================================
# PROJECT: Explainable AI for Microvascular Disease Detection
# MODULE  : pipeline.py
# =====================================================

import numpy as np
import os
import json
import pandas as pd
from data_loading import MIMICDataLoader, PhysioNetDataLoader
from preprocessing import HemodynamicPreprocessorImproved, load_signal_csv

# ------------------ STEP 1: DATA LOADING ------------------
def step_1_load():
    print("\n==================== STEP 1: DATA LOADING ====================")

    all_records = []

    # Load MIMIC records
    mimic_loader = MIMICDataLoader(mimic_dir="mimic3wdb-matched/1.0", save_dir="data/raw")
    mimic_records = mimic_loader.discover_records()
    if len(mimic_records) > 0:
        print(f"📌 Found {len(mimic_records)} MIMIC records. Loading all...")
        mimic_loader.load_batch(mimic_records)
        all_records.extend(mimic_records)
    else:
        print("⚠️ No MIMIC records found.")

    # Load PhysioNet records
    physio_loader = PhysioNetDataLoader(physio_dir="physionet.org/files", save_dir="data/raw")
    physio_records = physio_loader.discover_records()
    if len(physio_records) > 0:
        print(f"📌 Found {len(physio_records)} PhysioNet records. Loading all...")
        physio_loader.load_batch(physio_records)
        all_records.extend(physio_records)
    else:
        print("⚠️ No PhysioNet records found.")

    if len(all_records) == 0:
        print("❌ No records found in either dataset.")
        return []

    print(f"\n📌 Batch loading complete. {len(all_records)} valid records processed.\n")
    return all_records


# ------------------ STEP 2: PREPROCESSING ------------------
def step_2_preprocess(record_name):
    print("\n==================== STEP 2: PREPROCESSING ====================")

    try:
        df, record_csv = load_signal_csv(record_name)
        channel_name = df.columns[0]
        signal = df[channel_name].values

        pre = HemodynamicPreprocessorImproved(fs=125.0)
        processed = pre.preprocess(signal, name=record_name.replace("/", "_"))

        print(f"\nPreprocessing Completed for {record_name}:")
        print(f"  Channel: {channel_name}")
        print(f"  Peaks detected: {len(processed['peaks'])}")
        print(f"  Quality score: {processed['quality']:.3f}")
        print(f"  Segments extracted: {len(processed['segments'])}")
        print(f"  Metadata saved to data/processed/{record_name.replace('/', '_')}_metadata.json")

        return processed, channel_name

    except Exception as e:
        print(f"❌ Error preprocessing {record_name}: {e}")
        return None, None


# ------------------ MAIN PIPELINE ------------------
if __name__ == "__main__":
    print("\n==============================================================")
    print("🚀 UNIFIED PIPELINE: MICROVASCULAR DISEASE XAI SYSTEM")
    print("==============================================================")

    # Step 1: Load records
    records = step_1_load()
    if len(records) == 0:
        print("❌ Pipeline aborted: No records available.")
        exit()

    all_features = []
    processed_example = None

    # Step 2 & 3: Preprocess and extract features
    for record_name in records:
        processed, channel_name = step_2_preprocess(record_name)
        if processed is None:
            print(f"⚠️ Skipping {record_name} due to preprocessing error.")
            continue

        if processed_example is None:
            processed_example = processed

        try:
            denoised = processed["denoised"]
            peaks = processed["peaks"]
            feet = processed["feet"]
            notches = processed["notches"]

            # Heart rate
            if len(peaks) > 1:
                rr_intervals = np.diff(peaks) / 125.0
                heart_rate = 60.0 / np.mean(rr_intervals)
            else:
                heart_rate = None

            # Mean amplitude
            amplitudes = []
            for p, f in zip(peaks, feet):
                if f is not None and f < p:
                    amplitudes.append(denoised[p] - denoised[f])
            mean_amplitude = np.mean(amplitudes) if amplitudes else None

            # Augmentation index
            ai_values = []
            for p, n in zip(peaks, notches):
                if n is not None and n > p:
                    ai_values.append((denoised[n] / denoised[p]) * 100.0)
            augmentation_index = np.mean(ai_values) if ai_values else None

            # Risk label assignment
            stiffness_index = processed.get("stiffness_index", None)
            if stiffness_index is not None and stiffness_index > 10:
                risk_label = 1
            elif augmentation_index is not None and augmentation_index > 5:
                risk_label = 1
            else:
                risk_label = 0

            features = {
                "record_name": record_name,
                "channel": channel_name,
                "heart_rate_bpm": heart_rate,
                "mean_amplitude": mean_amplitude,
                "augmentation_index": augmentation_index,
                "num_peaks": len(peaks),
                "num_segments": len(processed["segments"]),
                "quality_score": processed["quality"],
                "risk_label": risk_label
            }

            all_features.append(features)

        except Exception as e:
            print(f"❌ Error extracting features for {record_name}: {e}")
            continue

        # Save combined features dataset
        os.makedirs("features", exist_ok=True)
        features_csv = "features/PPG_hemodynamic_features.csv"
        feature_df = pd.DataFrame(all_features)
        feature_df.to_csv(features_csv, index=False)

        # ✅ Summary
        processed_count = len(all_features)
        skipped_count = len(records) - processed_count

        print("\n=====================================================")
        print("PIPELINE SUMMARY")
        print("=====================================================")
        print(f"✅ Features saved to {features_csv}")
        print(f"   Total records processed successfully: {processed_count}")
        print(f"   Total records skipped (invalid/too short): {skipped_count}")
        print(f"   Final dataset size: {len(feature_df)}")

        # ✅ Class distribution preview
        print("\n=====================================================")
        print("CLASS DISTRIBUTION (risk_label)")
        print("=====================================================")
        if "risk_label" in feature_df.columns:
            print(feature_df["risk_label"].value_counts())
        else:
            print("⚠️ No risk_label column found in features.")


    # ------------------ STEP 4: MODEL TRAINING ------------------
    print("\n==================== STEP 4: MODEL TRAINING ====================")

    try:
        from sklearn.model_selection import train_test_split
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import classification_report

        feature_df = pd.DataFrame(all_features)

        if len(feature_df) < 3:
            print("⚠️ Not enough samples for train/test split. Training on all data instead.")
            X = feature_df.drop(columns=["record_name", "channel", "risk_label"])
            y = feature_df["risk_label"]

            clf = RandomForestClassifier(n_estimators=100, random_state=42)
            clf.fit(X, y)
            print("\n✅ Model trained on small dataset (no evaluation possible).")
        else:
            X = feature_df.drop(columns=["record_name", "channel", "risk_label"])
            y = feature_df["risk_label"]

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )

            clf = RandomForestClassifier(n_estimators=100, random_state=42)
            clf.fit(X_train, y_train)

            y_pred = clf.predict(X_test)
            print("\nModel Training Completed:")
            print(classification_report(y_test, y_pred))

            print("✅ Pipeline completed successfully through model training stage.")

    except Exception as e:
        print(f"❌ Error in model training: {e}")
        exit()

    # ------------------ STEP 5: EXPLAINABILITY ------------------
    print("\n==================== STEP 5: EXPLAINABILITY ====================")

    try:
        import matplotlib.pyplot as plt
        import shap

        importances = clf.feature_importances_
        feature_names = X.columns
        indices = np.argsort(importances)[::-1]

        print("\nFeature Importance Ranking:")
        for i in indices:
            print(f"  {feature_names[i]}: {importances[i]:.4f}")

        os.makedirs("data/xai", exist_ok=True)
        plt.figure(figsize=(8, 5))
        plt.title("Feature Importance (Random Forest)")
        plt.bar(range(len(importances)), importances[indices], align="center")
        plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45)
        plt.tight_layout()
        plt.savefig("data/xai/feature_importance.png")
        print("\n✅ Feature importance plot saved to data/xai/feature_importance.png")

        explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(X)
        shap.summary_plot(shap_values, X, feature_names=feature_names, show=False)
        plt.savefig("data/xai/shap_summary.png", dpi=300, bbox_inches="tight")
        plt.close()
        print("✅ SHAP summary plot saved to data/xai/shap_summary.png")

    except Exception as e:
        print(f"❌ Error in explainability stage: {e}")
        exit()

    print("\n✅ Pipeline completed successfully through explainability stage.")

    # ------------------ STEP 6: VISUALIZATION ------------------
    print("\n==================== STEP 6: VISUALIZATION ====================")

    try:
        import matplotlib.pyplot as plt

        if processed_example is not None:
            plt.figure(figsize=(12, 5))
            plt.plot(processed_example["denoised"], label="Denoised Signal", color="blue")

            # Mark peaks
            plt.plot(processed_example["peaks"],
                     processed_example["denoised"][processed_example["peaks"]],
                     "ro", label="Systolic Peaks")

            # Mark feet
            feet_points = [f for f in processed_example["feet"] if f is not None]
            plt.plot(feet_points, [processed_example["denoised"][f] for f in feet_points],
                     "go", label="Systolic Feet")

            # Mark notches
            notch_points = [n for n in processed_example["notches"] if n is not None]
            plt.plot(notch_points, [processed_example["denoised"][n] for n in notch_points],
                     "mo", label="Dicrotic Notches")

            plt.title("Signal Visualization (example record)")
            plt.xlabel("Samples")
            plt.ylabel("Amplitude")
            plt.legend()
            plt.tight_layout()

            os.makedirs("data/visualizations", exist_ok=True)
            plot_path = "data/visualizations/example_signal.png"
            plt.savefig(plot_path)

            print("\n✅ Visualization completed.")
            print(f"  Signal plot saved to {plot_path}")
        else:
            print("\n⚠️ No valid record available for visualization.")

    except Exception as e:
        print(f"❌ Error in visualization stage: {e}")
        exit()

    print("\n✅ Pipeline completed successfully through visualization stage.")

    # ------------------ STEP 7: ADVANCED MODELING ------------------
    print("\n==================== STEP 7: ADVANCED MODELING ====================")

    try:
        from modeling import MicrovascularModelingImproved

        modeling = MicrovascularModelingImproved()
        best_model, results = modeling.train_all_models(features_csv)

        print("\nModel Comparison Summary:")
        for model_name, metrics in results.items():
            print(f"\n{model_name}:")
            print(f"  Accuracy: {metrics['accuracy']:.3f}")
            print(f"  F1 Score: {metrics['f1_score']:.3f}")

        print("\n🏆 Best Performing Model:")
        print(f"  → {modeling.best_model_name}")

        print("\n📁 Saved Files:")
        print("  - models/best_microvascular_model.pkl")
        print("  - models/model_results.json")

        print("\n🎉 Advanced modeling completed successfully.")

    except Exception as e:
        print(f"❌ Error in advanced modeling stage: {e}")
