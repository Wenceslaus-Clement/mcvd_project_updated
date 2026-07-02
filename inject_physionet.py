# =====================================================
# PROJECT: Explainable AI for Microvascular Disease Detection
# MODULE  : inject_physionet.py
# PURPOSE : Convert PhysioNet WFDB records (PPG/ABP) into features CSV
# =====================================================

import os
import wfdb
import pandas as pd
import numpy as np
from datetime import datetime

from preprocessing import HemodynamicPreprocessorImproved
from feature_extraction import HemodynamicFeatureExtractorImproved

# Point to your downloaded MIMIC folder (nested path)
DATA_DIRS = [
    r"C:\Users\User\Documents\Documents\mcvd_project_updated\mimic3wdb-matched\1.0\mimic3wdb-matched\1.0",
]

OUTPUT_CSV = "features/PPG_hemodynamic_features.csv"
LOG_FILE = "data/logs/skipped_records.csv"


# ------------------ Helpers ------------------
def is_layout_or_non_signal(record_name: str) -> bool:
    """Detect PhysioNet layout or non-signal files."""
    return record_name.endswith("_layout") or record_name.endswith("n")


def log_skipped(record_name, reason, fs=None):
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, "a") as f:
        f.write(f"{timestamp},{record_name},{fs if fs else 'N/A'},{reason}\n")


# ------------------ Record Processing ------------------
def process_record(record_path):
    record_name = os.path.basename(record_path)

    # Skip layout/non-signal files
    if is_layout_or_non_signal(record_name):
        print(f"⚠️ Skipping non-signal file: {record_name}")
        log_skipped(record_name, reason="layout/non-signal file")
        return None

    try:
        record = wfdb.rdrecord(record_path)
    except Exception as e:
        print(f"⚠️ Could not read {record_path}: {e}")
        log_skipped(record_name, reason=f"read error: {str(e)}")
        return None

    # Find PPG/ABP channel
    possible_ppg_names = ["Pleth", "PPG", "Pulse", "ABP", "ART"]
    idx = None
    for name in possible_ppg_names:
        for i, sig in enumerate(record.sig_name):
            if name.lower() in sig.lower():
                idx = i
                break
        if idx is not None:
            break

    if idx is None:
        log_skipped(record_name, reason="no PPG/ABP channel found", fs=record.fs)
        return None

    signal = record.p_signal[:, idx]

    # Skip signals that are too short
    if len(signal) < 20:
        print(f"⚠️ Skipping {record_name}: signal too short ({len(signal)} samples)")
        log_skipped(record_name, reason="signal too short", fs=record.fs)
        return None

    # Skip signals with unrealistic sampling frequency
    if record.fs is None or record.fs <= 1:
        print(f"⚠️ Skipping {record_name}: fs={record.fs} Hz too low")
        log_skipped(record_name, reason="fs too low", fs=record.fs)
        return None

    try:
        pre = HemodynamicPreprocessorImproved(fs=record.fs)
        processed = pre.preprocess(signal, name=record_name)

        extractor = HemodynamicFeatureExtractorImproved(fs=record.fs)
        features = extractor.extract_features(processed, channel_name=record.sig_name[idx])

        stiffness = features.get("stiffness_index", np.nan)
        augmentation = features.get("augmentation_index", np.nan)

        if not np.isnan(stiffness) and stiffness > 8:
            features["risk_label"] = 1
        elif not np.isnan(augmentation) and augmentation > 3:
            features["risk_label"] = 1
        else:
            features["risk_label"] = 0

        return features

    except Exception as e:
        print(f"❌ Failed processing {record_name}: {str(e)}")
        log_skipped(record_name, reason=f"processing error: {str(e)}", fs=record.fs)
        return None


# ------------------ Main ------------------
def main():
    all_features = []
    processed_count = 0
    skipped_count = 0

    for data_dir in DATA_DIRS:
        print(f"📂 Scanning {data_dir}...")

        hea_files = []
        for root, dirs, files in os.walk(data_dir):
            for fname in files:
                if fname.endswith(".hea"):
                    record_name = os.path.splitext(fname)[0]
                    record_path = os.path.join(root, record_name)
                    hea_files.append(record_path)

        total_records = len(hea_files)
        print(f"🔎 Found {total_records} records to process.")

        for idx, record_path in enumerate(hea_files, start=1):
            print(f"🔹 Processing {idx}/{total_records}: {os.path.basename(record_path)}")
            feats = process_record(record_path)
            if feats is not None:
                feats["record_name"] = os.path.basename(record_path)
                feats["dataset_origin"] = os.path.basename(data_dir)
                all_features.append(feats)
                processed_count += 1
            else:
                skipped_count += 1

    if not all_features:
        print("❌ No features extracted.")
        return

    df_new = pd.DataFrame(all_features)

    if os.path.exists(OUTPUT_CSV):
        df_old = pd.read_csv(OUTPUT_CSV)
        df_combined = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_combined = df_new

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    df_combined.to_csv(OUTPUT_CSV, index=False)

    # ✅ Summary
    print("\n=====================================================")
    print("INGESTION SUMMARY")
    print("=====================================================")
    print(f"✅ Features saved to {OUTPUT_CSV}")
    print(f"   Total records processed successfully: {processed_count}")
    print(f"   Total records skipped: {skipped_count}")
    print(f"   Final dataset size: {len(df_combined)}")

    # Percentage breakdown
    total_scanned = processed_count + skipped_count
    if total_scanned > 0:
        usable_pct = (processed_count / total_scanned) * 100
        skipped_pct = (skipped_count / total_scanned) * 100
        print(f"   Usable: {usable_pct:.1f}% ({processed_count}/{total_scanned})")
        print(f"   Skipped: {skipped_pct:.1f}% ({skipped_count}/{total_scanned})")

    # ✅ Class distribution preview
    print("\n=====================================================")
    print("CLASS DISTRIBUTION (risk_label)")
    print("=====================================================")
    print(df_combined["risk_label"].value_counts())


if __name__ == "__main__":
    main()
