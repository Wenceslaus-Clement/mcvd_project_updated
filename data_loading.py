# =====================================================
# PROJECT: Explainable AI for Microvascular Disease Detection
# MODULE  : data_loading.py
# =====================================================

import os
import json
import pandas as pd
import wfdb


class MIMICDataLoader:
    """
    Local-only MIMIC waveform loader:
    - Reads .hea/.dat directly from disk
    - Correct channel extraction
    """

    def __init__(self, mimic_dir="mimic3wdb-matched/1.0", save_dir="data/raw"):
        self.mimic_dir = os.path.abspath(mimic_dir).replace("\\", "/")
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    def discover_records(self):
        record_names = []
        for root, dirs, files in os.walk(self.mimic_dir):
            for f in files:
                if f.endswith(".hea"):
                    full_path = os.path.join(root, f)
                    rel_path = os.path.relpath(full_path, self.mimic_dir)
                    record_name = rel_path.replace(".hea", "").replace("\\", "/")
                    record_names.append(record_name)

        if len(record_names) == 0:
            print(f"❌ No .hea files found in: {self.mimic_dir}")
        else:
            print(f"📌 Found {len(record_names)} WFDB records.")

        return sorted(record_names)

    def load_single_record(self, record_name):
        try:
            full_path = os.path.join(self.mimic_dir, record_name).replace("\\", "/")
            record = wfdb.rdrecord(full_path)

            signals = record.p_signal
            channels = record.sig_name
            fs = record.fs

            # Expanded channel list
            valid_channels = ['Pleth', 'PPG', 'ABP', 'ART', 'SpO2', 'RESP', 'NBP', 'ECG']
            extracted = {ch: signals[:, i] for i, ch in enumerate(channels) if ch in valid_channels}

            if len(extracted) == 0:
                print(f"⚠ No PPG/ABP channels found in {record_name}. Skipping.")
                return None

            safe_name = record_name.replace("/", "_")
            df = pd.DataFrame(extracted)
            df.to_csv(f"{self.save_dir}/{safe_name}_raw.csv", index=False)

            metadata = {
                "record_name": record_name,
                "sampling_frequency": fs,
                "channels_available": channels,
                "channels_extracted": list(extracted.keys()),
                "num_samples": len(signals)
            }
            with open(f"{self.save_dir}/{safe_name}_metadata.json", "w") as f:
                json.dump(metadata, f, indent=4)

            print(f"✅ Loaded and saved: {record_name}")
            return df, metadata

        except Exception as e:
            print(f"❌ Error loading {record_name}: {e}")
            return None

    def load_batch(self, record_list):
        summary = []
        for rec in record_list:
            result = self.load_single_record(rec)
            if result is not None:
                df, metadata = result
                summary.append(metadata)

        print(f"\n📌 Batch loading complete. {len(summary)} valid records processed.\n")
        return summary


class PhysioNetDataLoader:
    """
    Local-only PhysioNet waveform loader:
    - Reads .hea/.dat directly from disk
    - Extracts PPG/ABP channels (expanded list)
    """

    def __init__(self, physio_dir="physionet.org/files", save_dir="data/raw"):
        self.physio_dir = os.path.abspath(physio_dir).replace("\\", "/")
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    def discover_records(self):
        record_names = []
        for root, dirs, files in os.walk(self.physio_dir):
            for f in files:
                if f.endswith(".hea"):
                    full_path = os.path.join(root, f)
                    rel_path = os.path.relpath(full_path, self.physio_dir)
                    record_name = rel_path.replace(".hea", "").replace("\\", "/")
                    record_names.append(record_name)

        if len(record_names) == 0:
            print(f"❌ No .hea files found in: {self.physio_dir}")
        else:
            print(f"📌 Found {len(record_names)} WFDB records.")

        return sorted(record_names)

    def load_single_record(self, record_name):
        try:
            full_path = os.path.join(self.physio_dir, record_name).replace("\\", "/")
            record = wfdb.rdrecord(full_path)

            signals = record.p_signal
            channels = record.sig_name
            fs = record.fs

            # Expanded channel list
            valid_channels = ['Pleth', 'PPG', 'ABP', 'ART', 'SpO2', 'RESP', 'NBP', 'ECG']
            extracted = {ch: signals[:, i] for i, ch in enumerate(channels) if ch in valid_channels}

            if len(extracted) == 0:
                print(f"⚠ No PPG/ABP channels found in {record_name}. Skipping.")
                return None

            safe_name = record_name.replace("/", "_")
            df = pd.DataFrame(extracted)
            df.to_csv(f"{self.save_dir}/{safe_name}_raw.csv", index=False)

            metadata = {
                "record_name": record_name,
                "sampling_frequency": fs,
                "channels_available": channels,
                "channels_extracted": list(extracted.keys()),
                "num_samples": len(signals)
            }
            with open(f"{self.save_dir}/{safe_name}_metadata.json", "w") as f:
                json.dump(metadata, f, indent=4)

            print(f"✅ Loaded and saved: {record_name}")
            return df, metadata

        except Exception as e:
            print(f"❌ Error loading {record_name}: {e}")
            return None

    def load_batch(self, record_list):
        summary = []
        for rec in record_list:
            result = self.load_single_record(rec)
            if result is not None:
                df, metadata = result
 
        print(f"\n📌 Batch loading complete. {len(summary)} valid records processed.\n")
        return summary
