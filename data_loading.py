# =====================================================
# PROJECT: Explainable AI for Microvascular Disease Detection
# MODULE  : data_loading.py
# PURPOSE : Local WFDB waveform loading for MIMIC/PhysioNet records
# =====================================================

import os
import re
import json
from pathlib import Path

import pandas as pd
import wfdb


class BaseWaveformDataLoader:
    """
    Base local-only waveform loader.

    It reads WFDB .hea/.dat records from disk, extracts relevant
    cardiovascular waveform channels, saves the extracted signals as CSV,
    and saves metadata as JSON for reproducibility.
    """

    def __init__(self, data_dir, save_dir="data/raw"):
        self.data_dir = Path(data_dir).resolve()
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Main channels relevant to this project.
        # RESP and ECG are intentionally not included because the project
        # focuses on PPG/Pleth-derived hemodynamic biomarkers.
        self.valid_channels = [
            "Pleth",
            "PPG",
            "Pulse",
            "PULSE",
            "ABP",
            "ART",
            "SpO2",
            "NBP",
        ]

    def _normalise_channel_name(self, channel_name):
        """
        Normalise channel names for matching.
        This handles names such as 'PLETH,' or 'PULSE,'.
        """
        return re.sub(r"[^a-zA-Z0-9]", "", str(channel_name)).lower()

    def _is_valid_channel(self, channel_name):
        cleaned_channel = self._normalise_channel_name(channel_name)

        for valid in self.valid_channels:
            cleaned_valid = self._normalise_channel_name(valid)
            if cleaned_valid == cleaned_channel:
                return True

        return False

    def _safe_filename(self, record_name):
        """
        Convert a record name/path into a safe filename.
        """
        return re.sub(r"[^a-zA-Z0-9_\-]", "_", record_name)

    def discover_records(self):
        """
        Discover all WFDB records by searching for .hea files.
        Returns record names relative to the dataset folder.
        """
        record_names = []

        if not self.data_dir.exists():
            print(f"❌ Data directory not found: {self.data_dir}")
            return record_names

        for hea_file in self.data_dir.rglob("*.hea"):
            rel_path = hea_file.relative_to(self.data_dir)
            record_name = str(rel_path.with_suffix("")).replace("\\", "/")
            record_names.append(record_name)

        if len(record_names) == 0:
            print(f"❌ No .hea files found in: {self.data_dir}")
        else:
            print(f"📌 Found {len(record_names)} WFDB records.")

        return sorted(record_names)

    def load_single_record(self, record_name):
        """
        Load one WFDB record and extract relevant waveform channels.
        """
        try:
            record_path = self.data_dir / record_name
            record_path_str = str(record_path).replace("\\", "/")

            record = wfdb.rdrecord(record_path_str)

            signals = record.p_signal
            channels = record.sig_name
            fs = record.fs

            if signals is None:
                print(f"⚠ No physical signal found in {record_name}. Skipping.")
                return None

            if channels is None or len(channels) == 0:
                print(f"⚠ No channel names found in {record_name}. Skipping.")
                return None

            extracted = {}

            for i, channel in enumerate(channels):
                if self._is_valid_channel(channel):
                    clean_channel_name = str(channel).replace(",", "").strip()

                    # Prevent duplicate column names from overwriting each other.
                    if clean_channel_name in extracted:
                        clean_channel_name = f"{clean_channel_name}_{i}"

                    extracted[clean_channel_name] = signals[:, i]

            if len(extracted) == 0:
                print(
                    f"⚠ No valid PPG/Pleth/ABP channel found in {record_name}. Skipping."
                )
                return None

            safe_name = self._safe_filename(record_name)

            df = pd.DataFrame(extracted)

            csv_path = self.save_dir / f"{safe_name}_raw.csv"
            metadata_path = self.save_dir / f"{safe_name}_metadata.json"

            df.to_csv(csv_path, index=False)

            metadata = {
                "record_name": record_name,
                "sampling_frequency": fs,
                "channels_available": list(channels),
                "channels_extracted": list(extracted.keys()),
                "num_samples": int(len(signals)),
                "csv_output": str(csv_path).replace("\\", "/"),
                "metadata_output": str(metadata_path).replace("\\", "/"),
            }

            with open(metadata_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=4)

            print(f"✅ Loaded and saved: {record_name}")
            return df, metadata

        except Exception as e:
            print(f"❌ Error loading {record_name}: {e}")
            return None

    def load_batch(self, record_list):
        """
        Load multiple WFDB records.
        Returns a list of metadata dictionaries for successfully loaded records.
        """
        summary = []

        for rec in record_list:
            result = self.load_single_record(rec)

            if result is not None:
                df, metadata = result
                summary.append(metadata)

        print(f"\n📌 Batch loading complete. {len(summary)} valid records processed.\n")
        return summary


class MIMICDataLoader(BaseWaveformDataLoader):
    """
    Local-only MIMIC waveform loader.

    Default path:
    mimic3wdb-matched/1.0
    """

    def __init__(self, mimic_dir="mimic3wdb-matched/1.0", save_dir="data/raw"):
        super().__init__(data_dir=mimic_dir, save_dir=save_dir)


class PhysioNetDataLoader(BaseWaveformDataLoader):
    """
    Local-only PhysioNet waveform loader.

    Default path:
    physionet.org/files
    """

    def __init__(self, physio_dir="physionet.org/files", save_dir="data/raw"):
        super().__init__(data_dir=physio_dir, save_dir=save_dir)


if __name__ == "__main__":
    print("Testing MIMICDataLoader...")

    loader = MIMICDataLoader()
    records = loader.discover_records()

    if records:
        print(f"Loading first record: {records[0]}")
        loader.load_single_record(records[0])
    else:
        print("No records found. Please check the dataset folder path.")
