# =====================================================
# PROJECT: Explainable AI for Microvascular Disease Detection
# MODULE  : 3_feature_extraction_improved.py
# Thesis Section: 3.3 Hemodynamic Biomarker Extraction
# =====================================================

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy import stats
import json
import os


class HemodynamicFeatureExtractorImproved:
    """
    Improved hemodynamic biomarker extraction module.
    Includes:
    - Accurate AIx, RI, Crest Time using fiducial points
    - Stiffness Index proxy
    - Statistical and frequency-domain features
    - Metadata logging
    """

    def __init__(self, fs=125.0):
        self.fs = fs
        self.metadata = {}

    # ------------------ CORE BIOMARKERS ------------------
    def compute_aix(self, signal, peaks, feet, notches):
        """Compute Augmentation Index using fiducial points."""
        aix_values = []
        for i in range(len(peaks)):
            f = feet[i]
            n = notches[i]
            p = peaks[i]

            if f is None or n is None:
                continue

            early = signal[p] - signal[f]      # forward wave
            late = signal[n] - signal[f]       # reflected wave

            if early > 0:
                aix = late / (early + 1e-8)
                aix_values.append(aix)

        return float(np.mean(aix_values)) if aix_values else 0.0

    def compute_crest_time(self, feet, peaks):
        """Crest time = time from foot to systolic peak (ms)."""
        crest_times = []
        for f, p in zip(feet, peaks):
            if f is None:
                continue
            crest_times.append((p - f) / self.fs * 1000.0)
        return float(np.mean(crest_times)) if crest_times else 0.0

    def compute_reflection_index(self, signal, peaks, notches):
        """Reflection Index = notch amplitude / peak amplitude."""
        ri_values = []
        for p, n in zip(peaks, notches):
            if n is None:
                continue
            peak_amp = signal[p]
            notch_amp = signal[n]
            if abs(peak_amp) > 1e-8:
                ri_values.append(notch_amp / peak_amp)
        return float(np.mean(ri_values)) if ri_values else 0.0

    def compute_stiffness_index(self, crest_time_ms):
        """Stiffness Index proxy (height unavailable)."""
        return float(crest_time_ms / 10.0)  # simple scaled proxy

    # ------------------ STATISTICAL FEATURES ------------------
    def compute_statistical_features(self, segments):
        amplitudes = [np.max(seg) - np.min(seg) for seg in segments if len(seg) > 5]
        if not amplitudes:
            return {}

        amplitudes = np.array(amplitudes)
        return {
            "amplitude_mean": float(np.mean(amplitudes)),
            "amplitude_std": float(np.std(amplitudes)),
            "amplitude_skew": float(stats.skew(amplitudes)),
            "amplitude_kurtosis": float(stats.kurtosis(amplitudes)),
        }

    # ------------------ FREQUENCY FEATURES ------------------
    def compute_frequency_features(self, signal):
        if len(signal) < 16:
            return {"lf_power": 0.0, "hf_power": 0.0, "lf_hf_ratio": 0.0}

        freqs, psd = welch(signal, fs=self.fs, nperseg=len(signal)//4)
        total_power = np.sum(psd)

        if total_power <= 0:
            return {"lf_power": 0.0, "hf_power": 0.0, "lf_hf_ratio": 0.0}

        lf = np.sum(psd[(freqs >= 0.04) & (freqs <= 0.15)])
        hf = np.sum(psd[(freqs > 0.15) & (freqs <= 0.4)])

        lf_power = float(lf)
        hf_power = float(hf)
        lf_hf_ratio = float(lf_power / hf_power) if hf_power > 0 else 0.0

        return {
            "lf_power": lf_power,
            "hf_power": hf_power,
            "lf_hf_ratio": lf_hf_ratio
        }

    # ------------------ MAIN PIPELINE ------------------
    def extract_features(self, processed, channel_name="PPG"):
        """
        processed: dict from preprocessing module:
            {
                'denoised': np.array,
                'peaks': np.array,
                'feet': list,
                'notches': list,
                'segments': list of np.array,
                'quality': float
            }
        """
        signal = processed["denoised"]
        peaks = processed["peaks"]
        feet = processed["feet"]
        notches = processed["notches"]
        segments = processed["segments"]

        # Core biomarkers
        aix = self.compute_aix(signal, peaks, feet, notches)
        crest_time = self.compute_crest_time(feet, peaks)
        ri = self.compute_reflection_index(signal, peaks, notches)
        si = self.compute_stiffness_index(crest_time)

        # Statistical features
        stat_features = self.compute_statistical_features(segments)

        # Frequency features
        freq_features = self.compute_frequency_features(signal)

        # Combine all features
        features = {
            "augmentation_index": aix,
            "reflection_index": ri,
            "crest_time_ms": crest_time,
            "stiffness_index": si,
            "num_pulses": int(len(peaks)),
            "signal_quality": float(processed["quality"]),
            **stat_features,
            **freq_features
        }

        # Ensure directories
        os.makedirs("features", exist_ok=True)

        # Save features
        df = pd.DataFrame([features])
        df.to_csv(f"features/{channel_name}_hemodynamic_features.csv", index=False)

        # Metadata
        self.metadata = {
            "num_peaks": int(len(peaks)),
            "num_segments": int(len(segments)),
            "quality_score": float(processed["quality"]),
            "features_extracted": list(features.keys())
        }
        with open(f"features/{channel_name}_metadata.json", "w") as f:
            json.dump(self.metadata, f, indent=4)

        return features


# ====================== Usage Example ======================
if __name__ == "__main__":
    # This is just a small demo using synthetic data and fake preprocessing output.
    # In your real pipeline, you'll pass the actual 'processed' dict
    # from HemodynamicPreprocessorImproved.

    fs = 125.0
    t = np.arange(0, 10, 1/fs)
    synthetic_ppg = 0.8 * np.sin(2 * np.pi * 1.2 * t) + 0.1 * np.random.randn(len(t))

    # Fake peaks, feet, notches just for structure testing
    fake_peaks = np.arange(50, len(t), int(fs * 0.8))
    fake_feet = [p - int(0.2 * fs) if p - int(0.2 * fs) > 0 else None for p in fake_peaks]
    fake_notches = [p + int(0.15 * fs) if p + int(0.15 * fs) < len(t) else None for p in fake_peaks]

    segments = [synthetic_ppg[p1:p2] for p1, p2 in zip(fake_peaks[:-1], fake_peaks[1:])]

    processed_example = {
        "denoised": synthetic_ppg,
        "peaks": fake_peaks,
        "feet": fake_feet,
        "notches": fake_notches,
        "segments": segments,
        "quality": 0.9
    }

    extractor = HemodynamicFeatureExtractorImproved(fs=fs)
    feats = extractor.extract_features(processed_example, channel_name="PPG_demo")

    print("\nExtracted Hemodynamic Features:")
    for k, v in feats.items():
        print(f"  {k}: {v}")

    print("\nMetadata Saved:")
    print(f"  features/PPG_demo_hemodynamic_features.csv")
    print(f"  features/PPG_demo_metadata.json")

    print("\n✅ Feature extraction test completed successfully.")

