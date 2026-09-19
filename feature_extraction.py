# =====================================================
# PROJECT: Explainable AI for Microvascular Disease Detection
# MODULE  : feature_extraction.py
# PURPOSE : Hemodynamic biomarker extraction from processed PPG waveform
# =====================================================

import os
import re
import json

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy import stats


class HemodynamicFeatureExtractorImproved:
    """
    Hemodynamic biomarker extraction module.

    This module receives the processed output from preprocessing.py and extracts
    features used for CMD risk prediction and explainable AI analysis.

    Important:
    The output includes model-compatible feature names such as:
    - heart_rate_bpm
    - mean_amplitude
    - augmentation_index
    - num_peaks
    - num_segments
    - quality_score
    """

    def __init__(self, fs=125.0):
        self.fs = float(fs)
        self.metadata = {}

    # =====================================================
    # Utility Methods
    # =====================================================
    def _is_valid_index(self, index, signal_length):
        return index is not None and 0 <= int(index) < signal_length

    def _safe_float(self, value, default=0.0):
        try:
            value = float(value)
            if np.isnan(value) or np.isinf(value):
                return default
            return value
        except Exception:
            return default

    def _safe_filename(self, name):
        name = str(name).strip()
        name = name.replace(",", "")
        name = re.sub(r"[^a-zA-Z0-9_\-]", "_", name)
        return name if name else "PPG"

    # =====================================================
    # Core Biomarkers
    # =====================================================
    def compute_heart_rate(self, peaks):
        """
        Compute heart rate in beats per minute from detected systolic peaks.
        """
        peaks = np.asarray(peaks)

        if len(peaks) < 2 or self.fs <= 0:
            return 0.0

        intervals = np.diff(peaks) / self.fs
        intervals = intervals[intervals > 0]

        if len(intervals) == 0:
            return 0.0

        heart_rate = 60.0 / np.mean(intervals)
        return self._safe_float(heart_rate)

    def compute_mean_amplitude(self, segments, signal=None):
        """
        Compute mean pulse amplitude from pulse segments.
        """
        amplitudes = []

        for seg in segments:
            seg = np.asarray(seg)

            if len(seg) > 5:
                amp = np.max(seg) - np.min(seg)
                amplitudes.append(amp)

        if amplitudes:
            return self._safe_float(np.mean(amplitudes))

        if signal is not None and len(signal) > 0:
            return self._safe_float(np.max(signal) - np.min(signal))

        return 0.0

    def compute_aix(self, signal, peaks, feet, notches):
        """
        Compute Augmentation Index using fiducial points.

        AIx is estimated as the ratio of the reflected/late wave component
        to the forward/early systolic wave component.
        """
        signal = np.asarray(signal)
        signal_length = len(signal)
        aix_values = []

        for p, f, n in zip(peaks, feet, notches):
            if not (
                self._is_valid_index(p, signal_length)
                and self._is_valid_index(f, signal_length)
                and self._is_valid_index(n, signal_length)
            ):
                continue

            p = int(p)
            f = int(f)
            n = int(n)

            early_wave = signal[p] - signal[f]
            late_wave = signal[n] - signal[f]

            if abs(early_wave) > 1e-8:
                aix = late_wave / early_wave
                aix_values.append(aix)

        if not aix_values:
            return 0.0

        return self._safe_float(np.mean(aix_values))

    def compute_crest_time(self, feet, peaks):
        """
        Crest time is the average time from pulse foot to systolic peak in milliseconds.
        """
        crest_times = []

        for f, p in zip(feet, peaks):
            if f is None or p is None:
                continue

            f = int(f)
            p = int(p)

            if p > f:
                crest_time_ms = (p - f) / self.fs * 1000.0
                crest_times.append(crest_time_ms)

        if not crest_times:
            return 0.0

        return self._safe_float(np.mean(crest_times))

    def compute_reflection_index(self, signal, peaks, notches, feet=None):
        """
        Compute Reflection Index.

        If feet are available, it uses a foot-corrected ratio:
        reflected wave amplitude / systolic wave amplitude.

        If feet are unavailable, it falls back to:
        notch amplitude / peak amplitude.
        """
        signal = np.asarray(signal)
        signal_length = len(signal)
        ri_values = []

        if feet is not None:
            iterable = zip(peaks, notches, feet)

            for p, n, f in iterable:
                if not (
                    self._is_valid_index(p, signal_length)
                    and self._is_valid_index(n, signal_length)
                    and self._is_valid_index(f, signal_length)
                ):
                    continue

                p = int(p)
                n = int(n)
                f = int(f)

                systolic_amp = signal[p] - signal[f]
                reflected_amp = signal[n] - signal[f]

                if abs(systolic_amp) > 1e-8:
                    ri_values.append(reflected_amp / systolic_amp)

        else:
            for p, n in zip(peaks, notches):
                if not (
                    self._is_valid_index(p, signal_length)
                    and self._is_valid_index(n, signal_length)
                ):
                    continue

                p = int(p)
                n = int(n)

                peak_amp = signal[p]
                notch_amp = signal[n]

                if abs(peak_amp) > 1e-8:
                    ri_values.append(notch_amp / peak_amp)

        if not ri_values:
            return 0.0

        return self._safe_float(np.mean(ri_values))

    def compute_stiffness_index(self, crest_time_ms):
        """
        Compute a stiffness index proxy.

        True stiffness index usually requires subject height. Since height is not
        available in this project pipeline, this remains a scaled proxy.
        """
        return self._safe_float(crest_time_ms / 10.0)

    # =====================================================
    # Statistical Features
    # =====================================================
    def compute_statistical_features(self, segments):
        """
        Compute statistical features from pulse amplitudes.
        """
        amplitudes = []

        for seg in segments:
            seg = np.asarray(seg)

            if len(seg) > 5:
                amplitudes.append(np.max(seg) - np.min(seg))

        if not amplitudes:
            return {
                "amplitude_mean": 0.0,
                "amplitude_std": 0.0,
                "amplitude_skew": 0.0,
                "amplitude_kurtosis": 0.0,
            }

        amplitudes = np.asarray(amplitudes)

        return {
            "amplitude_mean": self._safe_float(np.mean(amplitudes)),
            "amplitude_std": self._safe_float(np.std(amplitudes)),
            "amplitude_skew": self._safe_float(stats.skew(amplitudes)),
            "amplitude_kurtosis": self._safe_float(stats.kurtosis(amplitudes)),
        }

    # =====================================================
    # Frequency-Domain Features
    # =====================================================
    def compute_frequency_features(self, signal):
        """
        Compute frequency-domain features using Welch power spectral density.
        """
        signal = np.asarray(signal)

        if len(signal) < 16:
            return {
                "lf_power": 0.0,
                "hf_power": 0.0,
                "lf_hf_ratio": 0.0,
            }

        try:
            nperseg = max(8, min(256, len(signal) // 4))
            freqs, psd = welch(signal, fs=self.fs, nperseg=nperseg)

            lf = np.sum(psd[(freqs >= 0.04) & (freqs <= 0.15)])
            hf = np.sum(psd[(freqs > 0.15) & (freqs <= 0.40)])

            lf_power = self._safe_float(lf)
            hf_power = self._safe_float(hf)
            lf_hf_ratio = self._safe_float(lf_power / hf_power) if hf_power > 0 else 0.0

            return {
                "lf_power": lf_power,
                "hf_power": hf_power,
                "lf_hf_ratio": lf_hf_ratio,
            }

        except Exception:
            return {
                "lf_power": 0.0,
                "hf_power": 0.0,
                "lf_hf_ratio": 0.0,
            }

    # =====================================================
    # Main Extraction Pipeline
    # =====================================================
    def extract_features(self, processed, channel_name="PPG"):
        """
        Extract hemodynamic features from preprocessed waveform output.

        Expected processed dictionary:
        {
            "denoised": np.array,
            "peaks": np.array,
            "feet": list,
            "notches": list,
            "segments": list,
            "quality": float
        }
        """

        required_keys = ["denoised", "peaks", "feet", "notches", "segments", "quality"]

        for key in required_keys:
            if key not in processed:
                raise KeyError(f"Missing required preprocessing output key: {key}")

        signal = np.asarray(processed["denoised"])
        peaks = np.asarray(processed["peaks"])
        feet = processed["feet"]
        notches = processed["notches"]
        segments = processed["segments"]
        quality = self._safe_float(processed["quality"])

        num_peaks = int(len(peaks))
        num_segments = int(len(segments))

        heart_rate_bpm = self.compute_heart_rate(peaks)
        mean_amplitude = self.compute_mean_amplitude(segments, signal=signal)

        augmentation_index = self.compute_aix(signal, peaks, feet, notches)
        crest_time_ms = self.compute_crest_time(feet, peaks)
        reflection_index = self.compute_reflection_index(
            signal, peaks, notches, feet=feet
        )
        stiffness_index = self.compute_stiffness_index(crest_time_ms)

        stat_features = self.compute_statistical_features(segments)
        freq_features = self.compute_frequency_features(signal)

        # Model-compatible features plus additional descriptive features.
        features = {
            # Main model-compatible names
            "heart_rate_bpm": heart_rate_bpm,
            "mean_amplitude": mean_amplitude,
            "augmentation_index": augmentation_index,
            "num_peaks": num_peaks,
            "num_segments": num_segments,
            "quality_score": quality,
            # Additional hemodynamic/explainability features
            "reflection_index": reflection_index,
            "crest_time_ms": crest_time_ms,
            "stiffness_index": stiffness_index,
            # Backward-compatible names
            "num_pulses": num_peaks,
            "signal_quality": quality,
            # Statistical and frequency features
            **stat_features,
            **freq_features,
        }

        # Final safety pass: remove NaN or infinite values.
        features = {
            key: (
                self._safe_float(value)
                if isinstance(value, (int, float, np.number))
                else value
            )
            for key, value in features.items()
        }

        os.makedirs("features", exist_ok=True)

        safe_channel_name = self._safe_filename(channel_name)

        feature_path = f"features/{safe_channel_name}_hemodynamic_features.csv"
        metadata_path = f"features/{safe_channel_name}_metadata.json"

        df = pd.DataFrame([features])
        df.to_csv(feature_path, index=False)

        self.metadata = {
            "channel_name": str(channel_name),
            "sampling_frequency": self.fs,
            "num_peaks": num_peaks,
            "num_segments": num_segments,
            "quality_score": quality,
            "features_extracted": list(features.keys()),
            "feature_output": feature_path,
            "metadata_output": metadata_path,
        }

        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=4)

        return features


# =====================================================
# Standalone Test
# =====================================================
if __name__ == "__main__":
    fs = 125.0
    duration = 10
    t = np.arange(0, duration, 1 / fs)

    synthetic_ppg = 0.8 * np.sin(2 * np.pi * 1.2 * t) + 0.1 * np.random.randn(len(t))

    fake_peaks = np.arange(50, len(t), int(fs * 0.8))
    fake_feet = [
        p - int(0.2 * fs) if p - int(0.2 * fs) > 0 else None for p in fake_peaks
    ]
    fake_notches = [
        p + int(0.15 * fs) if p + int(0.15 * fs) < len(t) else None for p in fake_peaks
    ]

    segments = [synthetic_ppg[p1:p2] for p1, p2 in zip(fake_peaks[:-1], fake_peaks[1:])]

    processed_example = {
        "denoised": synthetic_ppg,
        "peaks": fake_peaks,
        "feet": fake_feet,
        "notches": fake_notches,
        "segments": segments,
        "quality": 0.9,
    }

    extractor = HemodynamicFeatureExtractorImproved(fs=fs)
    feats = extractor.extract_features(processed_example, channel_name="PPG_demo")

    print("\nExtracted Hemodynamic Features:")
    for key, value in feats.items():
        print(f"  {key}: {value}")

    print("\n✅ Feature extraction test completed successfully.")
