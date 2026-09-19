# =====================================================
# PROJECT: Explainable AI for Microvascular Disease Detection
# MODULE  : preprocessing.py
# =====================================================

import os
import json

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
import pywt


class HemodynamicPreprocessorImproved:
    """
    Improved preprocessing pipeline for PPG/ABP signals.

    This module follows the same stages described in the thesis:
    - Baseline wander removal using a 0.5 Hz high-pass Butterworth filter.
    - Bandpass filtering between 0.5 Hz and 10 Hz.
    - Wavelet denoising using Daubechies 6.
    - Systolic peak detection.
    - Systolic foot detection.
    - Dicrotic notch detection.
    - Pulse segmentation.
    - Signal quality assessment.
    """

    def __init__(self, fs=125.0):
        self.fs = float(fs)
        self.metadata = {}

    # ------------------ FILTERING ------------------
    def remove_baseline(self, signal):
        if self.fs <= 1:
            print(f"⚠️ Skipping baseline removal: fs={self.fs} Hz too low")
            self.metadata["baseline_removed"] = False
            return signal

        wn = 0.5 / (self.fs / 2)

        if wn >= 1 or wn <= 0:
            print(f"⚠️ Skipping baseline removal: invalid cutoff wn={wn}")
            self.metadata["baseline_removed"] = False
            return signal

        b, a = butter(2, wn, btype="high")
        self.metadata["baseline_removed"] = True

        try:
            return filtfilt(b, a, signal)
        except Exception as e:
            print(f"⚠️ Baseline removal failed: {str(e)}")
            self.metadata["baseline_removed"] = False
            return signal

    def bandpass_filter(self, signal):
        low, high = 0.5, 10.0

        if self.fs <= 1:
            print(f"⚠️ Skipping bandpass filter: fs={self.fs} Hz too low")
            self.metadata["bandpass_applied"] = False
            return signal

        nyquist = self.fs / 2

        if high >= nyquist:
            high = nyquist - 0.01

        if low <= 0 or high <= 0 or high <= low:
            print(
                f"⚠️ Skipping bandpass filter: invalid cutoff range "
                f"(low={low}, high={high})"
            )
            self.metadata["bandpass_applied"] = False
            return signal

        b, a = butter(4, [low, high], btype="band", fs=self.fs)
        self.metadata["bandpass_applied"] = True

        try:
            return filtfilt(b, a, signal)
        except Exception as e:
            print(f"⚠️ Bandpass filtering failed: {str(e)}")
            self.metadata["bandpass_applied"] = False
            return signal

    def wavelet_denoise(self, signal):
        signal = np.asarray(signal, dtype=float)
        original_length = len(signal)

        if original_length < 16:
            return signal

        wavelet = "db6"

        try:
            max_level = pywt.dwt_max_level(
                original_length, pywt.Wavelet(wavelet).dec_len
            )
            level = min(4, max_level)

            if level < 1:
                return signal

            coeffs = pywt.wavedec(signal, wavelet, level=level)

            sigma = np.median(np.abs(coeffs[-1])) / 0.6745 if len(coeffs[-1]) > 0 else 0

            if sigma == 0:
                return signal

            thresh = sigma * np.sqrt(2 * np.log(original_length))

            new_coeffs = [
                pywt.threshold(c, thresh, mode="soft") if i > 0 else c
                for i, c in enumerate(coeffs)
            ]

            denoised = pywt.waverec(new_coeffs, wavelet)

            return denoised[:original_length]

        except Exception as e:
            print(f"⚠️ Wavelet denoising failed: {str(e)}")
            return signal

    # ------------------ PEAK & FIDUCIAL DETECTION ------------------
    def detect_systolic_peaks(self, signal, name="unknown_record"):
        if self.fs < 1:
            print(
                f"⚠️ Sampling frequency too low ({self.fs} Hz) for {name}. "
                "Skipping peak detection."
            )
            self.log_skipped(name, reason="fs too low for peak detection")
            return []

        distance = max(1, int(self.fs * 0.45))
        prominence = 0.15 * np.std(signal)

        try:
            peaks, _ = find_peaks(signal, distance=distance, prominence=prominence)
            return peaks
        except Exception as e:
            print(f"❌ Peak detection failed for {name}: {str(e)}")
            self.log_skipped(name, reason=f"peak detection error: {str(e)}")
            return []

    def detect_systolic_foot(self, signal, peak):
        peak = int(peak)
        start = max(0, peak - int(0.3 * self.fs))
        window = signal[start:peak]

        if len(window) < 5:
            return None

        derivative = np.gradient(window)
        foot_rel = np.argmax(derivative)

        return int(peak - (len(window) - foot_rel))

    def detect_dicrotic_notch(self, signal, peak):
        peak = int(peak)
        end = min(len(signal), peak + int(0.4 * self.fs))
        search_region = signal[peak:end]

        if len(search_region) < 5:
            return None

        notch_rel = np.argmin(search_region)

        return int(peak + notch_rel)

    # ------------------ SEGMENTATION ------------------
    def segment_pulses(self, signal, peaks):
        segments = []

        for i in range(1, len(peaks)):
            seg = signal[peaks[i - 1] : peaks[i]]

            if 20 < len(seg) < 300:
                segments.append(seg)

        return segments

    # ------------------ MAIN PIPELINE ------------------
    def preprocess(self, signal, save_metadata=True, name="PPG"):
        if signal is None or len(signal) == 0:
            raise ValueError("Empty signal provided for preprocessing.")

        signal = pd.to_numeric(pd.Series(signal), errors="coerce")
        signal = signal.replace([np.inf, -np.inf], np.nan)
        signal = signal.interpolate().bfill().ffill().fillna(0)
        signal = signal.values.astype(float)

        raw = signal

        baseline_removed = self.remove_baseline(raw)
        filtered = self.bandpass_filter(baseline_removed)
        denoised = self.wavelet_denoise(filtered)

        peaks = np.asarray(self.detect_systolic_peaks(denoised, name=name), dtype=int)

        segments = self.segment_pulses(denoised, peaks)

        feet = [self.detect_systolic_foot(denoised, p) for p in peaks]
        notches = [self.detect_dicrotic_notch(denoised, p) for p in peaks]

        # This matches the thesis description: min(0.95, number_of_peaks / 80)
        quality = min(0.95, len(peaks) / 80)

        self.metadata.update(
            {
                "sampling_frequency": float(self.fs),
                "num_samples": int(len(signal)),
                "num_peaks": int(len(peaks)),
                "num_segments": int(len(segments)),
                "quality_score": float(quality),
                "peaks": [int(p) for p in peaks.tolist()],
                "feet": [int(f) if f is not None else None for f in feet],
                "notches": [int(n) if n is not None else None for n in notches],
            }
        )

        if save_metadata:
            os.makedirs("data/processed", exist_ok=True)
            safe_name = name.replace("/", "_").replace("\\", "_").replace(",", "")
            with open(f"data/processed/{safe_name}_metadata.json", "w") as f:
                json.dump(self.metadata, f, indent=4)

        return {
            "raw": raw,
            "denoised": denoised,
            "peaks": [int(p) for p in peaks],
            "feet": [int(f) if f is not None else None for f in feet],
            "notches": [int(n) if n is not None else None for n in notches],
            "segments": segments,
            "quality": float(quality),
            "baseline_removed": self.metadata.get("baseline_removed", False),
            "bandpass_applied": self.metadata.get("bandpass_applied", False),
        }

    # ------------------ LOGGING ------------------
    def log_skipped(self, name, reason):
        os.makedirs("data/logs", exist_ok=True)

        with open("data/logs/skipped_records.csv", "a") as f:
            f.write(f"{name},{self.fs},{reason}\n")


# ====================== Helper for Pipeline ======================
def load_signal_csv(record_name):
    nested_path = os.path.join("data/raw", record_name + "_raw.csv")
    flat_path = os.path.join("data/raw", record_name.replace("/", "_") + "_raw.csv")

    if os.path.exists(nested_path):
        return pd.read_csv(nested_path), nested_path

    if os.path.exists(flat_path):
        return pd.read_csv(flat_path), flat_path

    raise FileNotFoundError(f"No CSV found for {record_name}")


# ====================== Usage Example ======================
if __name__ == "__main__":
    fs = 125.0
    t = np.arange(0, 10, 1 / fs)

    synthetic_ppg = 0.8 * np.sin(2 * np.pi * 1.2 * t) + 0.1 * np.random.randn(len(t))

    pre = HemodynamicPreprocessorImproved(fs=fs)
    processed = pre.preprocess(synthetic_ppg, name="PPG_demo")

    print("\nPreprocessing Completed:")
    print(f"  Peaks detected: {len(processed['peaks'])}")
    print(f"  Quality score: {processed['quality']:.3f}")
    print(f"  Segments extracted: {len(processed['segments'])}")
    print(f"  Baseline removed: {processed['baseline_removed']}")
    print(f"  Bandpass applied: {processed['bandpass_applied']}")

    print("\nSample fiducial points:")
    print(f"  First 5 feet: {processed['feet'][:5]}")
    print(f"  First 5 notches: {processed['notches'][:5]}")

    print("\n✅ Preprocessing module test completed successfully.")
