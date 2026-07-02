import numpy as np
import pandas as pd
import os

def generate_realistic_ppg(length=10000, fs=125.0, heart_rate=78):
    t = np.arange(0, length / fs, 1 / fs)

    base = 0.5 * np.sin(2 * np.pi * (heart_rate / 60) * t)
    reflection = 0.25 * np.sin(2 * np.pi * (heart_rate / 60) * t - 0.3)
    noise = 0.08 * np.random.randn(length)
    baseline_wander = 0.05 * np.sin(2 * np.pi * 0.2 * t)

    ppg = base + reflection + noise + baseline_wander
    ppg = (ppg - ppg.min()) / (ppg.max() - ppg.min())

    amplitude_mod = 1 + 0.08 * np.sin(2 * np.pi * 0.3 * t)
    ppg = ppg * amplitude_mod

    return ppg, fs

if __name__ == "__main__":
    os.makedirs("sample_data", exist_ok=True)

    ppg_signal, fs = generate_realistic_ppg()

    df = pd.DataFrame({
        "PPG": ppg_signal,
        "Time(s)": np.arange(len(ppg_signal)) / fs
    })

    output_path = "sample_data/test_ppg.csv"
    df.to_csv(output_path, index=False)

    print(f"✅ Successfully generated {output_path}")
    print(f"Length: {len(df)} samples")
    print(f"Sampling Rate: {fs} Hz")