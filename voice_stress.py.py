import numpy as np
import wave

AUDIO_FILE_PATH = "sample.wav"

def load_wav(audio_path):
    with wave.open(audio_path, 'rb') as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        audio = wf.readframes(n_frames)
        signal = np.frombuffer(audio, dtype=np.int16).astype(np.float32)

    signal = signal / max(abs(signal))
    return signal, sr

def extract_features(audio_path):
    y, sr = load_wav(audio_path)

    fft = np.fft.fft(y)
    magnitude = np.abs(fft)
    freqs = np.fft.fftfreq(len(magnitude), 1 / sr)

    pos = freqs >= 0
    freqs = freqs[pos]
    magnitude = magnitude[pos]

    dominant_frequency = freqs[np.argmax(magnitude)]
    rms = np.sqrt(np.mean(y ** 2))
    avg_pitch = dominant_frequency

    return dominant_frequency, avg_pitch, rms

def classify_stress(freq, pitch, rms):
    score = 0

    if pitch > 220:
        score += 2
    elif pitch > 160:
        score += 1

    if freq > 300:
        score += 2
    elif freq > 180:
        score += 1

    if rms > 0.08:
        score += 2
    elif rms > 0.04:
        score += 1

    if score <= 2:
        return "LOW"
    elif score <= 4:
        return "MEDIUM"
    return "HIGH"

def generate_sample_wav():
    sr = 16000
    t = np.linspace(0, 2, sr * 2, False)
    signal = 0.5 * np.sin(2 * np.pi * 220 * t)
    audio = (signal * 32767).astype(np.int16)

    with wave.open(AUDIO_FILE_PATH, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(audio.tobytes())

generate_sample_wav()

freq, pitch, rms = extract_features(AUDIO_FILE_PATH)
stress = classify_stress(freq, pitch, rms)

print("Voice Stress Detection")
print("Frequency:", round(freq, 2), "Hz")
print("Pitch:", round(pitch, 2), "Hz")
print("Stress Level:", stress)