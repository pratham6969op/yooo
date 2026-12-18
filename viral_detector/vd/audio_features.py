"""Per-second audio analysis (librosa). Input: 1 s of 16 kHz mono 16-bit PCM."""
import numpy as np

_librosa = None


def _lib():
    global _librosa
    if _librosa is None:          # librosa is slow to import, so do it once and only when needed
        import librosa
        _librosa = librosa
    return _librosa


def analyze_second(pcm: bytes, sr: int = 16000) -> dict:
    """Loudness + 'scream-like' spectral features for one second of audio.

    db       : overall loudness (dB re full scale, about -60 quiet ... -10 very loud)
    db_peak  : loudest 32 ms frame in the second (catches short screams)
    centroid : spectral 'brightness' in Hz
    hf_ratio : share of energy at 2-5 kHz (screams/laughter/shouting have lots)
    """
    lb = _lib()
    y = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if y.size < 2048:
        return {"db": -80.0, "db_peak": -80.0, "centroid": 0.0, "hf_ratio": 0.0}
    rms = lb.feature.rms(y=y, frame_length=1024, hop_length=512)[0]
    db_frames = 20 * np.log10(np.maximum(rms, 1e-5))
    db = 20 * np.log10(max(float(np.sqrt(np.mean(y ** 2))), 1e-5))
    spec = np.abs(lb.stft(y, n_fft=1024, hop_length=512)) ** 2
    freqs = lb.fft_frequencies(sr=sr, n_fft=1024)
    total = float(spec.sum()) + 1e-12
    hf = float(spec[(freqs >= 2000) & (freqs <= 5000)].sum()) / total
    centroid = float(lb.feature.spectral_centroid(S=np.sqrt(spec), sr=sr).mean())
    return {"db": float(db), "db_peak": float(db_frames.max()), "centroid": centroid, "hf_ratio": hf}
