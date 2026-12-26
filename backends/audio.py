import numpy as np

AUDIO_SAMPLE_RATE = 16000  # Gemma 音频塔的采样率（16kHz 单声道 float32）

def decode_wav_to_waveform(data: bytes, target_sr: int = AUDIO_SAMPLE_RATE) -> "np.ndarray":
    """把 WAV 字节解码成 target_sr 单声道 float32 波形（[-1,1]）。

    仅用 stdlib wave + numpy，避免引入 ffmpeg/soundfile/librosa。支持 8/16/32-bit PCM，
    多声道下混为单声道，采样率不同则线性插值重采样。非 WAV（mp3/m4a…）会抛 ValueError，
    调用方可提示用户先转 WAV。
    """
    import io
    import wave

    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            ch, sw, sr, nframes = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            frames = w.readframes(nframes)
    except wave.Error as exc:
        raise ValueError(f"cannot decode audio (only WAV/PCM supported): {exc}") from exc

    if sw == 2:
        arr = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 1:
        arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 4:
        arr = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported WAV sample width: {sw} bytes")

    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)

    if sr != target_sr and len(arr) > 0:
        n = round(len(arr) * target_sr / sr)
        xs = np.linspace(0.0, len(arr) - 1, n, dtype=np.float64)
        arr = np.interp(xs, np.arange(len(arr), dtype=np.float64), arr).astype(np.float32)
    return arr.astype(np.float32)