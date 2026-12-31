"""오디오 공통 처리: 16 kHz 변환, 전화 채널 흉내(8 kHz, 대역 제한, μ-law, 잡음, 음량)."""
import numpy as np
import soxr


def to16k(a, sr):
    return a if sr == 16000 else soxr.resample(a, sr, 16000).astype(np.float32)


def _bandpass(a, sr, lo=300, hi=3400):
    A = np.fft.rfft(a)
    f = np.fft.rfftfreq(len(a), 1 / sr)
    A[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(A, len(a))


def _mulaw(a, mu=255):
    y = np.sign(a) * np.log1p(mu * np.abs(a)) / np.log1p(mu)
    y = np.round((y + 1) / 2 * mu) / mu * 2 - 1  # 8비트 양자화
    return np.sign(y) * ((1 + mu) ** np.abs(y) - 1) / mu


def phone(a16, rng, channel=True):
    """16 kHz 입력 → 8 kHz로 내렸다가 16 kHz로 되돌린다. channel=True면 대역 제한·μ-law·잡음·음량 변화까지 넣는다."""
    a = soxr.resample(a16, 16000, 8000)
    if channel:
        a = a * 10 ** (rng.uniform(-6, 6) / 20)
        if rng.random() < 0.5:
            snr = rng.uniform(10, 30)
            a = a + rng.standard_normal(len(a)) * np.sqrt(np.mean(a ** 2) + 1e-10) / 10 ** (snr / 20)
        a = _mulaw(np.clip(_bandpass(a, 8000), -1, 1))
    return soxr.resample(a.astype(np.float32), 8000, 16000).astype(np.float32)


def train_audio(a, sr, mode, rng):
    """학습용: 119(8 kHz)는 16 kHz로 올리기만 한다. 방언(16 kHz)은 mode에 따라 처리한다."""
    if sr == 8000 or mode == "16k":
        return to16k(a, sr)
    if mode == "8k":
        return phone(a, rng, channel=False)
    assert mode == "8k_aug", mode
    return phone(a, rng, channel=rng.random() < 0.7)


if __name__ == "__main__":  # 자체 점검
    rng = np.random.default_rng(0)
    x = (np.sin(np.arange(16000) / 16000 * 2 * np.pi * 1000) * 0.3).astype(np.float32)
    for m in ["16k", "8k", "8k_aug"]:
        y = train_audio(x, 16000, m, rng)
        assert y.dtype == np.float32 and abs(len(y) - 16000) <= 2 and np.isfinite(y).all(), m
    assert abs(_mulaw(np.array([0.5]))[0] - 0.5) < 0.02
    assert len(to16k(np.zeros(8000, np.float32), 8000)) == 16000
    print("audio_aug ok")
