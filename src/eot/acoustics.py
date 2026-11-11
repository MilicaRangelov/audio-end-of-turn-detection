"""Room acoustics on the waveform: reverberation from room impulse responses, additive noise.

Used to test how robust a model is to rooms it was not trained in, and later to
train with simulated rooms. Both are applied to the whole clip BEFORE the window
is cut, so the reverberant tail of the last word and the room noise really fill
the DECISION_DELAY_S of "silence" the model looks at.

Impulse responses and noises come from OpenSLR 28 (RIRS_NOISES, Ko et al. 2017,
Apache 2.0), unpacked to data/raw/rirs_noises/RIRS_NOISES:
    real_rirs_isotropic_noises/   RIRs measured in real rooms (RWCP, REVERB 2014, AIR)
                                  and isotropic noise recorded in the same rooms -> TEST
    simulated_rirs/               image-method RIRs of small/medium/large rooms   -> TRAIN
    pointsource_noises/           point-source noises (MUSAN subset)              -> TRAIN

Keeping measured RIRs and recorded room noise for testing only means a model
trained on the simulated ones is tested on rooms it never heard.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from eot.audio import resample
from eot.config import HOP_LENGTH, SAMPLE_RATE

ROOT = Path(__file__).resolve().parents[2] / "data" / "raw" / "rirs_noises" / "RIRS_NOISES"
REAL = ROOT / "real_rirs_isotropic_noises"
SIMULATED = ROOT / "simulated_rirs"
POINT_NOISES = ROOT / "pointsource_noises"

MAX_RIR_S = 2.0  # longer RIR tails are below -60 dB in practice; cut for speed


def read_mono(path: Path, channel: int = 0) -> np.ndarray:
    """First channel of a (possibly multichannel) file, float32 at SAMPLE_RATE."""
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio[:, min(channel, audio.shape[1] - 1)]
    if sr != SAMPLE_RATE:
        audio = resample(audio, sr, SAMPLE_RATE)
    return np.ascontiguousarray(audio, dtype=np.float32)


# --------------------------------------------------------------------------- RIRs


def prepare_rir(rir: np.ndarray) -> np.ndarray:
    """Start at the direct-path peak (so speech is not delayed), cut to MAX_RIR_S, unit energy."""
    peak = int(np.argmax(np.abs(rir)))
    rir = rir[peak: peak + int(MAX_RIR_S * SAMPLE_RATE)].astype(np.float64)
    return (rir / max(np.sqrt((rir ** 2).sum()), 1e-12)).astype(np.float32)


def t60(rir: np.ndarray) -> float:
    """Reverberation time from Schroeder backward integration.

    Line fit to the energy decay curve from -5 to -25 dB, extrapolated to -60 dB
    (T20 x 3); falls back to -5..-15 dB (T10 x 6) when the curve does not reach
    -25 dB. Returns NaN if it does not reach -15 dB either.
    """
    e = rir.astype(np.float64) ** 2
    edc = np.cumsum(e[::-1])[::-1]
    edc_db = 10 * np.log10(np.maximum(edc / edc[0], 1e-30))
    t = np.arange(edc_db.size) / SAMPLE_RATE
    for lo, hi in ((-5.0, -25.0), (-5.0, -15.0)):
        m = (edc_db <= lo) & (edc_db >= hi)
        if m.sum() > 10 and edc_db.min() < hi:
            slope = np.polyfit(t[m], edc_db[m], 1)[0]  # dB per second, negative
            if slope < 0:
                return float(-60.0 / slope)  # time to decay by 60 dB at that slope
    return float("nan")


def reverberate(audio: np.ndarray, rir: np.ndarray) -> np.ndarray:
    """Convolve with a prepared RIR, keep the original length and speech level.

    The output is truncated to len(audio): the reverberant tail of everything
    said before a cut point lies inside the clip and is kept; what would ring on
    after the clip's last sample is dropped, which does not matter because the
    window is cut earlier or at the end.
    """
    n = audio.shape[0] + rir.shape[0] - 1
    size = 1 << (n - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(audio, size) * np.fft.rfft(rir, size), size)[: audio.shape[0]]
    y = y.astype(np.float32)
    return y * (speech_level(audio) / max(speech_level(y), 1e-9))


# --------------------------------------------------------------------------- noise


def speech_level(audio: np.ndarray, floor_db: float = -30.0) -> float:
    """RMS over the active 10 ms frames (within floor_db of the loudest frame).

    Clips differ a lot in how much silence they hold, so the SNR is defined
    against the speech, not against the whole clip.
    """
    k = audio.shape[0] // HOP_LENGTH
    if k == 0:
        return float(np.sqrt((audio.astype(np.float64) ** 2).mean() + 1e-20))
    p = (audio[: k * HOP_LENGTH].astype(np.float64).reshape(k, HOP_LENGTH) ** 2).mean(axis=1)
    active = p >= p.max() * 10 ** (floor_db / 10)
    return float(np.sqrt(p[active].mean() + 1e-20))


def add_noise(audio: np.ndarray, noise: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add a random stretch of `noise` (looped if short) at the given speech-to-noise ratio."""
    n = audio.shape[0]
    if noise.shape[0] < n:
        noise = np.tile(noise, int(np.ceil(n / noise.shape[0])) + 1)
    start = int(rng.integers(0, noise.shape[0] - n + 1))
    seg = noise[start: start + n].astype(np.float64)
    seg_rms = np.sqrt((seg ** 2).mean() + 1e-20)
    target = speech_level(audio) / (10 ** (snr_db / 20))
    return (audio + seg * (target / seg_rms)).astype(np.float32)


# --------------------------------------------------------------------------- banks


@dataclass
class Rir:
    path: Path
    t60: float
    source: str  # RWCP, RVB2014, air, or simulated room size


def _source(path: Path) -> str:
    name = path.stem.lower()
    for tag in ("rwcp", "rvb2014", "air"):
        if name.startswith(tag):
            return tag
    return "other"


def real_files() -> tuple[list[Path], list[Path]]:
    """(measured RIR files, recorded isotropic noise files) in real_rirs_isotropic_noises."""
    if not REAL.exists():
        raise FileNotFoundError(f"{REAL} missing - run scripts/download_acoustics.py")
    wavs = sorted(REAL.glob("*.wav"))
    noises = [p for p in wavs if re.search(r"noise", p.stem, re.I)]
    rirs = [p for p in wavs if p not in set(noises)]
    return rirs, noises


def real_rir_bank() -> list[Rir]:
    rirs, _ = real_files()
    return [Rir(p, t60(prepare_rir(read_mono(p))), _source(p)) for p in rirs]


def real_noise_bank(min_s: float = 2.0) -> list[np.ndarray]:
    _, noises = real_files()
    out = [read_mono(p) for p in noises]
    return [n for n in out if n.shape[0] >= min_s * SAMPLE_RATE and np.abs(n).max() > 0]


# --------------------------------------------------------------------------- training banks (simulated rooms)


class SimulatedRooms:
    """Simulated RIRs grouped by room, and point-source noises, read on demand.

    Training only: 3 room sizes x 200 rooms x 100 RIRs (image method, Ko et al. 2017) and the
    MUSAN point-source noises. As in Ko et al., a point-source noise is convolved with another
    RIR of the same room, so speech and noise come from different positions in one room.
    """

    def __init__(self, max_cached: int = 4000):
        if not SIMULATED.exists():
            raise FileNotFoundError(f"{SIMULATED} missing - run scripts/download_acoustics.py --only rirs")
        self.rooms: list[tuple[str, list[Path]]] = []
        for size_dir in sorted(SIMULATED.iterdir()):
            if not size_dir.is_dir():
                continue
            for room in sorted(size_dir.iterdir()):
                files = sorted(room.glob("*.wav"))
                if files:
                    self.rooms.append((size_dir.name, files))
        self.noises = sorted(POINT_NOISES.glob("*.wav"))
        if not self.rooms or not self.noises:
            raise FileNotFoundError("no simulated RIRs or point-source noises found")
        self._cache: dict[Path, np.ndarray] = {}
        self._max = max_cached

    def _get(self, path: Path, rir: bool) -> np.ndarray:
        a = self._cache.get(path)
        if a is None:
            a = read_mono(path)
            a = prepare_rir(a) if rir else a
            if len(self._cache) < self._max:
                self._cache[path] = a
        return a

    def augment(self, audio: np.ndarray, rng: np.random.Generator, p_reverb: float = 0.5, p_noise: float = 0.5,
                snr_range: tuple[float, float] = (5.0, 25.0)) -> tuple[np.ndarray, dict]:
        info = {"room": "", "rir": "", "noise": "", "snr_db": float("nan")}
        out = audio
        size, files = self.rooms[int(rng.integers(len(self.rooms)))]
        if rng.random() < p_reverb:
            f = files[int(rng.integers(len(files)))]
            out = reverberate(out, self._get(f, True))
            info.update(room=f"{size}/{f.parent.name}", rir=f.stem)
        if rng.random() < p_noise:
            nf = self.noises[int(rng.integers(len(self.noises)))]
            noise = self._get(nf, False)
            if noise.shape[0] >= SAMPLE_RATE // 10 and np.abs(noise).max() > 0:
                n = out.shape[0]
                if noise.shape[0] < n:
                    noise = np.tile(noise, int(np.ceil(n / noise.shape[0])))
                start = int(rng.integers(0, noise.shape[0] - n + 1))
                noise = noise[start: start + n]  # only the stretch that is used
                if info["rir"]:  # noise from another position in the same room
                    g = files[int(rng.integers(len(files)))]
                    noise = reverberate(noise, self._get(g, True))
                snr = float(rng.uniform(*snr_range))
                out = add_noise(out, noise, snr, rng)
                info.update(noise=nf.stem, snr_db=snr)
        return out, info
