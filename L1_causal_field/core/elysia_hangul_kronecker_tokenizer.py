"""
Shared Articulatory-Acoustic Hangul Kronecker Tokenizer
======================================================
Replaces arbitrary `linspace(0, 2*pi)` index angles with a real shared human
vocal-tract basis (IPA articulatory-acoustic coordinates):

  Consonants (5 physical axes):
    [place_front_to_back, manner_stricture, aspiration_tension, voicing, nasality]
      - place:      0.00 bilabial -> 0.16 labiodental -> 0.28 dental -> 0.42 alveolar
                    -> 0.62 postalveolar/palatal -> 0.80 velar -> 1.00 glottal
      - manner:     0.00 plosive -> 0.30 affricate -> 0.55 fricative -> 0.75 nasal -> 1.00 liquid/approx
      - aspiration: 0.00 voiced/lax -> 0.35 lenis -> 0.75 fortis/tense -> 1.00 aspirated
      - voicing:    0.00 voiceless -> 1.00 voiced
      - nasality:   0.00 oral -> 1.00 nasal

  Vowels (4 physical axes linked to acoustics F1/F2):
    [height_F1_inv, backness_F2_inv, rounding, glide_delta]

Because Hangul is grounded in the SAME biological vocal-tract physics as all human
speech, unseen foreign phonemes (e.g., f, v, theta, eth, z, r, l, sh) project into
the SAME continuum — revealing nearest Hangul anchors AND true unoccupied "unknown
gaps" where Hangul lacks a native equivalent!
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import wave

import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# Unicode Hangul composition tables (standard order)
CHO_LIST = ["ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]
JUNG_LIST = ["ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ", "ㅙ", "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ"]
JONG_LIST = ["", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]

# 5D real articulatory-acoustic features: [place, manner, aspiration_tension, voicing, nasality]
CONSONANT_ARTICULATORY: Dict[str, Tuple[float, float, float, float, float]] = {
    "":  (0.50, 1.00, 0.00, 1.00, 0.00),  # open coda
    "ㅁ": (0.00, 0.75, 0.00, 1.00, 1.00),  # bilabial nasal
    "ㅂ": (0.00, 0.00, 0.35, 0.25, 0.00),  # bilabial lenis stop
    "ㅃ": (0.00, 0.00, 0.75, 0.00, 0.00),  # bilabial fortis stop
    "ㅍ": (0.00, 0.00, 1.00, 0.00, 0.00),  # bilabial aspirated stop
    "ㄴ": (0.42, 0.75, 0.00, 1.00, 1.00),  # alveolar nasal
    "ㄷ": (0.42, 0.00, 0.35, 0.25, 0.00),  # alveolar lenis stop
    "ㄸ": (0.42, 0.00, 0.75, 0.00, 0.00),  # alveolar fortis stop
    "ㅌ": (0.42, 0.00, 1.00, 0.00, 0.00),  # alveolar aspirated stop
    "ㄹ": (0.42, 1.00, 0.00, 1.00, 0.00),  # alveolar liquid (tap/lateral)
    "ㅅ": (0.42, 0.55, 0.35, 0.00, 0.00),  # alveolar lenis fricative
    "ㅆ": (0.42, 0.55, 0.75, 0.00, 0.00),  # alveolar fortis fricative
    "ㅈ": (0.62, 0.30, 0.35, 0.20, 0.00),  # alveolo-palatal lenis affricate
    "ㅉ": (0.62, 0.30, 0.75, 0.00, 0.00),  # alveolo-palatal fortis affricate
    "ㅊ": (0.62, 0.30, 1.00, 0.00, 0.00),  # alveolo-palatal aspirated affricate
    "ㄱ": (0.80, 0.00, 0.35, 0.25, 0.00),  # velar lenis stop
    "ㄲ": (0.80, 0.00, 0.75, 0.00, 0.00),  # velar fortis stop
    "ㅋ": (0.80, 0.00, 1.00, 0.00, 0.00),  # velar aspirated stop
    "ㅇ": (0.80, 0.75, 0.00, 1.00, 1.00),  # velar nasal (onset null / coda ng)
    "ㅎ": (1.00, 0.55, 0.85, 0.00, 0.00),  # glottal fricative
}
# Coda clusters inherit their primary articulatory release locus
for _cl, _base in [
    ("ㄳ", "ㄱ"), ("ㄵ", "ㄴ"), ("ㄶ", "ㄴ"), ("ㄺ", "ㄱ"),
    ("ㄻ", "ㅁ"), ("ㄼ", "ㅂ"), ("ㄽ", "ㄹ"), ("ㄾ", "ㄹ"),
    ("ㄿ", "ㅍ"), ("ㅀ", "ㄹ"), ("ㅄ", "ㅂ"),
]:
    CONSONANT_ARTICULATORY[_cl] = CONSONANT_ARTICULATORY[_base]

# 4D vowel articulatory-acoustic features: [height_F1_inv, backness_F2_inv, rounding, glide_delta]
VOWEL_ARTICULATORY: Dict[str, Tuple[float, float, float, float]] = {
    "ㅏ": (0.10, 0.65, 0.0, 0.0), "ㅐ": (0.28, 0.22, 0.0, 0.0),
    "ㅑ": (0.10, 0.65, 0.0, 0.8), "ㅒ": (0.28, 0.22, 0.0, 0.8),
    "ㅓ": (0.42, 0.78, 0.1, 0.0), "ㅔ": (0.48, 0.18, 0.0, 0.0),
    "ㅕ": (0.42, 0.78, 0.1, 0.8), "ㅖ": (0.48, 0.18, 0.0, 0.8),
    "ㅗ": (0.68, 0.90, 1.0, 0.0), "ㅘ": (0.35, 0.75, 0.6, 0.9),
    "ㅙ": (0.35, 0.45, 0.5, 0.9), "ㅚ": (0.62, 0.30, 0.8, 0.4),
    "ㅛ": (0.68, 0.90, 1.0, 0.8), "ㅜ": (0.92, 0.95, 1.0, 0.0),
    "ㅝ": (0.55, 0.82, 0.6, 0.9), "ㅞ": (0.55, 0.38, 0.5, 0.9),
    "ㅟ": (0.90, 0.22, 0.8, 0.5), "ㅠ": (0.92, 0.95, 1.0, 0.8),
    "ㅡ": (0.92, 0.72, 0.0, 0.0), "ㅢ": (0.90, 0.45, 0.0, 0.8),
    "ㅣ": (0.95, 0.05, 0.0, 0.0),
}

# Unseen foreign / IPA consonants in the EXACT SAME 5D vocal-tract substrate
# (NOT part of Hangul tables — used strictly for cross-script transfer & gap detection!)
FOREIGN_IPA_CONSONANTS: Dict[str, Tuple[float, float, float, float, float]] = {
    "p": (0.00, 0.00, 0.92, 0.00, 0.00),
    "b": (0.00, 0.00, 0.12, 1.00, 0.00),
    "f": (0.16, 0.55, 0.50, 0.00, 0.00),  # labiodental voiceless fricative (GAP!)
    "v": (0.16, 0.55, 0.10, 1.00, 0.00),  # labiodental voiced fricative (GAP!)
    "θ": (0.28, 0.55, 0.45, 0.00, 0.00),  # dental voiceless fricative 'th' (GAP!)
    "ð": (0.28, 0.55, 0.10, 1.00, 0.00),  # dental voiced fricative 'th' (GAP!)
    "t": (0.42, 0.00, 0.90, 0.00, 0.00),
    "d": (0.42, 0.00, 0.12, 1.00, 0.00),
    "z": (0.42, 0.55, 0.10, 1.00, 0.00),  # alveolar voiced fricative (GAP!)
    "ʃ": (0.58, 0.55, 0.50, 0.00, 0.00),  # postalveolar fricative 'sh'
    "l": (0.42, 1.00, 0.00, 1.00, 0.00),
    "r": (0.52, 1.00, 0.10, 1.00, 0.00),  # postalveolar approximant
    "k": (0.80, 0.00, 0.92, 0.00, 0.00),
    "g": (0.80, 0.00, 0.12, 1.00, 0.00),
    "ŋ": (0.80, 0.75, 0.00, 1.00, 1.00),
    "h": (1.00, 0.55, 0.80, 0.00, 0.00),
}

AXIS_NAMES_C = ("place", "manner", "aspiration_tension", "voicing", "nasality")


def _feature_to_angle(vec: Tuple[float, ...]) -> float:
    """Deterministic continuous projection from physical vocal-tract vector -> phase angle [0, 2pi)."""
    weights = (1.0, 0.618, 0.382, 0.236, 0.146)
    s = sum(v * w for v, w in zip(vec, weights))
    denom = sum(weights[: len(vec)]) + 1e-9
    return float((s / denom) * 2.0 * math.pi)


def align_foreign_phoneme_to_hangul_basis(symbol: str) -> Dict[str, Any]:
    """
    Projects an unseen foreign/IPA consonant onto the SAME shared vocal-tract
    basis as Hangul consonants.
    - Computes nearest Hangul anchor + exact physical delta vector.
    - Computes `unknown_gap_threshold` empirically from Hangul's own median
      nearest-neighbor spacing (ZERO magic hardcoded gap threshold!).
    """
    if symbol not in FOREIGN_IPA_CONSONANTS:
        return {"status": "unknown_symbol", "symbol": symbol}

    hangul_items = [(ch, np.asarray(CONSONANT_ARTICULATORY[ch], dtype=np.float64)) for ch in CHO_LIST]
    # Empirical intra-Hangul nearest-neighbor spacing distribution
    nn_dists = []
    for i, (_, vi) in enumerate(hangul_items):
        d_min = min(float(np.linalg.norm(vi - vj)) for j, (_, vj) in enumerate(hangul_items) if i != j)
        nn_dists.append(d_min)
    med_nn = float(np.median(nn_dists))
    mad_nn = float(np.median(np.abs(np.asarray(nn_dists) - med_nn)))
    # A genuine "unknown gap" lies farther from every Hangul anchor than Hangul's own spacing + dispersion
    gap_threshold = med_nn + 1.0 * max(1.4826 * mad_nn, 1e-4)

    target_v = np.asarray(FOREIGN_IPA_CONSONANTS[symbol], dtype=np.float64)
    ranked = sorted(
        ((ch, float(np.linalg.norm(target_v - v)), target_v - v) for ch, v in hangul_items),
        key=lambda x: x[1],
    )
    best_ch, best_d, best_delta = ranked[0]
    second_ch, second_d, _ = ranked[1]
    is_gap = best_d > gap_threshold
    delta_map = {k: round(float(val), 4) for k, val in zip(AXIS_NAMES_C, best_delta.tolist()) if abs(float(val)) >= 0.04}
    return {
        "foreign_symbol": symbol,
        "vocal_tract_vec": [round(float(x), 4) for x in target_v.tolist()],
        "nearest_hangul_anchor": best_ch,
        "nearest_distance": round(best_d, 4),
        "second_hangul_anchor": second_ch,
        "second_distance": round(second_d, 4),
        "empirical_hangul_gap_threshold": round(gap_threshold, 4),
        "articulatory_delta_from_anchor": delta_map,
        "is_unoccupied_unknown_gap": bool(is_gap),
        "recognition_state": "new_gap_differentiate" if is_gap else "absorbed_near_existing_anchor",
    }


def measure_wav_articulatory_acoustics(wav_path: Path, max_seconds: float = 4.0) -> Dict[str, Any]:
    """
    Measures real physical acoustic correlates of speech from an actual .wav file:
      - low_band_voicing_ratio (80-400Hz periodic energy)
      - mid_vowel_ratio (400-2500Hz F1/F2 vocal-tract resonance)
      - fricative_high_ratio (2500-7000Hz turbulent noise)
      - top-2 spectral peaks (approx F1/F2 Hz)
      - spectral centroid (Hz) & zero-crossing rate
    """
    wp = Path(wav_path)
    if not wp.exists():
        return {"status": "missing_wav", "path": str(wp)}
    with wave.open(str(wp), "rb") as wf:
        sr = int(wf.getframerate())
        ch = int(wf.getnchannels())
        sw = int(wf.getsampwidth())
        n_read = min(wf.getnframes(), int(sr * max_seconds))
        raw = wf.readframes(n_read)
    if sw != 2 or not raw:
        return {"status": "unsupported_pcm", "path": str(wp)}
    sig = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if ch > 1 and sig.size >= ch:
        sig = sig.reshape(-1, ch).mean(axis=1)
    win = np.hanning(sig.size)
    mag = np.abs(np.fft.rfft(sig * win))
    freqs = np.fft.rfftfreq(sig.size, d=1.0 / max(sr, 1))
    power = mag * mag
    total_p = float(np.sum(power)) + 1e-12

    low_r = float(np.sum(power[(freqs >= 80) & (freqs < 400)]) / total_p)
    mid_r = float(np.sum(power[(freqs >= 400) & (freqs < 2500)]) / total_p)
    hi_r = float(np.sum(power[(freqs >= 2500) & (freqs <= min(7000, sr * 0.48))]) / total_p)
    centroid_hz = float(np.sum(freqs * power) / total_p)
    zcr = float(np.mean(np.abs(np.diff(np.signbit(sig)))))

    # Rough F1 (250-900Hz) & F2 (900-2800Hz) resonance peaks
    f1_mask = (freqs >= 250) & (freqs < 900)
    f2_mask = (freqs >= 900) & (freqs <= min(2800, sr * 0.48))
    f1_hz = float(freqs[f1_mask][int(np.argmax(mag[f1_mask]))]) if np.any(f1_mask) else 0.0
    f2_hz = float(freqs[f2_mask][int(np.argmax(mag[f2_mask]))]) if np.any(f2_mask) else 0.0
    return {
        "status": "ok",
        "file": wp.name,
        "sample_rate_hz": sr,
        "duration_s": round(float(sig.size / max(sr, 1)), 3),
        "rms": round(float(np.sqrt(np.mean(sig * sig) + 1e-12)), 5),
        "zcr": round(zcr, 5),
        "spectral_centroid_hz": round(centroid_hz, 1),
        "voicing_low_80_400_ratio": round(low_r, 4),
        "vowel_mid_400_2500_ratio": round(mid_r, 4),
        "fricative_hi_2500_7000_ratio": round(hi_r, 4),
        "f1_peak_hz": round(f1_hz, 1),
        "f2_peak_hz": round(f2_hz, 1),
    }


def _default_articulatory_angles() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    cho = np.array([_feature_to_angle(CONSONANT_ARTICULATORY[c]) for c in CHO_LIST], dtype=np.float32)
    jung = np.array([_feature_to_angle(VOWEL_ARTICULATORY[v]) for v in JUNG_LIST], dtype=np.float32)
    jong = np.array([_feature_to_angle(CONSONANT_ARTICULATORY[c]) for c in JONG_LIST], dtype=np.float32)
    return cho, jung, jong


if HAS_TORCH:
    class HangulKroneckerTokenizer(nn.Module):
        """
        Articulatory-grounded Hangul jamo 2x2 Kronecker 64D wavevector generator.
        Angles originate from real human vocal-tract axes (NOT arbitrary linspace).
        """
        def __init__(self, target_dim: int = 64):
            super().__init__()
            assert target_dim == 64, "Kronecker (2x2)^3 expansion yields exactly 64 dimensions."
            self.target_dim = target_dim
            cho_a, jung_a, jong_a = _default_articulatory_angles()
            self.cho_angles = nn.Parameter(torch.from_numpy(cho_a))
            self.jung_angles = nn.Parameter(torch.from_numpy(jung_a))
            self.jong_angles = nn.Parameter(torch.from_numpy(jong_a))

        def _char_to_jamo_indices(self, char: str):
            code = ord(char) - 0xAC00
            if code < 0 or code > 11171:
                return None
            return code // 588, (code % 588) // 28, code % 28

        def _build_2x2_rotation_matrix(self, theta: torch.Tensor) -> torch.Tensor:
            c, s = torch.cos(theta), torch.sin(theta)
            return torch.stack([torch.stack([c, -s]), torch.stack([s, c])])

        def kronecker_product_2x2(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
            return torch.einsum("ij,kl->ikjl", A, B).reshape(4, 4)

        def kronecker_product_4x2(self, A_4x4: torch.Tensor, B_2x2: torch.Tensor) -> torch.Tensor:
            return torch.einsum("ij,kl->ikjl", A_4x4, B_2x2).reshape(8, 8)

        def forward(self, text: str) -> torch.Tensor:
            wavevectors = []
            for char in text:
                indices = self._char_to_jamo_indices(char)
                if indices is None:
                    wavevectors.append(torch.zeros(self.target_dim))
                    continue
                cho_idx, jung_idx, jong_idx = indices
                M_4x4 = self.kronecker_product_2x2(
                    self._build_2x2_rotation_matrix(self.cho_angles[cho_idx]),
                    self._build_2x2_rotation_matrix(self.jung_angles[jung_idx]),
                )
                M_8x8 = self.kronecker_product_4x2(
                    M_4x4,
                    self._build_2x2_rotation_matrix(self.jong_angles[jong_idx]),
                )
                wavevectors.append(M_8x8.reshape(-1))
            return torch.stack(wavevectors)
else:
    class HangulKroneckerTokenizer:  # type: ignore[no-redef]
        def __init__(self, target_dim: int = 64):
            assert target_dim == 64, "Kronecker (2x2)^3 expansion yields exactly 64 dimensions."
            self.target_dim = target_dim
            self.cho_angles, self.jung_angles, self.jong_angles = _default_articulatory_angles()

        def _char_to_jamo_indices(self, char: str):
            code = ord(char) - 0xAC00
            if code < 0 or code > 11171:
                return None
            return code // 588, (code % 588) // 28, code % 28

        def _build_2x2_rotation_matrix(self, theta: float) -> np.ndarray:
            c, s = math.cos(theta), math.sin(theta)
            return np.array([[c, -s], [s, c]], dtype=np.float32)

        def forward(self, text: str) -> np.ndarray:
            wavevectors = []
            for char in text:
                indices = self._char_to_jamo_indices(char)
                if indices is None:
                    wavevectors.append(np.zeros(self.target_dim, dtype=np.float32))
                    continue
                cho_idx, jung_idx, jong_idx = indices
                M_4x4 = np.kron(
                    self._build_2x2_rotation_matrix(float(self.cho_angles[cho_idx])),
                    self._build_2x2_rotation_matrix(float(self.jung_angles[jung_idx])),
                )
                M_8x8 = np.kron(
                    M_4x4,
                    self._build_2x2_rotation_matrix(float(self.jong_angles[jong_idx])),
                )
                wavevectors.append(M_8x8.reshape(-1))
            return np.array(wavevectors, dtype=np.float32)

        def __call__(self, text: str):
            return self.forward(text)
