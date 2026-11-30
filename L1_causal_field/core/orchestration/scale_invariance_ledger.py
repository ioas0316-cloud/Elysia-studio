"""
scale_invariance_ledger.py
==========================
스케일이 바뀔 때 "무엇이 보존되고, 무엇이 변해야 하며, 무엇이 복원 불가능한가"를
시스템이 스스로 구분해 장부(ledger)로 내놓는지 확인하는 정답 대조 실험.

목적(주객 구분):
  - 해상도 자체가 목적이 아니다. 스케일 로터 계층이 '보존/변화/복원불가'를
    감각(영상) 위에서 실제로 분별하는지를 확인하는 수단일 뿐이다.
  - 원본 4K 배열은 정답(ground truth)으로만 쓰고, 입력은 거기서 만든 1080p 저해상도다.

실험 1. 1080p -> 4K 정답 대조
  - 입력: 진짜 4K 9프레임을 1080p로 내린 것 (정답 4K는 평가에만 사용)
  - 복원: (a) 단일 프레임 Lanczos/Bicubic  (b) 다프레임 서브픽셀 정합 + 역투영(IBP)
  - 판정: 주파수 대역별 스펙트럼 SNR로 보존/부분복원/복원불가를 자동 분류
         정적 영역과 동적 영역(폭포)을 따로 평가
실험 2. 구조 표현의 실제 저장 용량 (환경맵 + 거시축 + 동적 로터) vs H.265
실험 3. 같은 구조에서 HD/2K/4K/8K를 각각 그려 스케일 간 일관성 확인
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[3]
L1_DIR = ROOT_DIR / "L1_causal_field"
EMB_DIR = L1_DIR / "core" / "embodiment"
for _p in (str(L1_DIR), str(EMB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.physics.causal_field import CausalField, ConnectivityBeam, InformationVoxel
from core.embodiment.real_tool_organ import discover_real_tool_organs

W4, H4 = 3840, 2160
WL, HL = 1920, 1080
S_UP = np.array([[2.0, 0.0, 0.5], [0.0, 2.0, 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

BAND_EDGES = [0.0, 0.0625, 0.125, 0.25, 0.375, 0.5]  # cycles/pixel at 4K (1080p Nyquist = 0.25)
BAND_NAMES = ["B0 거시 [0,1/16)", "B1 중시 [1/16,1/8)", "B2 중미시 [1/8,1/4)", "B3 1080p한계 초과 [1/4,3/8)", "B4 최미시 [3/8,1/2)"]
BAND_NAMES_EN = ["B0 macro", "B1 meso", "B2 fine(<=1080p Nyq)", "B3 beyond 1080p Nyq", "B4 finest"]


# ----------------------------------------------------------------------------
# 공용 측정 함수
# ----------------------------------------------------------------------------
def psnr(a: np.ndarray, b: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    d = a.astype(np.float32) - b.astype(np.float32)
    d2 = d * d
    if mask is not None:
        m = mask.astype(bool)
        if not np.any(m):
            return float("nan")
        mse = float(d2[m].mean())
    else:
        mse = float(d2.mean())
    return 99.0 if mse < 1e-9 else float(10.0 * math.log10(255.0 ** 2 / mse))


def ssim_gray(a_u8: np.ndarray, b_u8: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    a = cv2.cvtColor(a_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    b = cv2.cvtColor(b_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    k = (11, 11)
    mu_a = cv2.GaussianBlur(a, k, 1.5)
    mu_b = cv2.GaussianBlur(b, k, 1.5)
    saa = cv2.GaussianBlur(a * a, k, 1.5) - mu_a * mu_a
    sbb = cv2.GaussianBlur(b * b, k, 1.5) - mu_b * mu_b
    sab = cv2.GaussianBlur(a * b, k, 1.5) - mu_a * mu_b
    ssim_map = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2))
    if mask is not None:
        m = mask.astype(bool)
        return float(ssim_map[m].mean()) if np.any(m) else float("nan")
    return float(ssim_map.mean())


def band_spectrum(truth_u8: np.ndarray, recon_u8: np.ndarray) -> Dict[str, Any]:
    """대역별 정답 에너지 비중과 복원 스펙트럼 SNR(dB)."""
    gt = cv2.cvtColor(truth_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gr = cv2.cvtColor(recon_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    Ft = np.fft.fft2(gt - gt.mean())
    Fr = np.fft.fft2(gr - gr.mean())
    h, w = gt.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    r = np.sqrt(fx * fx + fy * fy)
    et_total = float((np.abs(Ft) ** 2)[r <= 0.5].sum()) + 1e-9
    out_snr, out_frac = [], []
    for lo, hi in zip(BAND_EDGES[:-1], BAND_EDGES[1:]):
        m = (r >= lo) & (r < hi)
        et = float((np.abs(Ft[m]) ** 2).sum()) + 1e-9
        ee = float((np.abs(Fr[m] - Ft[m]) ** 2).sum()) + 1e-9
        out_snr.append(round(10.0 * math.log10(et / ee), 2))
        out_frac.append(et / et_total)
    return {"snr_db": out_snr, "energy_fraction": [round(f * 100.0, 3) for f in out_frac]}


def m3(M: np.ndarray) -> np.ndarray:
    return np.vstack([M.astype(np.float64), [0.0, 0.0, 1.0]])


def lr_affine_to_hr(M_lr: np.ndarray) -> np.ndarray:
    """저해상도 좌표 아핀을 4K 좌표 아핀으로 해석적으로 승격 (S ∘ M ∘ S^-1)."""
    M3 = S_UP @ m3(M_lr) @ np.linalg.inv(S_UP)
    return M3[:2, :].astype(np.float32)


def register_ecc(ref_gray: np.ndarray, img_gray: np.ndarray) -> Tuple[np.ndarray, bool]:
    warp = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-7)
    try:
        _, warp = cv2.findTransformECC(ref_gray, img_gray, warp, cv2.MOTION_AFFINE, crit, None, 5)
        return warp.astype(np.float32), True
    except cv2.error:
        return np.eye(2, 3, dtype=np.float32), False


def _tile(img: np.ndarray, title: str, sub: str, color=(92, 236, 255)) -> np.ndarray:
    out = img.copy()
    ov = out.copy()
    cv2.rectangle(ov, (0, 0), (out.shape[1], 40), (8, 12, 22), -1)
    cv2.addWeighted(ov, 0.82, out, 0.18, 0, out)
    cv2.putText(out, title, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    cv2.putText(out, sub, (8, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (220, 232, 248), 1, cv2.LINE_AA)
    return out


def _canvas(w: int, h: int) -> np.ndarray:
    c = np.full((h, w, 3), (12, 16, 28), dtype=np.uint8)
    cv2.rectangle(c, (0, 0), (w - 1, h - 1), (40, 58, 92), 1)
    return c


def _bar_chart(w: int, h: int, title: str, labels: List[str], series: Dict[str, List[float]], colors: List[Tuple[int, int, int]], unit: str) -> np.ndarray:
    c = _canvas(w, h)
    cv2.putText(c, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (110, 236, 255), 1, cv2.LINE_AA)
    allv = [v for vs in series.values() for v in vs]
    vmax = max(max(allv), 1.0) * 1.1
    vmin = min(min(allv), 0.0)
    x0, y0, y1 = 36, 46, h - 54
    n, ns = len(labels), len(series)
    gw = (w - x0 - 12) / n
    bw = gw / (ns + 1)
    zero_y = int(y1 - (0 - vmin) / (vmax - vmin) * (y1 - y0))
    cv2.line(c, (x0, zero_y), (w - 8, zero_y), (90, 110, 150), 1)
    for si, (name, vals) in enumerate(series.items()):
        for i, v in enumerate(vals):
            bx = int(x0 + i * gw + (si + 0.5) * bw)
            by = int(y1 - (v - vmin) / (vmax - vmin) * (y1 - y0))
            cv2.rectangle(c, (bx, min(by, zero_y)), (bx + int(bw * 0.9), max(by, zero_y)), colors[si], -1)
            cv2.putText(c, f"{v:.1f}", (bx - 2, min(by, zero_y) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (230, 238, 250), 1, cv2.LINE_AA)
    for i, lb in enumerate(labels):
        cv2.putText(c, lb, (int(x0 + i * gw + 2), h - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (190, 206, 228), 1, cv2.LINE_AA)
    for si, name in enumerate(series.keys()):
        cv2.putText(c, name, (12 + si * 150, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.33, colors[si], 1, cv2.LINE_AA)
    cv2.putText(c, unit, (w - 70, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (190, 206, 228), 1, cv2.LINE_AA)
    return c


# ----------------------------------------------------------------------------
# 데이터 적재 / 등록 / 동적 마스크
# ----------------------------------------------------------------------------
def load_native_4k_window(frames_dir: Path, n_window: int = 9) -> Tuple[List[np.ndarray], List[int], int]:
    paths = sorted(frames_dir.glob("raw4k_*.png"))
    if len(paths) < n_window:
        raise FileNotFoundError(f"native 4K frames >= {n_window} needed in {frames_dir}")
    mid_all = len(paths) // 2
    lo = max(0, mid_all - n_window // 2)
    ids = list(range(lo, lo + n_window))
    frames = []
    for i in ids:
        bgr = cv2.imread(str(paths[i]), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        assert rgb.shape[1] == W4 and rgb.shape[0] == H4, f"not native 4K: {rgb.shape}"
        frames.append(rgb)
    return frames, ids, n_window // 2


def build_lr_stack(frames_4k: List[np.ndarray]) -> List[np.ndarray]:
    return [cv2.resize(f, (WL, HL), interpolation=cv2.INTER_AREA) for f in frames_4k]  # uint8 1080p 입력


def register_stack(lr_u8: List[np.ndarray], ref_idx: int) -> Tuple[List[np.ndarray], List[np.ndarray], List[Tuple[float, float]], int]:
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) for f in lr_u8]
    Ms_lr, Ms_hr, shifts, ok_count = [], [], [], 0
    for i, g in enumerate(gray):
        if i == ref_idx:
            M = np.eye(2, 3, dtype=np.float32)
            ok = True
        else:
            M, ok = register_ecc(gray[ref_idx], g)
        ok_count += int(ok)
        Ms_lr.append(M)
        Ms_hr.append(lr_affine_to_hr(M))
        shifts.append((round(float(M[0, 2]), 3), round(float(M[1, 2]), 3)))
    return Ms_lr, Ms_hr, shifts, ok_count


def dynamic_mask_from_lr(lr_u8: List[np.ndarray], Ms_lr: List[np.ndarray]) -> Tuple[np.ndarray, float]:
    aligned = []
    for f, M in zip(lr_u8, Ms_lr):
        aligned.append(cv2.warpAffine(f.astype(np.float32), M, (WL, HL), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT))
    st = np.std(np.stack(aligned, 0), axis=0).mean(axis=-1)
    st = cv2.GaussianBlur(st, (0, 0), 2.0)
    thr = max(8.0, 3.5 * float(np.median(st)))
    m = (st > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return m, thr


# ----------------------------------------------------------------------------
# 실험 1: 1080p -> 4K 정답 대조
# ----------------------------------------------------------------------------
def multiframe_ibp(lr_u8: List[np.ndarray], Ms_hr: List[np.ndarray], ref_idx: int, truth_u8: np.ndarray, iters: int = 6, tau: float = 6.0) -> Tuple[np.ndarray, List[float]]:
    """다프레임 서브픽셀 정합 + 반복 역투영(IBP). 정답은 반복 곡선 기록용으로만 쓰고, 반복 횟수는 사전 고정."""
    lr_f = [f.astype(np.float32) for f in lr_u8]
    HR = cv2.resize(lr_u8[ref_idx], (W4, H4), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
    curve = [psnr(truth_u8, np.clip(HR, 0, 255).astype(np.uint8))]
    n = len(lr_f)
    for _ in range(iters):
        acc = np.zeros_like(HR)
        for lr_i, Mh in zip(lr_f, Ms_hr):
            G = cv2.warpAffine(HR, Mh, (W4, H4), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
            pred = cv2.resize(G, (WL, HL), interpolation=cv2.INTER_AREA)
            res = lr_i - pred
            mag = cv2.GaussianBlur(np.abs(res).mean(axis=-1), (0, 0), 2.0)
            w = 1.0 / (1.0 + (mag / tau) ** 2)  # 동적/비정합 화소는 자동 감쇠
            res_up = cv2.resize(res * w[..., None], (W4, H4), interpolation=cv2.INTER_CUBIC)
            acc += cv2.warpAffine(res_up, Mh, (W4, H4), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
        HR += acc / n
        curve.append(psnr(truth_u8, np.clip(HR, 0, 255).astype(np.uint8)))
    return np.clip(HR, 0, 255).astype(np.uint8), curve


def classify_band(snr_mf: float, snr_base: float) -> str:
    if snr_mf >= 30.0:
        return "보존"
    if snr_mf - snr_base >= 1.5 and snr_mf >= 10.0:
        return "부분복원(다프레임 시차로 변화)"
    return "복원불가(정보 소실)"


def run_exp1(frames_4k: List[np.ndarray], ref_idx: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    truth = frames_4k[ref_idx]
    lr_u8 = build_lr_stack(frames_4k)
    Ms_lr, Ms_hr, shifts, ecc_ok = register_stack(lr_u8, ref_idx)
    dyn_lr, dyn_thr = dynamic_mask_from_lr(lr_u8, Ms_lr)
    dyn_hr = cv2.resize(dyn_lr.astype(np.float32), (W4, H4), interpolation=cv2.INTER_LINEAR) > 0.3
    stat_hr = ~dyn_hr

    lanczos = cv2.resize(lr_u8[ref_idx], (W4, H4), interpolation=cv2.INTER_LANCZOS4)
    bicubic = cv2.resize(lr_u8[ref_idx], (W4, H4), interpolation=cv2.INTER_CUBIC)
    t1 = time.perf_counter()
    mf, curve = multiframe_ibp(lr_u8, Ms_hr, ref_idx, truth, iters=6)
    t2 = time.perf_counter()

    res: Dict[str, Any] = {
        "frames_used": len(frames_4k),
        "ecc_registration_ok": f"{ecc_ok}/{len(frames_4k)}",
        "estimated_lr_shifts_px": shifts,
        "dynamic_pixels_pct": round(float(dyn_hr.mean() * 100.0), 2),
        "dynamic_threshold": round(dyn_thr, 2),
        "ibp_iterations_fixed": 6,
        "ibp_psnr_curve_db": [round(c, 2) for c in curve],
        "elapsed_register_sec": round(t1 - t0, 2),
        "elapsed_ibp_sec": round(t2 - t1, 2),
        "methods": {},
    }
    for name, img in (("bicubic_single", bicubic), ("lanczos_single", lanczos), ("multiframe_ibp", mf)):
        res["methods"][name] = {
            "psnr_all_db": round(psnr(truth, img), 2),
            "psnr_static_db": round(psnr(truth, img, stat_hr), 2),
            "psnr_dynamic_db": round(psnr(truth, img, dyn_hr), 2),
            "ssim_all": round(ssim_gray(truth, img), 4),
            "ssim_static": round(ssim_gray(truth, img, stat_hr), 4),
            "ssim_dynamic": round(ssim_gray(truth, img, dyn_hr), 4),
        }
    bs_l = band_spectrum(truth, lanczos)
    bs_m = band_spectrum(truth, mf)
    ledger = []
    for i, nm in enumerate(BAND_NAMES):
        ledger.append({
            "band": nm,
            "truth_energy_pct": bs_l["energy_fraction"][i],
            "snr_lanczos_db": bs_l["snr_db"][i],
            "snr_multiframe_db": bs_m["snr_db"][i],
            "gain_db": round(bs_m["snr_db"][i] - bs_l["snr_db"][i], 2),
            "verdict": classify_band(bs_m["snr_db"][i], bs_l["snr_db"][i]),
        })
    res["band_ledger"] = ledger
    res["_imgs"] = {"truth": truth, "lanczos": lanczos, "multiframe": mf, "dyn_hr": dyn_hr, "lr_ref": lr_u8[ref_idx]}
    res["_Ms_lr"] = Ms_lr
    res["_Ms_hr"] = Ms_hr
    res["_dyn_lr"] = dyn_lr
    return res


# ----------------------------------------------------------------------------
# 실험 2: 구조 표현의 실제 저장 용량 vs H.265
# ----------------------------------------------------------------------------
def _run(cmd: List[str], timeout: int = 300) -> None:
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=timeout)


def _hevc_encode_png_seq(ffmpeg: str, pattern: str, start_number: int, n_frames: int, out_mp4: Path, crf: int) -> int:
    _run([ffmpeg, "-y", "-start_number", str(start_number), "-framerate", "12", "-i", pattern, "-frames:v", str(n_frames),
          "-c:v", "libx265", "-preset", "fast", "-crf", str(crf), "-pix_fmt", "yuv420p", "-x265-params", "log-level=error", str(out_mp4)])
    return out_mp4.stat().st_size


def _decode_to_rgb_list(ffmpeg: str, mp4: Path, tmp: Path, n: int) -> List[np.ndarray]:
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    _run([ffmpeg, "-y", "-i", str(mp4), "-frames:v", str(n), str(tmp / "d_%04d.png")])
    out = []
    for p in sorted(tmp.glob("d_*.png"))[:n]:
        out.append(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB))
    return out


def _largest_component_bbox(mask_lr: np.ndarray, margin_lr: int = 24) -> Tuple[int, int, int, int]:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask_lr.astype(np.uint8), connectivity=8)
    if n <= 1:
        return 0, 0, 64, 64
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = stats[k, cv2.CC_STAT_LEFT], stats[k, cv2.CC_STAT_TOP], stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT]
    x0, y0 = max(0, x - margin_lr), max(0, y - margin_lr)
    x1, y1 = min(WL, x + w + margin_lr), min(HL, y + h + margin_lr)
    # 4K 좌표로 승격, 짝수 정렬
    X0, Y0, X1, Y1 = x0 * 2, y0 * 2, x1 * 2, y1 * 2
    X0 -= X0 % 2
    Y0 -= Y0 % 2
    X1 += X1 % 2
    Y1 += Y1 % 2
    return int(X0), int(Y0), int(X1 - X0), int(Y1 - Y0)


def _feather_alpha(w: int, h: int, ramp: int = 24) -> np.ndarray:
    ax = np.minimum(np.arange(w), np.arange(w)[::-1]).astype(np.float32)
    ay = np.minimum(np.arange(h), np.arange(h)[::-1]).astype(np.float32)
    a = np.clip(np.minimum(ay[:, None], ax[None, :]) / float(ramp), 0.0, 1.0)
    return a[..., None]


def structure_reconstruct(env_rgb: np.ndarray, Ms_hr: List[np.ndarray], dyn_crops: List[np.ndarray], bbox: Tuple[int, int, int, int]) -> List[np.ndarray]:
    x, y, w, h = bbox
    alpha = _feather_alpha(w, h)
    out = []
    for Mh, crop in zip(Ms_hr, dyn_crops):
        base = cv2.warpAffine(env_rgb, Mh, (W4, H4), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
        base[y:y + h, x:x + w] = base[y:y + h, x:x + w] * (1.0 - alpha) + crop.astype(np.float32) * alpha
        out.append(np.clip(base, 0, 255).astype(np.uint8))
    return out


def run_exp2(frames_4k: List[np.ndarray], ids: List[int], Ms_hr: List[np.ndarray], dyn_lr: np.ndarray, frames_dir: Path, work: Path, ffmpeg: str) -> Dict[str, Any]:
    work.mkdir(parents=True, exist_ok=True)
    n = len(frames_4k)
    raw_png_bytes = sum((frames_dir / f"raw4k_{i + 1:04d}.png").stat().st_size for i in ids)

    # --- H.265 기준선 (같은 9프레임, 같은 프리셋) ---
    baseline = []
    for crf in (20, 26, 32):
        mp4 = work / f"base_crf{crf}.mp4"
        size = _hevc_encode_png_seq(ffmpeg, str(frames_dir / "raw4k_%04d.png"), ids[0] + 1, n, mp4, crf)
        dec = _decode_to_rgb_list(ffmpeg, mp4, work / f"dec_base_{crf}", n)
        p = float(np.mean([psnr(a, b) for a, b in zip(frames_4k, dec)]))
        baseline.append({"codec": f"H.265 crf{crf}", "bytes": int(size), "psnr_db": round(p, 2)})

    # --- 구조 표현: 환경맵(정적 얼음) + 거시축(아핀) + 동적 로터(폭포 영역 크롭) ---
    ref_idx = n // 2
    aligned = [cv2.warpAffine(f, Mh, (W4, H4), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
               for f, Mh in zip(frames_4k, Ms_hr)]
    env = np.median(np.stack(aligned, 0), axis=0).astype(np.uint8)
    del aligned
    bbox = _largest_component_bbox(dyn_lr)
    x, y, w, h = bbox
    crops = [f[y:y + h, x:x + w] for f in frames_4k]
    dyn_dir = work / "dyn_png"
    if dyn_dir.exists():
        shutil.rmtree(dyn_dir)
    dyn_dir.mkdir(parents=True)
    for i, c in enumerate(crops):
        cv2.imwrite(str(dyn_dir / f"dyn_{i + 1:04d}.png"), cv2.cvtColor(c, cv2.COLOR_RGB2BGR))
    env_png = work / "env.png"
    cv2.imwrite(str(env_png), cv2.cvtColor(env, cv2.COLOR_RGB2BGR))
    affine_bytes = n * 6 * 4

    structure = []
    env_decoded_for_exp3 = None
    for crf_env in (20, 26):
        env_mp4 = work / f"env_crf{crf_env}.mp4"
        _run([ffmpeg, "-y", "-i", str(env_png), "-frames:v", "1", "-c:v", "libx265", "-preset", "fast", "-crf", str(crf_env),
              "-pix_fmt", "yuv420p", "-x265-params", "log-level=error", str(env_mp4)])
        dyn_mp4 = work / "dyn_crf20.mp4"
        dyn_bytes = _hevc_encode_png_seq(ffmpeg, str(dyn_dir / "dyn_%04d.png"), 1, n, dyn_mp4, 20)
        env_dec = _decode_to_rgb_list(ffmpeg, env_mp4, work / f"dec_env_{crf_env}", 1)[0]
        dyn_dec = _decode_to_rgb_list(ffmpeg, dyn_mp4, work / "dec_dyn", n)
        recon = structure_reconstruct(env_dec, Ms_hr, dyn_dec, bbox)
        p = float(np.mean([psnr(a, b) for a, b in zip(frames_4k, recon)]))
        env_bytes = env_mp4.stat().st_size
        total = env_bytes + dyn_bytes + affine_bytes
        structure.append({
            "codec": f"구조(환경맵 crf{crf_env}+동적크롭 crf20)",
            "bytes": int(total), "psnr_db": round(p, 2),
            "env_bytes": int(env_bytes), "dyn_bytes": int(dyn_bytes), "affine_bytes": int(affine_bytes),
        })
        if crf_env == 20:
            env_decoded_for_exp3 = env_dec

    return {
        "frames": n,
        "raw_png_bytes": int(raw_png_bytes),
        "dynamic_bbox_xywh_4k": list(bbox),
        "dynamic_bbox_area_pct": round(100.0 * w * h / float(W4 * H4), 2),
        "baseline_h265": baseline,
        "structure": structure,
        "honest_note": "9프레임(0.75초)뿐이라 환경맵 1장을 분할 상환할 시간축이 짧음. 카메라 이동 보상은 H.265도 모션벡터로 이미 수행함.",
        "_env_decoded": env_decoded_for_exp3,
        "_bbox": bbox,
    }


# ----------------------------------------------------------------------------
# 실험 3: 같은 구조에서 여러 해상도로 직접 그리기
# ----------------------------------------------------------------------------
def run_exp3(env_dec: np.ndarray, bbox: Tuple[int, int, int, int], frames_4k: List[np.ndarray], Ms_hr: List[np.ndarray], ref_idx: int) -> Dict[str, Any]:
    truth = frames_4k[ref_idx]
    Mh = Ms_hr[ref_idx]
    x, y, w, h = bbox
    crop = truth[y:y + h, x:x + w]
    results: Dict[str, Any] = {}
    renders: Dict[str, np.ndarray] = {}
    for name, (tw, th) in {"HD_720p": (1280, 720), "QHD_2K": (2560, 1440), "UHD_4K": (3840, 2160), "UHD_8K": (7680, 4320)}.items():
        t0 = time.perf_counter()
        s = tw / float(W4)
        S_out = np.array([[s, 0.0, (s - 1.0) / 2.0], [0.0, s, (s - 1.0) / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        M_out = (S_out @ m3(Mh))[:2, :].astype(np.float32)
        interp = cv2.INTER_LANCZOS4 if s >= 1.0 else cv2.INTER_AREA
        if s >= 1.0:
            base = cv2.warpAffine(env_dec, M_out, (tw, th), flags=interp, borderMode=cv2.BORDER_REFLECT)
            crop_r = cv2.resize(crop, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_LANCZOS4)
        else:
            full = cv2.warpAffine(env_dec, Mh, (W4, H4), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
            base = cv2.resize(full, (tw, th), interpolation=cv2.INTER_AREA)
            crop_r = cv2.resize(crop, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
        cx, cy = int(round(x * s)), int(round(y * s))
        ch, cw = crop_r.shape[:2]
        ch, cw = min(ch, th - cy), min(cw, tw - cx)
        alpha = _feather_alpha(cw, ch, max(4, int(24 * s)))
        patch = base[cy:cy + ch, cx:cx + cw].astype(np.float32)
        base[cy:cy + ch, cx:cx + cw] = np.clip(patch * (1 - alpha) + crop_r[:ch, :cw].astype(np.float32) * alpha, 0, 255).astype(np.uint8)
        t1 = time.perf_counter()
        renders[name] = base
        entry: Dict[str, Any] = {"size": [tw, th], "pixels_M": round(tw * th / 1e6, 2), "render_sec": round(t1 - t0, 3)}
        if tw <= W4:
            ref = truth if tw == W4 else cv2.resize(truth, (tw, th), interpolation=cv2.INTER_AREA)
            entry["psnr_vs_true_downscaled_db"] = round(psnr(ref, base), 2)
            entry["ssim_vs_true_downscaled"] = round(ssim_gray(ref, base), 4)
        results[name] = entry
    down8 = cv2.resize(renders["UHD_8K"], (W4, H4), interpolation=cv2.INTER_AREA)
    results["UHD_8K"]["psnr_8k_down_to_4k_vs_4k_render_db"] = round(psnr(renders["UHD_4K"], down8), 2)
    results["UHD_8K"]["honest_note"] = "8K는 4K 구조를 좌표 변환으로 보간한 것이며 새 정보가 없다. 4K보다 미세한 진짜 정보는 이 구조에 저장돼 있지 않다."
    down2k = cv2.resize(renders["UHD_4K"], (2560, 1440), interpolation=cv2.INTER_AREA)
    results["QHD_2K"]["consistency_psnr_4k_down_vs_2k_render_db"] = round(psnr(down2k, renders["QHD_2K"]), 2)
    return results


# ----------------------------------------------------------------------------
# 증명 시트 / 보고
# ----------------------------------------------------------------------------
def _pick_roi(truth: np.ndarray, region: np.ndarray, rw: int, rh: int, step: int = 80) -> Tuple[int, int]:
    gray = cv2.cvtColor(truth, cv2.COLOR_RGB2GRAY)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    best, xy = -1.0, (W4 // 2, H4 // 2)
    for ry in range(0, H4 - rh, step):
        for rx in range(0, W4 - rw, step):
            if region[ry:ry + rh, rx:rx + rw].mean() < 0.85:
                continue
            sc = float(lap[ry:ry + rh, rx:rx + rw].mean())
            if sc > best:
                best, xy = sc, (rx, ry)
    return xy


def build_sheet(e1: Dict[str, Any], e2: Dict[str, Any], e3: Dict[str, Any], out_png: Path) -> None:
    imgs = e1["_imgs"]
    truth, lan, mf, dyn_hr = imgs["truth"], imgs["lanczos"], imgs["multiframe"], imgs["dyn_hr"]
    rw, rh, z = 160, 90, 3
    stat_xy = _pick_roi(truth, ~dyn_hr, rw, rh)
    dyn_xy = _pick_roi(truth, dyn_hr | (cv2.dilate(dyn_hr.astype(np.uint8), np.ones((61, 61), np.uint8)) > 0), rw, rh, 40)

    def crop_z(im, xy):
        return cv2.resize(im[xy[1]:xy[1] + rh, xy[0]:xy[0] + rw], (rw * z, rh * z), interpolation=cv2.INTER_NEAREST)

    rows = []
    for label, xy in (("static cliff/forest", stat_xy), ("waterfall (dynamic)", dyn_xy)):
        t_c, l_c, m_c = crop_z(truth, xy), crop_z(lan, xy), crop_z(mf, xy)
        pl = psnr(truth[xy[1]:xy[1] + rh, xy[0]:xy[0] + rw], lan[xy[1]:xy[1] + rh, xy[0]:xy[0] + rw])
        pm = psnr(truth[xy[1]:xy[1] + rh, xy[0]:xy[0] + rw], mf[xy[1]:xy[1] + rh, xy[0]:xy[0] + rw])
        err = np.abs(truth[xy[1]:xy[1] + rh, xy[0]:xy[0] + rw].astype(np.float32) - mf[xy[1]:xy[1] + rh, xy[0]:xy[0] + rw].astype(np.float32)).mean(-1)
        heat = cv2.cvtColor(cv2.applyColorMap(np.clip(err * 8, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        heat = cv2.resize(heat, (rw * z, rh * z), interpolation=cv2.INTER_NEAREST)
        rows.append(np.hstack([
            _tile(t_c, f"[{label}] TRUE native 4K", "ground truth (eval only)", (96, 245, 175)),
            _tile(l_c, "1080p -> 4K Lanczos (1 frame)", f"ROI PSNR {pl:.2f} dB", (255, 170, 110)),
            _tile(m_c, "1080p x9 frames -> 4K multi-frame", f"ROI PSNR {pm:.2f} dB ({pm - pl:+.2f})", (96, 245, 175)),
            _tile(heat, "|TRUE - multi-frame| x8", "bright = unrecovered", (255, 190, 90)),
        ]))
    tw = rw * z
    lg = e1["band_ledger"]
    chart1 = _bar_chart(tw, 270, "Spectral SNR per band (dB, higher=better)", ["B0", "B1", "B2", "B3", "B4"],
                        {"Lanczos": [b["snr_lanczos_db"] for b in lg], "Multi-frame": [b["snr_multiframe_db"] for b in lg]},
                        [(255, 170, 110), (96, 245, 175)], "dB")
    cur = e1["ibp_psnr_curve_db"]
    chart2 = _bar_chart(tw, 270, "IBP iteration vs TRUE PSNR (dB)", [f"it{i}" for i in range(len(cur))], {"PSNR": cur}, [(110, 200, 255)], "dB")
    base_sz = [b["bytes"] / 1e6 for b in e2["baseline_h265"]]
    struct_sz = [s["bytes"] / 1e6 for s in e2["structure"]]
    lab = [b["codec"].replace("H.265 ", "H265 ") + f" {b['psnr_db']}dB" for b in e2["baseline_h265"]] + [f"STRUCT-{i + 1} {s['psnr_db']}dB" for i, s in enumerate(e2["structure"])]
    chart3 = _bar_chart(tw, 270, f"Bytes (MB) 9 frames 4K; raw PNG={e2['raw_png_bytes'] / 1e6:.0f}MB", [l[:14] for l in lab], {"MB": base_sz + struct_sz}, [(255, 200, 100)], "MB")
    led = _canvas(tw, 270)
    cv2.putText(led, "Scale ledger: preserved / changed / lost", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (110, 236, 255), 1, cv2.LINE_AA)
    for i, b in enumerate(lg):
        v = b["verdict"]
        tag = "PRESERVED" if v.startswith("보존") else ("PARTIAL(parallax)" if v.startswith("부분") else "LOST")
        col = (96, 245, 175) if tag == "PRESERVED" else ((255, 210, 100) if tag.startswith("PARTIAL") else (255, 130, 120))
        cv2.putText(led, f"{BAND_NAMES_EN[i][:22]:22s} {b['snr_multiframe_db']:6.1f}dB  {tag}", (10, 52 + i * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)
        cv2.putText(led, f"  energy {b['truth_energy_pct']:.3f}%  gain vs Lanczos {b['gain_db']:+.2f}dB", (10, 66 + i * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (190, 206, 228), 1, cv2.LINE_AA)
    m_all = e1["methods"]
    cv2.putText(led, f"Static PSNR  L {m_all['lanczos_single']['psnr_static_db']} -> MF {m_all['multiframe_ibp']['psnr_static_db']}", (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (230, 238, 250), 1, cv2.LINE_AA)
    cv2.putText(led, f"Dynamic PSNR L {m_all['lanczos_single']['psnr_dynamic_db']} -> MF {m_all['multiframe_ibp']['psnr_dynamic_db']}", (10, 222), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (230, 238, 250), 1, cv2.LINE_AA)
    cv2.putText(led, f"dynamic px {e1['dynamic_pixels_pct']}% | ECC reg {e1['ecc_registration_ok']}", (10, 244), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (190, 206, 228), 1, cv2.LINE_AA)
    row3 = np.hstack([chart1, chart2, chart3, led])
    body = np.vstack(rows + [row3])
    hdr = np.zeros((54, body.shape[1], 3), dtype=np.uint8)
    hdr[:] = (8, 12, 24)
    cv2.putText(hdr, "SCALE INVARIANCE LEDGER: what is preserved / changed / lost when 1080p -> 4K (ground truth = real native 4K drone footage)",
                (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (96, 238, 255), 2, cv2.LINE_AA)
    cv2.putText(hdr, f"Exp3 render: HD {e3['HD_720p'].get('psnr_vs_true_downscaled_db')}dB | 2K {e3['QHD_2K'].get('psnr_vs_true_downscaled_db')}dB | 4K {e3['UHD_4K'].get('psnr_vs_true_downscaled_db')}dB | 8K->4K consistency {e3['UHD_8K'].get('psnr_8k_down_to_4k_vs_4k_render_db')}dB (8K adds no new info)",
                (14, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (195, 238, 212), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_png), cv2.cvtColor(np.vstack([hdr, body]), cv2.COLOR_RGB2BGR))


def sync_causal_field(e1: Dict[str, Any]) -> Dict[str, int]:
    cf = CausalField()
    for i, b in enumerate(e1["band_ledger"]):
        cf.add_voxel(InformationVoxel(
            id=f"scale_band::B{i}",
            content=f"{BAND_NAMES[i]} -> {b['verdict']}",
            tensor=np.array([float(i), b["snr_lanczos_db"], b["snr_multiframe_db"], b["truth_energy_pct"]], dtype=np.float32),
            mass=1.0 + b["truth_energy_pct"] / 25.0,
            position=np.array([float(i), 0.0, 0.0], dtype=np.float32),
            scale_level=float(i),
        ))
    for i in range(len(e1["band_ledger"]) - 1):
        cf.beams.append(ConnectivityBeam(source_id=f"scale_band::B{i}", target_id=f"scale_band::B{i + 1}", strength=1.0, rest_length=1.0))
    return {"voxels": len(cf.voxels), "beams": len(cf.beams)}


def run_scale_invariance_ledger(out_dir: Optional[Path] = None) -> Dict[str, Any]:
    out_dir = out_dir or (ROOT_DIR / "data" / "open_sandbox" / "scale_4k_8k")
    frames_dir = out_dir / "raw_4k_frames"
    t0 = time.perf_counter()
    ffmpeg = discover_real_tool_organs()["organs"]["ffmpeg_4k_media"].get("binary")
    if not ffmpeg:
        raise RuntimeError("FFmpeg required")
    frames_4k, ids, ref_idx = load_native_4k_window(frames_dir, 9)
    e1 = run_exp1(frames_4k, ref_idx)
    e2 = run_exp2(frames_4k, ids, e1["_Ms_hr"], e1["_dyn_lr"], frames_dir, out_dir / "exp2_work", ffmpeg)
    e3 = run_exp3(e2["_env_decoded"], e2["_bbox"], frames_4k, e1["_Ms_hr"], ref_idx)
    proof = out_dir / "elysia_scale_invariance_ledger.png"
    build_sheet(e1, e2, e3, proof)
    cf_sync = sync_causal_field(e1)
    report = {
        "status": "ok",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "source": "Whitewater Falls native 4K drone (Wikimedia Commons), 9 consecutive frames",
        "exp1_groundtruth_1080p_to_4k": {k: v for k, v in e1.items() if not k.startswith("_")},
        "exp2_capacity_vs_h265": {k: v for k, v in e2.items() if not k.startswith("_")},
        "exp3_cross_scale_render": e3,
        "causal_field_sync": cf_sync,
        "proof_png_path": str(proof),
    }
    try:
        from core.orchestration.unified_multiscale_rotor_spine import UnifiedMultiScaleRotorSpine
        spine = UnifiedMultiScaleRotorSpine(ROOT_DIR)
        report["unified_spine_sync"] = spine.ingest_scale_invariance_ledger(report)
    except Exception:
        pass
    rep = ROOT_DIR / "data" / "open_sandbox" / "cognitive_world" / "elysia_scale_invariance_ledger_report.json"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["report_path"] = str(rep)
    return report


if __name__ == "__main__":
    print(json.dumps(run_scale_invariance_ledger(), indent=2, ensure_ascii=True))
