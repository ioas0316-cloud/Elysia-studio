"""
rotor_world_4d.py
=================
4D Motor-Rotor World Engine & Camera Cross-Section / Wide-Angle FOV Slicer.

Core Principle ("배경화면과 마우스 이동" — Rotor Composition IS the Computation):
- 2D videos are NOT deformed frame-by-frame as final scenes; they are ingested ONCE
  as raw real-world material (albedo, CUDA 3D depth, surface normals, light spectrum)
  and crystallized into immutable 3D Static Ice (t=0) assets.
- All object motion (spheres, satellites, lifted 3D subjects, macro environments)
  and hierarchical articulation are represented in 3D Projective Geometric Algebra
  (G_{3,0,1} / Dual-Quaternion Motors: M = (rw, rx, ry, rz, dw, dx, dy, dz, s)).
- Pure scalar 8-float Motor algebra (zero per-op array allocation, zero per-vertex
  CPU mutation during motion!):
      M_world = M_parent ⊗ M_local
      M_view  = M_cam† ⊗ M_world
- Video production / cinematography is simply slicing this 4D Rotor World with a
  Camera Motor + continuous FOV (Wide-Angle / Telephoto) cross-section frustum.

4 Continuities & CausalField Integration:
- Relationship: Continuous depth-potential foreground/backdrop coupling + curved 3D dome
  cyclorama + 3D normal directional lighting.
- Connectivity: Synchronizes every 4D world node into CausalField InformationVoxels
  and ConnectivityBeams (macro -> backdrop / subject / orbital_sphere -> satellite / camera).
- Mobility: Continuous closed-form screw-axis evolution exp(t * B_screw) without tick drift.
- Informational Continuity: Single immutable Static Ice substrate shared identically by
  offline CUDA Rotor-Frame capture (PNG/MP4) and live WebGL2 GPU Motor shader viewport.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[3]
L1_DIR = ROOT_DIR / "L1_causal_field"
if str(L1_DIR) not in sys.path:
    sys.path.insert(0, str(L1_DIR))

from core.physics.causal_field import CausalField, ConnectivityBeam, InformationVoxel


# =============================================================================
# 1. Pure Scalar G_{3,0,1} / Dual-Quaternion Motor Algebra (Zero-Allocation!)
# =============================================================================

def _qmul(aw: float, ax: float, ay: float, az: float, bw: float, bx: float, by: float, bz: float) -> Tuple[float, float, float, float]:
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _qrot(qw: float, qx: float, qy: float, qz: float, vx: float, vy: float, vz: float) -> Tuple[float, float, float]:
    # Fast sandwich v' = v + 2*cross(q.xyz, cross(q.xyz, v) + qw*v)
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


class Motor4D:
    """
    Zero-allocation Dual-Quaternion + Scale Motor in Projective Geometric Algebra:
        M = (rw, rx, ry, rz, dw, dx, dy, dz, s)
    Transform of 3D point v:
        v' = s * (R v R†) + t,   where t = 2 * (D * R†).xyz
    """
    __slots__ = ("rw", "rx", "ry", "rz", "dw", "dx", "dy", "dz", "s")

    def __init__(
        self,
        rw: float = 1.0, rx: float = 0.0, ry: float = 0.0, rz: float = 0.0,
        dw: float = 0.0, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0,
        s: float = 1.0,
        normalize: bool = False,
    ) -> None:
        if normalize:
            n = math.sqrt(rw * rw + rx * rx + ry * ry + rz * rz)
            if n > 1e-12:
                inv = 1.0 / n
                rw, rx, ry, rz = rw * inv, rx * inv, ry * inv, rz * inv
            else:
                rw, rx, ry, rz = 1.0, 0.0, 0.0, 0.0
        self.rw = rw
        self.rx = rx
        self.ry = ry
        self.rz = rz
        self.dw = dw
        self.dx = dx
        self.dy = dy
        self.dz = dz
        self.s = s

    @property
    def r(self) -> np.ndarray:
        return np.array([self.rw, self.rx, self.ry, self.rz], dtype=np.float64)

    @property
    def d(self) -> np.ndarray:
        return np.array([self.dw, self.dx, self.dy, self.dz], dtype=np.float64)

    @staticmethod
    def identity() -> "Motor4D":
        return Motor4D()

    @staticmethod
    def from_axis_angle(ax: float, ay: float, az: float, angle_rad: float) -> "Motor4D":
        if abs(angle_rad) < 1e-12:
            return Motor4D()
        n = math.sqrt(ax * ax + ay * ay + az * az)
        if n < 1e-12:
            return Motor4D()
        half = 0.5 * angle_rad
        sh = math.sin(half) / n
        return Motor4D(math.cos(half), ax * sh, ay * sh, az * sh)

    @staticmethod
    def from_translation(tx: float, ty: float, tz: float) -> "Motor4D":
        return Motor4D(1.0, 0.0, 0.0, 0.0, 0.0, 0.5 * tx, 0.5 * ty, 0.5 * tz, 1.0)

    @staticmethod
    def from_euler_yxz(
        yaw: float = 0.0,
        pitch: float = 0.0,
        roll: float = 0.0,
        tx: float = 0.0, ty: float = 0.0, tz: float = 0.0,
        scale: float = 1.0,
    ) -> "Motor4D":
        cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
        cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
        cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
        # R = Ry * Rx * Rz
        w1, x1, y1, z1 = _qmul(cy, 0.0, sy, 0.0, cp, sp, 0.0, 0.0)
        rw, rx, ry, rz = _qmul(w1, x1, y1, z1, cr, 0.0, 0.0, sr)
        dw, dx, dy, dz = _qmul(0.0, 0.5 * tx, 0.5 * ty, 0.5 * tz, rw, rx, ry, rz)
        return Motor4D(rw, rx, ry, rz, dw, dx, dy, dz, scale)

    @staticmethod
    def from_screw_velocity(
        wx: float, wy: float, wz: float,
        vx: float, vy: float, vz: float,
        t: float,
    ) -> "Motor4D":
        """Closed-form 4D continuous time-evolution motor exp(t * B_screw)."""
        w_mag = math.sqrt(wx * wx + wy * wy + wz * wz)
        if w_mag < 1e-10:
            return Motor4D.from_translation(vx * t, vy * t, vz * t)
        half = 0.5 * w_mag * t
        sh = math.sin(half) / w_mag
        rw, rx, ry, rz = math.cos(half), wx * sh, wy * sh, wz * sh
        if abs(vx) < 1e-12 and abs(vy) < 1e-12 and abs(vz) < 1e-12:
            return Motor4D(rw, rx, ry, rz, 0.0, 0.0, 0.0, 0.0, 1.0)
        dw, dx, dy, dz = _qmul(0.0, 0.5 * vx * t, 0.5 * vy * t, 0.5 * vz * t, rw, rx, ry, rz)
        return Motor4D(rw, rx, ry, rz, dw, dx, dy, dz, 1.0)

    def translation_tuple(self) -> Tuple[float, float, float]:
        _, tx, ty, tz = _qmul(self.dw, self.dx, self.dy, self.dz, self.rw, -self.rx, -self.ry, -self.rz)
        return (2.0 * tx, 2.0 * ty, 2.0 * tz)

    def translation(self) -> np.ndarray:
        tx, ty, tz = self.translation_tuple()
        return np.array([tx, ty, tz], dtype=np.float64)

    def compose(self, local: "Motor4D") -> "Motor4D":
        """Single 8-float Dual-Quaternion Motor Product M_parent ⊗ M_local."""
        rw, rx, ry, rz = _qmul(self.rw, self.rx, self.ry, self.rz, local.rw, local.rx, local.ry, local.rz)
        if abs(self.s - 1.0) < 1e-9:
            a0, a1, a2, a3 = _qmul(self.rw, self.rx, self.ry, self.rz, local.dw, local.dx, local.dy, local.dz)
            b0, b1, b2, b3 = _qmul(self.dw, self.dx, self.dy, self.dz, local.rw, local.rx, local.ry, local.rz)
            return Motor4D(rw, rx, ry, rz, a0 + b0, a1 + b1, a2 + b2, a3 + b3, local.s)
        tpx, tpy, tpz = self.translation_tuple()
        tlx, tly, tlz = local.translation_tuple()
        rxv, ryv, rzv = _qrot(self.rw, self.rx, self.ry, self.rz, tlx, tly, tlz)
        tox, toy, toz = self.s * rxv + tpx, self.s * ryv + tpy, self.s * rzv + tpz
        dw, dx, dy, dz = _qmul(0.0, 0.5 * tox, 0.5 * toy, 0.5 * toz, rw, rx, ry, rz)
        return Motor4D(rw, rx, ry, rz, dw, dx, dy, dz, self.s * local.s)

    def reverse(self) -> "Motor4D":
        """Exact inverse motor M† such that M† ⊗ M = Identity."""
        riw, rix, riy, riz = self.rw, -self.rx, -self.ry, -self.rz
        inv_s = 1.0 / max(self.s, 1e-9)
        tx, ty, tz = self.translation_tuple()
        rtx, rty, rtz = _qrot(riw, rix, riy, riz, tx, ty, tz)
        dw, dx, dy, dz = _qmul(0.0, -0.5 * inv_s * rtx, -0.5 * inv_s * rty, -0.5 * inv_s * rtz, riw, rix, riy, riz)
        return Motor4D(riw, rix, riy, riz, dw, dx, dy, dz, inv_s)

    def relative_to(self, camera_motor: "Motor4D") -> "Motor4D":
        return camera_motor.reverse().compose(self)

    def to_rot_matrix(self) -> np.ndarray:
        w, x, y, z = self.rw, self.rx, self.ry, self.rz
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ], dtype=np.float32)

    def apply_points_np(self, pts: np.ndarray) -> np.ndarray:
        R = self.to_rot_matrix()
        tx, ty, tz = self.translation_tuple()
        t = np.array([tx, ty, tz], dtype=np.float32)
        return (pts.astype(np.float32) * np.float32(self.s)) @ R.T + t

    def apply_points_torch(self, pts: torch.Tensor) -> torch.Tensor:
        device = pts.device
        q_xyz = torch.tensor([self.rx, self.ry, self.rz], device=device, dtype=pts.dtype)
        vs = pts * float(self.s)
        t_cross = 2.0 * torch.cross(q_xyz.expand_as(vs), vs, dim=1)
        v_rot = vs + self.rw * t_cross + torch.cross(q_xyz.expand_as(vs), t_cross, dim=1)
        tx, ty, tz = self.translation_tuple()
        t = torch.tensor([tx, ty, tz], device=device, dtype=pts.dtype)
        return v_rot + t

    def apply_normals_torch(self, nrm: torch.Tensor) -> torch.Tensor:
        device = nrm.device
        q_xyz = torch.tensor([self.rx, self.ry, self.rz], device=device, dtype=nrm.dtype)
        t_cross = 2.0 * torch.cross(q_xyz.expand_as(nrm), nrm, dim=1)
        return nrm + self.rw * t_cross + torch.cross(q_xyz.expand_as(nrm), t_cross, dim=1)

    def to_dict(self) -> Dict[str, Any]:
        tx, ty, tz = self.translation_tuple()
        return {
            "r": [round(self.rw, 6), round(self.rx, 6), round(self.ry, 6), round(self.rz, 6)],
            "d": [round(self.dw, 6), round(self.dx, 6), round(self.dy, 6), round(self.dz, 6)],
            "s": round(self.s, 6),
            "t": [round(tx, 5), round(ty, 5), round(tz, 5)],
        }


# =============================================================================
# 2. Real 2D Material Harvester -> Immutable 3D Static Ice Assets (t=0)
# =============================================================================

@dataclass
class StaticIce3DAsset:
    asset_id: str
    kind: str  # "subject_relief" | "backdrop_relief" | "textured_sphere"
    positions: np.ndarray   # (N, 3) float32
    normals: np.ndarray     # (N, 3) float32
    colors: np.ndarray      # (N, 3) float32 in [0, 1] RGB
    indices: np.ndarray     # (M,) uint32 triangle indices
    surfel_radius: float = 0.012
    source_meta: Dict[str, Any] = field(default_factory=dict)
    cpu_mutation_count: int = 0


_DEPTH_MODEL_CACHE: Dict[str, Any] = {}


def _load_depth_anything_cuda():
    if "model" in _DEPTH_MODEL_CACHE:
        return _DEPTH_MODEL_CACHE["processor"], _DEPTH_MODEL_CACHE["model"], _DEPTH_MODEL_CACHE["device"]
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    from PIL import Image  # noqa: F401

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "depth-anything/Depth-Anything-V2-Small-hf"
    processor = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForDepthEstimation.from_pretrained(model_id, local_files_only=True).to(device).eval()
    _DEPTH_MODEL_CACHE["processor"] = processor
    _DEPTH_MODEL_CACHE["model"] = model
    _DEPTH_MODEL_CACHE["device"] = device
    return processor, model, device


def estimate_real_depth_and_normals(rgb_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    from PIL import Image

    processor, model, device = _load_depth_anything_cuda()
    h, w = rgb_u8.shape[:2]
    inputs = processor(images=Image.fromarray(rgb_u8), return_tensors="pt").to(device)
    with torch.no_grad():
        pred = model(**inputs).predicted_depth
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
        ).squeeze().detach().cpu().numpy().astype(np.float32)

    p2, p98 = np.percentile(pred, [2.0, 98.0])
    depth01 = np.clip((pred - float(p2)) / max(float(p98 - p2), 1e-5), 0.0, 1.0).astype(np.float32)
    depth_smooth = cv2.bilateralFilter(depth01, d=5, sigmaColor=0.08, sigmaSpace=3.0)

    dz_dx = cv2.Sobel(depth_smooth, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    dz_dy = cv2.Sobel(depth_smooth, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    nx = -dz_dx * 3.5
    ny = dz_dy * 3.5
    nz = np.ones_like(depth_smooth, dtype=np.float32)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    normals = np.stack([nx / norm, ny / norm, nz / norm], axis=-1).astype(np.float32)
    return depth_smooth, normals


def extract_video_frame_rgb(video_path: Path, time_sec: float, target_w: int = 640, target_h: int = 360) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video source: {video_path}")
    cap.set(cv2.CAP_PROP_POS_MSEC, float(time_sec) * 1000.0)
    ok, bgr = cap.read()
    cap.release()
    if not ok or bgr is None:
        raise RuntimeError(f"Failed to read frame at {time_sec}s from {video_path}")
    bgr = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _build_grid_mesh(
    rgb_f: np.ndarray,
    depth01: np.ndarray,
    normals: np.ndarray,
    mask: np.ndarray,
    z_scale: float,
    z_offset: float,
    x_span: float,
    y_span: float,
    depth_tear_thresh: float = 0.09,
    dome_curvature: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Lift a 2D masked region into a clean 3D triangle mesh (V, N, C, indices),
    pruning triangles across depth jumps so foreground silhouettes stay crisp.
    Optional dome_curvature gently wraps the macro backdrop into a 3D cyclorama
    so wide-angle (FOV 75-95 deg) shots stay immersed inside the world!
    """
    gh, gw = depth01.shape
    ys, xs = np.mgrid[0:gh, 0:gw]
    u = (xs.astype(np.float32) / max(gw - 1, 1) - 0.5) * 2.0
    v = (0.5 - ys.astype(np.float32) / max(gh - 1, 1)) * 2.0

    # Concave cyclorama wrap pulls peripheral wall slightly forward like a curved 3D stage
    dome_z = dome_curvature * (u * u * 0.85 + v * v * 0.35)
    z_grid = (depth01 - 0.5) * z_scale + z_offset + dome_z
    cam_dist = 2.6
    dist_from_cam = np.clip(cam_dist - z_grid, 0.6, 6.5)
    persp = dist_from_cam / cam_dist
    x_grid = u * (0.5 * x_span) * persp
    y_grid = v * (0.5 * y_span) * persp

    V_all = np.stack([x_grid, y_grid, z_grid], axis=-1).reshape(-1, 3).astype(np.float32)
    N_all = normals.reshape(-1, 3).astype(np.float32)
    C_all = rgb_f.reshape(-1, 3).astype(np.float32)
    mask_flat = mask.reshape(-1)

    active_ids = np.nonzero(mask_flat)[0]
    remap = np.full(gh * gw, -1, dtype=np.int32)
    remap[active_ids] = np.arange(len(active_ids), dtype=np.int32)

    y0 = np.arange(gh - 1)[:, None]
    x0 = np.arange(gw - 1)[None, :]
    i00 = (y0 * gw + x0).reshape(-1)
    i10 = (y0 * gw + (x0 + 1)).reshape(-1)
    i01 = ((y0 + 1) * gw + x0).reshape(-1)
    i11 = ((y0 + 1) * gw + (x0 + 1)).reshape(-1)
    d_flat = depth01.reshape(-1)

    def _valid_tris(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        ok_m = mask_flat[a] & mask_flat[b] & mask_flat[c]
        dz1 = np.abs(d_flat[a] - d_flat[b])
        dz2 = np.abs(d_flat[b] - d_flat[c])
        dz3 = np.abs(d_flat[c] - d_flat[a])
        ok_z = (dz1 < depth_tear_thresh) & (dz2 < depth_tear_thresh) & (dz3 < depth_tear_thresh)
        keep = ok_m & ok_z
        return np.stack([remap[a[keep]], remap[b[keep]], remap[c[keep]]], axis=-1).astype(np.uint32)

    t1 = _valid_tris(i00, i01, i10)
    t2 = _valid_tris(i10, i01, i11)
    tris = np.concatenate([t1, t2], axis=0).reshape(-1)
    return V_all[active_ids], N_all[active_ids], C_all[active_ids], tris


def build_real_textured_sphere_ice(
    asset_id: str,
    env_rgb_u8: np.ndarray,
    radius: float = 0.22,
    lat_segs: int = 96,
    lon_segs: int = 144,
    tint_boost: float = 1.08,
) -> StaticIce3DAsset:
    """
    High-resolution smooth 3D Static Ice Sphere whose surface reflects the
    ingested real-world 2D video environment spectrum (zero plastic/mosaic artifacts!).
    """
    eh, ew = env_rgb_u8.shape[:2]
    # Smoothly filter environment wrap slightly so reflective sphere looks gleaming & continuous
    env_smooth = cv2.GaussianBlur(env_rgb_u8, (5, 5), 1.0).astype(np.float32) / 255.0

    # Vectorized sphere generation (instant!)
    v_lin = np.linspace(0.0, 1.0, lat_segs + 1, dtype=np.float32)
    u_lin = np.linspace(0.0, 1.0, lon_segs + 1, dtype=np.float32)
    vv, uu = np.meshgrid(v_lin, u_lin, indexing="ij")
    theta = vv * math.pi
    phi = uu * (2.0 * math.pi)

    st, ct = np.sin(theta), np.cos(theta)
    sp, cp = np.sin(phi), np.cos(phi)
    nx = st * cp
    ny = ct
    nz = st * sp

    positions = np.stack([radius * nx, radius * ny, radius * nz], axis=-1).reshape(-1, 3).astype(np.float32)
    normals = np.stack([nx, ny, nz], axis=-1).reshape(-1, 3).astype(np.float32)

    ey = np.clip((vv * (eh - 1)).astype(np.int32), 0, eh - 1)
    u_seam = 1.0 - np.abs(2.0 * uu - 1.0)
    ex = np.clip((u_seam * (ew - 1)).astype(np.int32), 0, ew - 1)
    col = env_smooth[ey, ex] * tint_boost
    band = (0.91 + 0.12 * np.cos(phi * 3.0) * st)[..., None]
    colors = np.clip(col * band, 0.0, 1.0).reshape(-1, 3).astype(np.float32)

    stride = lon_segs + 1
    ii = np.arange(lat_segs, dtype=np.uint32)[:, None]
    jj = np.arange(lon_segs, dtype=np.uint32)[None, :]
    a = (ii * stride + jj).reshape(-1)
    b = ((ii + 1) * stride + jj).reshape(-1)
    c = (ii * stride + (jj + 1)).reshape(-1)
    d = ((ii + 1) * stride + (jj + 1)).reshape(-1)
    indices = np.stack([a, b, c, c, b, d], axis=-1).reshape(-1).astype(np.uint32)

    return StaticIce3DAsset(
        asset_id=asset_id,
        kind="textured_sphere",
        positions=positions,
        normals=normals,
        colors=colors,
        indices=indices,
        surfel_radius=radius * 0.065,
        source_meta={"radius": radius, "lat_segs": lat_segs, "lon_segs": lon_segs, "texture_source": "ingested_real_video"},
    )


def crystallize_2d_video_to_3d_ice(
    video_path: Path,
    time_sec: float = 5.0,
    scene_name: str = "inzoi_ue5",
    mesh_w: int = 360,
    mesh_h: int = 202,
    crop_ui_margins: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
) -> Dict[str, Any]:
    """
    Ingest a real 2D video frame ONCE as material -> CUDA depth/normals ->
    crystallize into separate 3D Static Ice assets:
      1. subject_3d: foreground lifted 3D hero figure/focal relief
      2. backdrop_3d: wide curved 3D studio cyclorama backdrop (inpainted cleanly behind subject)
      3. orbital_sphere: smooth real-environment-textured 3D sphere
      4. satellite_sphere: smooth real-environment-textured child satellite sphere
    """
    rgb_full = extract_video_frame_rgb(video_path, time_sec, target_w=720, target_h=405)
    h0, w0 = rgb_full.shape[:2]
    top_f, bot_f, left_f, right_f = crop_ui_margins
    y1, y2 = int(h0 * top_f), int(h0 * (1.0 - bot_f))
    x1, x2 = int(w0 * left_f), int(w0 * (1.0 - right_f))
    rgb_cropped = cv2.resize(rgb_full[y1:y2, x1:x2], (640, 360), interpolation=cv2.INTER_AREA)

    depth_hi, normals_hi = estimate_real_depth_and_normals(rgb_cropped)

    rgb_grid = cv2.resize(rgb_cropped, (mesh_w, mesh_h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    depth_grid = cv2.resize(depth_hi, (mesh_w, mesh_h), interpolation=cv2.INTER_AREA)
    nrm_grid = cv2.resize(normals_hi, (mesh_w, mesh_h), interpolation=cv2.INTER_AREA)
    nrm_grid /= (np.linalg.norm(nrm_grid, axis=-1, keepdims=True) + 1e-6)

    # Foreground subject separation via continuous depth potential (include full torso/shoulders/headphones!)
    ys, xs = np.mgrid[0:mesh_h, 0:mesh_w]
    cx_w = np.exp(-(((xs / mesh_w - 0.50) / 0.42) ** 2 + ((ys / mesh_h - 0.55) / 0.56) ** 2))
    depth_score = depth_grid * (0.76 + 0.24 * cx_w)
    fg_thresh = float(np.percentile(depth_score, 52.0))
    fg_mask = (depth_score >= fg_thresh) & (depth_grid >= float(np.percentile(depth_grid, 38.0)))
    fg_u8 = (fg_mask.astype(np.uint8) * 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, kernel)
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    fg_mask = fg_u8 > 127

    # Cleanly remove foreground + halo from backdrop via generous dilation + smooth wall inpaint
    dilated_fg = cv2.dilate(fg_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27)))
    bg_rgb_u8 = cv2.inpaint((rgb_grid * 255.0).astype(np.uint8), dilated_fg, 12, cv2.INPAINT_TELEA)
    # Soften inpainted fill gently so no residual edge halo appears behind subject
    bg_blur = cv2.GaussianBlur(bg_rgb_u8, (15, 15), 4.0)
    alpha_inpaint = cv2.GaussianBlur((dilated_fg > 127).astype(np.float32), (15, 15), 3.0)[..., None]
    bg_rgb_f = (bg_rgb_u8.astype(np.float32) * (1.0 - alpha_inpaint) + bg_blur.astype(np.float32) * alpha_inpaint) / 255.0
    bg_depth = depth_grid.copy()
    bg_median = float(np.median(depth_grid[~fg_mask])) if np.any(~fg_mask) else 0.22
    bg_depth[dilated_fg > 127] = bg_median * 0.85
    bg_depth = cv2.GaussianBlur(bg_depth, (9, 9), 2.0)
    bg_nrm = nrm_grid.copy()
    bg_nrm[dilated_fg > 127] = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    # 1. Foreground 3D Subject Static Ice (centered on its 3D centroid)
    V_fg, N_fg, C_fg, T_fg = _build_grid_mesh(
        rgb_grid, depth_grid, nrm_grid, fg_mask,
        z_scale=0.90, z_offset=0.22, x_span=2.85, y_span=1.60, depth_tear_thresh=0.11, dome_curvature=0.0
    )
    fg_centroid = V_fg.mean(axis=0).astype(np.float32) if len(V_fg) > 0 else np.zeros(3, dtype=np.float32)
    V_fg_local = V_fg - fg_centroid

    # 2. Matched Curved 3D Cyclorama Backdrop Static Ice (clean 1:1 perspective proportion!)
    V_bg, N_bg, C_bg, T_bg = _build_grid_mesh(
        bg_rgb_f, bg_depth, bg_nrm, np.ones((mesh_h, mesh_w), dtype=bool),
        z_scale=0.40, z_offset=-0.55, x_span=3.65, y_span=2.05, depth_tear_thresh=0.22, dome_curvature=0.35
    )

    subject_ice = StaticIce3DAsset(
        asset_id=f"{scene_name}_subject",
        kind="subject_relief",
        positions=V_fg_local,
        normals=N_fg,
        colors=C_fg,
        indices=T_fg,
        surfel_radius=0.015,
        source_meta={
            "video": str(video_path.name),
            "time_sec": time_sec,
            "centroid_world": [round(float(x), 4) for x in fg_centroid],
            "vertices": int(len(V_fg_local)),
            "triangles": int(len(T_fg) // 3),
        },
    )

    backdrop_ice = StaticIce3DAsset(
        asset_id=f"{scene_name}_backdrop",
        kind="backdrop_relief",
        positions=V_bg,
        normals=N_bg,
        colors=C_bg,
        indices=T_bg,
        surfel_radius=0.021,
        source_meta={
            "video": str(video_path.name),
            "time_sec": time_sec,
            "vertices": int(len(V_bg)),
            "triangles": int(len(T_bg) // 3),
        },
    )

    orb_ice = build_real_textured_sphere_ice(
        asset_id=f"{scene_name}_orbital_sphere",
        env_rgb_u8=rgb_cropped,
        radius=0.21,
        lat_segs=92,
        lon_segs=136,
        tint_boost=1.10,
    )
    sat_ice = build_real_textured_sphere_ice(
        asset_id=f"{scene_name}_satellite_sphere",
        env_rgb_u8=cv2.flip(rgb_cropped, 1),
        radius=0.085,
        lat_segs=56,
        lon_segs=84,
        tint_boost=1.20,
    )

    return {
        "scene_name": scene_name,
        "source_rgb": rgb_cropped,
        "depth_map": depth_hi,
        "fg_centroid": fg_centroid,
        "assets": {
            "backdrop_3d": backdrop_ice,
            "subject_3d": subject_ice,
            "orbital_sphere": orb_ice,
            "satellite_sphere": sat_ice,
        },
    }


# =============================================================================
# 3. 4D Rotor World Hierarchy + CausalField Integration + Optimization Proof
# =============================================================================

@dataclass
class RotorNode4D:
    node_id: str
    parent_id: Optional[str]
    asset_key: Optional[str]
    base_motor: Motor4D = field(default_factory=Motor4D.identity)
    local_motor: Motor4D = field(default_factory=Motor4D.identity)
    world_motor: Motor4D = field(default_factory=Motor4D.identity)
    spin_omega: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    orbit_radius: float = 0.0
    orbit_freq: float = 0.0
    orbit_phase: float = 0.0
    orbit_inclination: float = 0.0
    bob_amp: float = 0.0
    bob_freq: float = 0.0
    sway_yaw_amp: float = 0.0
    sway_freq: float = 0.0


class RotorWorld4D:
    """
    Primary 3D/4D World Substrate.
    - All geometry lives once as immutable StaticIce3DAsset (t=0).
    - Every frame state at continuous time t is computed purely via scalar Motor4D products:
        M_world(node, t) = M_world(parent, t) ⊗ M_local(node, t)
        M_view(node, t)  = M_cam(t)† ⊗ M_world(node, t)
    - Synchronized live with CausalField (InformationVoxels + ConnectivityBeams).
    """

    def __init__(self, scene_pack: Dict[str, Any]) -> None:
        self.scene_name: str = scene_pack["scene_name"]
        self.assets: Dict[str, StaticIce3DAsset] = scene_pack["assets"]
        self.fg_centroid: np.ndarray = scene_pack["fg_centroid"]
        self.nodes: Dict[str, RotorNode4D] = {}
        self.order: List[str] = []
        self.motor_ops_last_step: int = 0

        self.add_node(RotorNode4D(node_id="macro_world", parent_id=None, asset_key=None))
        self.add_node(RotorNode4D(
            node_id="backdrop_3d",
            parent_id="macro_world",
            asset_key="backdrop_3d",
            base_motor=Motor4D.identity(),
        ))
        self.add_node(RotorNode4D(
            node_id="subject_3d",
            parent_id="macro_world",
            asset_key="subject_3d",
            base_motor=Motor4D.from_translation(
                float(self.fg_centroid[0]), float(self.fg_centroid[1]), float(self.fg_centroid[2])
            ),
            sway_yaw_amp=0.14,
            sway_freq=1.05,
            bob_amp=0.015,
            bob_freq=1.6,
        ))
        self.add_node(RotorNode4D(
            node_id="orbital_sphere",
            parent_id="subject_3d",
            asset_key="orbital_sphere",
            base_motor=Motor4D.identity(),
            spin_omega=(0.35, 1.85, 0.20),
            orbit_radius=0.86,
            orbit_freq=1.35,
            orbit_phase=0.45,
            orbit_inclination=0.22,
            bob_amp=0.075,
            bob_freq=2.1,
        ))
        self.add_node(RotorNode4D(
            node_id="satellite_sphere",
            parent_id="orbital_sphere",
            asset_key="satellite_sphere",
            base_motor=Motor4D.identity(),
            spin_omega=(0.8, -2.6, 0.4),
            orbit_radius=0.36,
            orbit_freq=3.2,
            orbit_phase=1.2,
            orbit_inclination=-0.45,
            bob_amp=0.035,
            bob_freq=3.2,
        ))

        self.camera_motor: Motor4D = Motor4D.from_translation(0.0, 0.0, 2.55)
        self.camera_fov_deg: float = 45.0
        self.z_near: float = 0.15
        self.z_far: float = 12.0

        self.causal_field = CausalField()
        self._init_causal_field()
        self.evaluate_at_time(0.0, sync_causal=True)

    def add_node(self, node: RotorNode4D) -> None:
        self.nodes[node.node_id] = node
        self.order.append(node.node_id)

    def _init_causal_field(self) -> None:
        for idx, nid in enumerate(self.order):
            n = self.nodes[nid]
            t = n.base_motor.translation()
            mass = 3.0 if nid == "macro_world" else (2.0 if nid == "subject_3d" else 1.2)
            self.causal_field.add_voxel(InformationVoxel(
                id=nid,
                content=f"4D RotorNode ({nid})",
                tensor=np.array([float(idx), mass, n.orbit_radius, n.orbit_freq], dtype=np.float32),
                mass=mass,
                position=t.astype(np.float32),
                quaternion_q=n.base_motor.r.astype(np.float32),
            ))
        self.causal_field.add_voxel(InformationVoxel(
            id="camera_rotor",
            content="Camera Cross-Section & FOV Rotor",
            tensor=np.array([9.0, 1.0, self.camera_fov_deg, 1.0], dtype=np.float32),
            mass=1.0,
            position=self.camera_motor.translation().astype(np.float32),
            quaternion_q=self.camera_motor.r.astype(np.float32),
        ))
        for nid in self.order:
            n = self.nodes[nid]
            if n.parent_id is not None:
                self.causal_field.beams.append(ConnectivityBeam(
                    source_id=n.parent_id,
                    target_id=nid,
                    strength=1.0,
                    rest_length=max(n.orbit_radius, 0.25),
                    frequency=max(n.orbit_freq, 0.5),
                ))
        self.causal_field.beams.append(ConnectivityBeam(
            source_id="camera_rotor",
            target_id="subject_3d",
            strength=0.95,
            rest_length=2.55,
            frequency=1.0,
        ))

    def set_camera_orbit(
        self,
        yaw_deg: float = 0.0,
        pitch_deg: float = 0.0,
        roll_deg: float = 0.0,
        distance: float = 2.55,
        fov_deg: float = 45.0,
        target: Tuple[float, float, float] = (0.0, 0.0, 0.05),
    ) -> Motor4D:
        m_target = Motor4D.from_translation(target[0], target[1], target[2])
        m_rot = Motor4D.from_euler_yxz(
            yaw=math.radians(yaw_deg), pitch=math.radians(pitch_deg), roll=math.radians(roll_deg)
        )
        m_dist = Motor4D.from_translation(0.0, 0.0, distance)
        self.camera_motor = m_target.compose(m_rot).compose(m_dist)
        self.camera_fov_deg = max(18.0, min(115.0, float(fov_deg)))
        return self.camera_motor

    def evaluate_at_time(self, t: float, sync_causal: bool = False) -> Dict[str, Motor4D]:
        """
        O(1) pure scalar Motor-Rotor hierarchy evaluation (0 CPU vertices touched!).
        """
        ops = 0
        for nid in self.order:
            n = self.nodes[nid]
            ox = oy = oz = 0.0
            if n.orbit_radius > 1e-6:
                ang = n.orbit_phase + n.orbit_freq * t
                ca, sa = math.cos(ang), math.sin(ang)
                ox = n.orbit_radius * ca
                oz = n.orbit_radius * sa
                oy = n.orbit_radius * sa * math.sin(n.orbit_inclination)
            if n.bob_amp > 1e-6:
                oy += n.bob_amp * math.sin(n.bob_freq * t)

            m_loc = n.base_motor
            if ox != 0.0 or oy != 0.0 or oz != 0.0:
                m_loc = m_loc.compose(Motor4D.from_translation(ox, oy, oz))
                ops += 1
            if n.sway_yaw_amp > 1e-6:
                m_loc = m_loc.compose(Motor4D.from_axis_angle(0.0, 1.0, 0.0, n.sway_yaw_amp * math.sin(n.sway_freq * t)))
                ops += 1
            wx, wy, wz = n.spin_omega
            if wx != 0.0 or wy != 0.0 or wz != 0.0:
                m_loc = m_loc.compose(Motor4D.from_screw_velocity(wx, wy, wz, 0.0, 0.0, 0.0, t))
                ops += 1
            n.local_motor = m_loc

            if n.parent_id is None:
                n.world_motor = m_loc
            else:
                n.world_motor = self.nodes[n.parent_id].world_motor.compose(m_loc)
                ops += 1

        cam_inv = self.camera_motor.reverse()
        ops += 1
        view_motors: Dict[str, Motor4D] = {}
        for nid in self.order:
            n = self.nodes[nid]
            if n.asset_key is not None:
                view_motors[nid] = cam_inv.compose(n.world_motor)
                ops += 1

        if sync_causal:
            for nid in self.order:
                n = self.nodes[nid]
                if nid in self.causal_field.voxels:
                    vox = self.causal_field.voxels[nid]
                    tx, ty, tz = n.world_motor.translation_tuple()
                    vox.position[0], vox.position[1], vox.position[2] = tx, ty, tz
                    vox.quaternion_q[0] = n.world_motor.rw
                    vox.quaternion_q[1] = n.world_motor.rx
                    vox.quaternion_q[2] = n.world_motor.ry
                    vox.quaternion_q[3] = n.world_motor.rz
                    vox.phase_angle = float((n.orbit_freq * t) % (2.0 * math.pi))
            if "camera_rotor" in self.causal_field.voxels:
                cv = self.causal_field.voxels["camera_rotor"]
                cx, cy, cz = self.camera_motor.translation_tuple()
                cv.position[0], cv.position[1], cv.position[2] = cx, cy, cz
                cv.tensor[2] = float(self.camera_fov_deg)

        self.motor_ops_last_step = ops
        return view_motors

    def benchmark_rotor_vs_naive(self, n_frames: int = 120) -> Dict[str, Any]:
        total_vertices = sum(len(a.positions) for a in self.assets.values())
        total_triangles = sum(len(a.indices) // 3 for a in self.assets.values())

        # (B) Pure Scalar Motor-Rotor Composition (0 vertices touched!)
        t0 = time.perf_counter()
        last_view: Dict[str, Motor4D] = {}
        for i in range(n_frames):
            t_val = i * (1.0 / 24.0)
            self.set_camera_orbit(yaw_deg=18.0 * math.sin(t_val), pitch_deg=-5.0, fov_deg=45.0 + 20.0 * math.sin(t_val))
            last_view = self.evaluate_at_time(t_val, sync_causal=False)
        t1 = time.perf_counter()
        rotor_ms_per_frame = ((t1 - t0) * 1000.0) / n_frames

        # (A) Naive Brute-Force CPU per-vertex hierarchical transform
        t2 = time.perf_counter()
        naive_final: Dict[str, np.ndarray] = {}
        for i in range(n_frames):
            t_val = i * (1.0 / 24.0)
            self.set_camera_orbit(yaw_deg=18.0 * math.sin(t_val), pitch_deg=-5.0, fov_deg=45.0 + 20.0 * math.sin(t_val))
            self.evaluate_at_time(t_val, sync_causal=False)
            cam_inv = self.camera_motor.reverse()
            for nid in self.order:
                n = self.nodes[nid]
                if n.asset_key is None:
                    continue
                pts = self.assets[n.asset_key].positions
                chain: List[Motor4D] = []
                cur: Optional[RotorNode4D] = n
                while cur is not None:
                    chain.append(cur.local_motor)
                    cur = self.nodes[cur.parent_id] if cur.parent_id else None
                v_cur = pts
                for m in chain:
                    v_cur = m.apply_points_np(v_cur)
                v_cur = cam_inv.apply_points_np(v_cur)
                if i == n_frames - 1:
                    naive_final[nid] = v_cur
        t3 = time.perf_counter()
        naive_ms_per_frame = ((t3 - t2) * 1000.0) / n_frames

        # Sync final state into CausalField
        self.evaluate_at_time((n_frames - 1) * (1.0 / 24.0), sync_causal=True)

        # Verify exact geometric equivalence
        max_err = 0.0
        for nid, v_naive in naive_final.items():
            v_rotor = last_view[nid].apply_points_np(self.assets[self.nodes[nid].asset_key].positions)
            err = float(np.max(np.abs(v_naive - v_rotor)))
            if err > max_err:
                max_err = err

        total_cpu_mutations = sum(a.cpu_mutation_count for a in self.assets.values())
        return {
            "total_static_ice_vertices": int(total_vertices),
            "total_static_ice_triangles": int(total_triangles),
            "static_ice_cpu_mutations": int(total_cpu_mutations),
            "motor_ops_per_frame": int(self.motor_ops_last_step),
            "rotor_composition_ms_per_frame": round(rotor_ms_per_frame, 4),
            "naive_cpu_vertex_ms_per_frame": round(naive_ms_per_frame, 4),
            "cpu_state_speedup_x": round(naive_ms_per_frame / max(rotor_ms_per_frame, 1e-6), 1),
            "geometric_equivalence_max_err": float(f"{max_err:.2e}"),
        }


# =============================================================================
# 4. CUDA Camera Cross-Section & Wide-Angle FOV Slicer (Rotor-Frame Capture)
# =============================================================================

class CameraRotorSlicerCUDA:
    def __init__(self, world: RotorWorld4D, out_w: int = 640, out_h: int = 360) -> None:
        self.world = world
        self.out_w = int(out_w)
        self.out_h = int(out_h)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.gpu_ice: Dict[str, Dict[str, Any]] = {}
        for key, asset in world.assets.items():
            self.gpu_ice[key] = {
                "pos": torch.from_numpy(asset.positions).to(self.device, dtype=torch.float32),
                "nrm": torch.from_numpy(asset.normals).to(self.device, dtype=torch.float32),
                "col": torch.from_numpy(asset.colors).to(self.device, dtype=torch.float32),
                "surfel_r": float(asset.surfel_radius),
            }

    @torch.no_grad()
    def capture_rotor_frame(
        self,
        t: float,
        yaw_deg: float,
        pitch_deg: float,
        roll_deg: float,
        distance: float,
        fov_deg: float,
        sun_dir_world: Tuple[float, float, float] = (0.55, 0.50, 0.67),
        draw_orbit_arc: bool = True,
    ) -> np.ndarray:
        self.world.set_camera_orbit(
            yaw_deg=yaw_deg, pitch_deg=pitch_deg, roll_deg=roll_deg,
            distance=distance, fov_deg=fov_deg
        )
        view_motors = self.world.evaluate_at_time(t, sync_causal=False)

        W, H = self.out_w, self.out_h
        focal = (0.5 * H) / math.tan(math.radians(self.world.camera_fov_deg) * 0.5)
        cx, cy = 0.5 * W, 0.5 * H

        sw = math.sqrt(sun_dir_world[0]**2 + sun_dir_world[1]**2 + sun_dir_world[2]**2) + 1e-9
        svx, svy, svz = _qrot(
            self.world.camera_motor.rw, -self.world.camera_motor.rx, -self.world.camera_motor.ry, -self.world.camera_motor.rz,
            sun_dir_world[0] / sw, sun_dir_world[1] / sw, sun_dir_world[2] / sw,
        )
        sun_t = torch.tensor([svx, svy, svz], device=self.device, dtype=torch.float32)

        all_u: List[torch.Tensor] = []
        all_v: List[torch.Tensor] = []
        all_z: List[torch.Tensor] = []
        all_rgb: List[torch.Tensor] = []
        all_rad: List[torch.Tensor] = []

        for nid, m_view in view_motors.items():
            akey = self.world.nodes[nid].asset_key
            if akey is None:
                continue
            ice = self.gpu_ice[akey]
            p_v = m_view.apply_points_torch(ice["pos"])
            n_v = m_view.apply_normals_torch(ice["nrm"])
            n_v = n_v / (torch.linalg.norm(n_v, dim=1, keepdim=True) + 1e-6)

            z_cam = -p_v[:, 2]
            valid = (z_cam > self.world.z_near) & (z_cam < self.world.z_far)
            if not torch.any(valid):
                continue

            p_v, n_v, col, z_cam = p_v[valid], n_v[valid], ice["col"][valid], z_cam[valid]
            u = cx + focal * (p_v[:, 0] / z_cam)
            v = cy - focal * (p_v[:, 1] / z_cam)
            in_view = (u >= -4) & (u < W + 4) & (v >= -4) & (v < H + 4)
            if not torch.any(in_view):
                continue

            u, v, z_cam, n_v, col = u[in_view], v[in_view], z_cam[in_view], n_v[in_view], col[in_view]
            ndotl = torch.clamp((n_v * sun_t).sum(dim=1, keepdim=True), -0.25, 1.0)
            if "sphere" in nid:
                half_v = sun_t + torch.tensor([0.0, 0.0, 1.0], device=self.device, dtype=torch.float32)
                half_v = half_v / (torch.linalg.norm(half_v) + 1e-6)
                spec = torch.pow(torch.clamp((n_v * half_v).sum(dim=1, keepdim=True), 0.0, 1.0), 32.0) * 0.45
                rim = torch.pow(1.0 - torch.clamp(n_v[:, 2:3], 0.0, 1.0), 2.5) * 0.22
                shade = 0.44 + 0.66 * torch.clamp(ndotl, 0.0, 1.0)
                lit = torch.clamp(col * shade + spec + torch.tensor([0.25, 0.72, 1.0], device=self.device) * rim, 0.0, 1.0)
            else:
                shade = 0.80 + 0.28 * ndotl
                lit = torch.clamp(col * shade, 0.0, 1.0)

            rad_px = torch.clamp((focal * ice["surfel_r"]) / z_cam, 1.1, 3.4)
            all_u.append(u)
            all_v.append(v)
            all_z.append(z_cam)
            all_rgb.append(lit)
            all_rad.append(rad_px)

        if draw_orbit_arc:
            ts = np.linspace(max(0.0, t - 2.6), t, 160)
            orb = self.world.nodes["orbital_sphere"]
            subj_t = self.world.nodes["subject_3d"].world_motor.translation()
            pts_arc, cols_arc = [], []
            for idx_t, tv in enumerate(ts):
                ang = orb.orbit_phase + orb.orbit_freq * float(tv)
                ox = orb.orbit_radius * math.cos(ang)
                oz = orb.orbit_radius * math.sin(ang)
                oy = orb.orbit_radius * math.sin(ang) * math.sin(orb.orbit_inclination) + orb.bob_amp * math.sin(orb.bob_freq * float(tv))
                pts_arc.append(subj_t + np.array([ox, oy, oz], dtype=np.float64))
                fade = idx_t / max(len(ts) - 1, 1)
                cols_arc.append([0.28 + 0.45 * fade, 0.85 * fade + 0.15, 1.0])
            p_arc_w = torch.tensor(np.asarray(pts_arc, dtype=np.float32), device=self.device)
            p_arc_v = self.world.camera_motor.reverse().apply_points_torch(p_arc_w)
            z_a = -p_arc_v[:, 2]
            ok_a = (z_a > self.world.z_near) & (z_a < self.world.z_far)
            if torch.any(ok_a):
                p_arc_v, z_a = p_arc_v[ok_a], z_a[ok_a]
                c_arc = torch.tensor(np.asarray(cols_arc, dtype=np.float32), device=self.device)[ok_a]
                all_u.append(cx + focal * (p_arc_v[:, 0] / z_a))
                all_v.append(cy - focal * (p_arc_v[:, 1] / z_a))
                all_z.append(z_a)
                all_rgb.append(c_arc)
                all_rad.append(torch.full_like(z_a, 1.5))

        if not all_u:
            return np.zeros((H, W, 3), dtype=np.uint8)

        u_cat = torch.cat(all_u, dim=0)
        v_cat = torch.cat(all_v, dim=0)
        z_cat = torch.cat(all_z, dim=0)
        rgb_cat = torch.cat(all_rgb, dim=0)
        rad_cat = torch.cat(all_rad, dim=0)

        n_pts = int(u_cat.shape[0])
        z_int = torch.clamp((z_cat * 40000.0).to(torch.int64), 1, (1 << 36) - 1)
        idx_arr = torch.arange(n_pts, device=self.device, dtype=torch.int64)
        keys = (z_int << 24) | idx_arr

        INF_KEY = (1 << 61) - 1
        zbuf = torch.full((H * W,), INF_KEY, device=self.device, dtype=torch.int64)
        ui = torch.round(u_cat).to(torch.int64)
        vi = torch.round(v_cat).to(torch.int64)

        offsets = [
            (0, 0, 0.0),
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.35), (1, -1, 1.35), (-1, 1, 1.35), (1, 1, 1.35),
            (-2, 0, 1.85), (2, 0, 1.85), (0, -2, 1.85), (0, 2, 1.85),
            (-2, -1, 2.15), (2, -1, 2.15), (-2, 1, 2.15), (2, 1, 2.15),
            (-1, -2, 2.15), (1, -2, 2.15), (-1, 2, 2.15), (1, 2, 2.15),
            (-2, -2, 2.65), (2, -2, 2.65), (-2, 2, 2.65), (2, 2, 2.65),
        ]
        for dx, dy, r_req in offsets:
            if r_req > 0.0:
                m = rad_cat >= r_req
                if not torch.any(m):
                    continue
                ux, vy, k_sub = ui[m] + dx, vi[m] + dy, keys[m]
            else:
                ux, vy, k_sub = ui, vi, keys
            ok = (ux >= 0) & (ux < W) & (vy >= 0) & (vy < H)
            if not torch.any(ok):
                continue
            pix = vy[ok] * W + ux[ok]
            zbuf.scatter_reduce_(0, pix, k_sub[ok], reduce="amin", include_self=True)

        yy = torch.linspace(0.0, 1.0, H, device=self.device).unsqueeze(1).expand(H, W)
        bg = torch.stack([
            0.03 + 0.04 * (1.0 - yy),
            0.04 + 0.06 * (1.0 - yy),
            0.08 + 0.11 * (1.0 - yy),
        ], dim=-1).reshape(-1, 3)

        hit = zbuf < INF_KEY
        win_idx = (zbuf[hit] & ((1 << 24) - 1)).to(torch.long)
        bg[hit] = rgb_cat[win_idx]
        return (torch.clamp(bg.reshape(H, W, 3), 0.0, 1.0) * 255.0).to(torch.uint8).cpu().numpy()


# =============================================================================
# 5. Binary Static Ice Exporter for Live WebGL2 GPU Motor Viewport
# =============================================================================

def export_static_ice_for_webgl(world: RotorWorld4D, out_dir: Path, prefix: str) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / f"{prefix}_static_ice.bin"
    manifest: Dict[str, Any] = {
        "scene_name": world.scene_name,
        "bin_file": bin_path.name,
        "assets": {},
        "nodes": [],
    }
    offset = 0
    with open(bin_path, "wb") as f:
        for key, asset in world.assets.items():
            v_interleaved = np.concatenate([asset.positions, asset.normals, asset.colors], axis=1).astype(np.float32)
            v_bytes = v_interleaved.tobytes()
            i_bytes = asset.indices.astype(np.uint32).tobytes()

            v_off = offset
            f.write(v_bytes)
            offset += len(v_bytes)

            i_off = offset
            f.write(i_bytes)
            offset += len(i_bytes)

            manifest["assets"][key] = {
                "kind": asset.kind,
                "vertex_count": int(len(asset.positions)),
                "index_count": int(len(asset.indices)),
                "vertex_byte_offset": v_off,
                "vertex_byte_length": len(v_bytes),
                "index_byte_offset": i_off,
                "index_byte_length": len(i_bytes),
                "source_meta": asset.source_meta,
            }

    for nid in world.order:
        n = world.nodes[nid]
        manifest["nodes"].append({
            "node_id": n.node_id,
            "parent_id": n.parent_id,
            "asset_key": n.asset_key,
            "base_motor": n.base_motor.to_dict(),
            "spin_omega": list(n.spin_omega),
            "orbit_radius": n.orbit_radius,
            "orbit_freq": n.orbit_freq,
            "orbit_phase": n.orbit_phase,
            "orbit_inclination": n.orbit_inclination,
            "bob_amp": n.bob_amp,
            "bob_freq": n.bob_freq,
            "sway_yaw_amp": n.sway_yaw_amp,
            "sway_freq": n.sway_freq,
        })

    manifest_path = out_dir / f"{prefix}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "bin_path": str(bin_path),
        "bin_size_mb": round(offset / (1024 * 1024), 2),
        "manifest_path": str(manifest_path),
    }


# =============================================================================
# 6. Full End-to-End Proof Runner (Visual Sheet + Cinematic MP4 + WebGL Pack)
# =============================================================================

def _annotate_panel(img_rgb: np.ndarray, title: str, subtitle: str) -> np.ndarray:
    out = img_rgb.copy()
    w = out.shape[1]
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, 46), (8, 12, 22), -1)
    cv2.addWeighted(overlay, 0.72, out, 0.28, 0.0, out)
    cv2.putText(out, title, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (88, 232, 255), 1, cv2.LINE_AA)
    cv2.putText(out, subtitle, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (215, 228, 248), 1, cv2.LINE_AA)
    return out


def run_rotor_world_4d_pipeline(out_dir: Optional[Path] = None) -> Dict[str, Any]:
    out_dir = out_dir or (ROOT_DIR / "data" / "open_sandbox" / "rotor_world_4d")
    out_dir.mkdir(parents=True, exist_ok=True)

    inzoi_vid = ROOT_DIR / "data" / "open_sandbox" / "youtube_multimodal" / "game_custom" / "inzoi_studio_36s.mp4"
    nature_vid = ROOT_DIR / "data" / "open_sandbox" / "youtube_multimodal" / "nature_env" / "forest_river_clip.mp4"

    t_start = time.perf_counter()

    # Strip BOTH left & right studio UI sidebars + bottom bar -> pure 3D character + room!
    inzoi_pack = crystallize_2d_video_to_3d_ice(
        inzoi_vid, time_sec=5.0, scene_name="inzoi_ue5", mesh_w=360, mesh_h=202,
        crop_ui_margins=(0.06, 0.14, 0.28, 0.24),
    )
    nature_pack = crystallize_2d_video_to_3d_ice(
        nature_vid, time_sec=2.0, scene_name="forest_river", mesh_w=360, mesh_h=202,
        crop_ui_margins=(0.0, 0.0, 0.0, 0.0),
    )

    world_inzoi = RotorWorld4D(inzoi_pack)
    world_nature = RotorWorld4D(nature_pack)

    bench = world_inzoi.benchmark_rotor_vs_naive(n_frames=120)

    exp_inzoi = export_static_ice_for_webgl(world_inzoi, out_dir, "inzoi_ue5")
    exp_nature = export_static_ice_for_webgl(world_nature, out_dir, "forest_river")

    slicer_inzoi = CameraRotorSlicerCUDA(world_inzoi, out_w=640, out_h=360)
    slicer_nature = CameraRotorSlicerCUDA(world_nature, out_w=640, out_h=360)

    p1 = slicer_inzoi.capture_rotor_frame(t=0.0, yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, distance=2.45, fov_deg=45.0, draw_orbit_arc=False)
    p1 = _annotate_panel(
        p1,
        "1. [inZOI 3D Ice] t=0.0s | Cam Yaw 0 deg | FOV 45 deg (Standard)",
        "UI stripped -> pure 3D Subject + Curved Room Cyclorama + Smooth Real-Textured 3D Spheres",
    )

    p2 = slicer_inzoi.capture_rotor_frame(t=1.2, yaw_deg=22.0, pitch_deg=-7.0, roll_deg=-2.5, distance=2.25, fov_deg=74.0, draw_orbit_arc=True)
    p2 = _annotate_panel(
        p2,
        "2. [Wide-Angle Rotor Slice] t=1.2s | Yaw +22 deg | FOV 74 deg",
        "M_view = M_cam_dag * M_world | Sphere orbits in front with true 3D Z-occlusion & 4D path",
    )

    p3 = slicer_inzoi.capture_rotor_frame(t=2.6, yaw_deg=-18.0, pitch_deg=5.0, roll_deg=2.0, distance=2.70, fov_deg=31.0, draw_orbit_arc=True)
    p3 = _annotate_panel(
        p3,
        "3. [Telephoto Cross-Section] t=2.6s | Yaw -18 deg | FOV 31 deg",
        "Tight telephoto lens + parent->child satellite rotor orbit | 3D normal sunlight shift",
    )

    p4 = slicer_inzoi.capture_rotor_frame(t=4.1, yaw_deg=-24.0, pitch_deg=-11.0, roll_deg=4.0, distance=1.88, fov_deg=88.0, draw_orbit_arc=True)
    p4 = _annotate_panel(
        p4,
        "4. [Ultra-Wide Low-Angle Cut] t=4.1s | Yaw -24 deg | FOV 88 deg",
        "Dramatic wide-angle perspective from SAME untouched Static Ice via 8-float Motor product",
    )

    p5 = slicer_nature.capture_rotor_frame(t=0.5, yaw_deg=16.0, pitch_deg=-9.0, roll_deg=0.0, distance=2.35, fov_deg=64.0, draw_orbit_arc=True)
    p5 = _annotate_panel(
        p5,
        "5. [Nature Forest-River 3D World] t=0.5s | Yaw +16 deg | FOV 64 deg",
        "Same 4D Motor Engine on real nature footage | Curved 3D valley + gleaming real-textured spheres",
    )

    p6 = slicer_nature.capture_rotor_frame(t=2.8, yaw_deg=-20.0, pitch_deg=-12.0, roll_deg=3.0, distance=1.95, fov_deg=84.0, draw_orbit_arc=True)
    p6 = _annotate_panel(
        p6,
        "6. [Nature Ultra-Wide Flythrough] t=2.8s | Yaw -20 deg | FOV 84 deg",
        f"Scalar Motor state: {bench['rotor_composition_ms_per_frame']}ms vs Naive CPU: {bench['naive_cpu_vertex_ms_per_frame']}ms ({bench['cpu_state_speedup_x']}x faster!)",
    )

    grid = np.vstack([
        np.hstack([p1, p2]),
        np.hstack([p3, p4]),
        np.hstack([p5, p6]),
    ])
    header = np.zeros((58, grid.shape[1], 3), dtype=np.uint8)
    header[:, :] = (10, 15, 28)
    cv2.putText(
        header,
        "ELYSIA 4D MOTOR-ROTOR WORLD  |  2D Video = Material -> 3D Static Ice  |  Camera Cross-Section & Wide-Angle FOV Capture",
        (16, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (110, 238, 255), 2, cv2.LINE_AA
    )
    cv2.putText(
        header,
        f"Static Ice: {bench['total_static_ice_vertices']:,} verts ({bench['static_ice_cpu_mutations']} CPU mutations)  |  "
        f"Motor Composition: {bench['rotor_composition_ms_per_frame']}ms/f vs Naive CPU: {bench['naive_cpu_vertex_ms_per_frame']}ms/f ({bench['cpu_state_speedup_x']}x speedup, max_err={bench['geometric_equivalence_max_err']})  |  "
        f"CausalField: {len(world_inzoi.causal_field.voxels)} Voxels, {len(world_inzoi.causal_field.beams)} Beams",
        (16, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (190, 230, 205), 1, cv2.LINE_AA
    )
    proof_img = np.vstack([header, grid])
    proof_png_path = out_dir / "elysia_4d_rotor_world_proof.png"
    cv2.imwrite(str(proof_png_path), cv2.cvtColor(proof_img, cv2.COLOR_RGB2BGR))

    # Capture 72-frame (3.0s @ 24fps) continuous Rotor-Frame Cinematic MP4 directly from 4D World
    mp4_path = out_dir / "elysia_4d_rotor_world_capture.mp4"
    n_vid_frames = 72
    fps = 24
    t_cap0 = time.perf_counter()
    raw_mp4 = out_dir / "_raw_capture.mp4"
    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
    for fi in range(n_vid_frames):
        u = fi / float(n_vid_frames)
        t_sim = u * 4.5
        yaw = 23.0 * math.sin(u * 2.0 * math.pi)
        pitch = -7.0 * math.sin(u * math.pi)
        roll = 2.8 * math.sin(u * 2.0 * math.pi)
        fov = 52.0 + 28.0 * math.sin(u * 2.0 * math.pi)
        dist = 2.35 - 0.30 * math.sin(u * 2.0 * math.pi)
        fr = slicer_inzoi.capture_rotor_frame(
            t=t_sim, yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll,
            distance=dist, fov_deg=fov, draw_orbit_arc=True,
        )
        fr = _annotate_panel(
            fr,
            f"ELYSIA 4D ROTOR-FRAME CAPTURE  |  t={t_sim:.2f}s  |  Yaw {yaw:+.1f} deg  |  FOV {fov:.1f} deg",
            f"M_view = M_cam_dag * M_world  |  Motor Ops: {world_inzoi.motor_ops_last_step}  |  Static Ice CPU Mutations: 0",
        )
        writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    writer.release()
    t_cap1 = time.perf_counter()

    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_mp4), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(mp4_path)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=30
        )
        raw_mp4.unlink(missing_ok=True)
    except Exception:
        if mp4_path.exists():
            mp4_path.unlink()
        raw_mp4.rename(mp4_path)

    total_elapsed = time.perf_counter() - t_start
    report = {
        "status": "ok",
        "architecture": "3D/4D Motor-Rotor World (G_{3,0,1} Scalar Dual-Quaternion) + Camera Cross-Section & Wide-Angle FOV Slicer",
        "device": str(slicer_inzoi.device),
        "elapsed_sec": round(total_elapsed, 2),
        "optimization_proof": bench,
        "causal_field_sync": {
            "voxels": len(world_inzoi.causal_field.voxels),
            "beams": len(world_inzoi.causal_field.beams),
            "voxel_ids": list(world_inzoi.causal_field.voxels.keys()),
        },
        "cuda_capture_benchmark": {
            "frames": n_vid_frames,
            "fps": fps,
            "capture_total_sec": round(t_cap1 - t_cap0, 2),
            "ms_per_rendered_frame": round(((t_cap1 - t_cap0) * 1000.0) / n_vid_frames, 2),
            "mp4_path": str(mp4_path),
            "mp4_size_kb": round(mp4_path.stat().st_size / 1024.0, 1),
        },
        "proof_png_path": str(proof_png_path),
        "webgl_static_ice_exports": {
            "inzoi_ue5": exp_inzoi,
            "forest_river": exp_nature,
        },
    }
    report_path = out_dir / "elysia_4d_rotor_world_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_rotor_world_4d_pipeline()
    print(json.dumps(res, indent=2, ensure_ascii=True))
