# 14. External Production AAA Engine & Real-World Architecture Dissection

Grounded directly on external SIGGRAPH / production technical architectures (NOT local toy demos) and mapped onto Elysia's `L00..L21` vertical containment hierarchy.

---

## 1. Unreal Engine 5 — Nanite (Virtualized Micropolygon Geometry)
- **External Reference:** SIGGRAPH 2021 (*A Deep Dive into Nanite Virtualized Geometry*)
- **Mapped Vertical Layers:** `L20_3D_Mesh_CAD_Topology` → `L18_Shader_GPU_Pipeline` → `L16_GPU_CUDA_PTX_Kernel`
- **Core Structural Mechanism:**
  1. **Cluster DAG:** Splits high-poly geometry into ~128-triangle clusters organized into a hierarchical DAG bounded by continuous screen-space quadric error metrics (zero LOD popping/cracks).
  2. **GPU-Driven Culling:** Instance + frustum + previous-frame HZB occlusion + error-bound LOD selection run entirely in GPU compute shaders (eliminating CPU draw-call bottlenecks).
  3. **Compute Software Rasterizer + Hardware Fallback:** Sub-pixel micro-triangles bypass fixed-function hardware rasterizer quad-overdraw via compute binning; large triangles fall back to HW rasterizer.
  4. **Visibility Buffer + Deferred Material Pass:** Geometry pass writes only `(ClusterID, TriID, Depth)`; expensive material shaders run strictly once per visible pixel (zero occluded overdraw).
- **Direct Lesson for Elysia:** Never evaluate heavy shading before visibility resolution, and represent 3D geometry as a screen-error-bounded Cluster DAG rather than monolithic CPU meshes.

---

## 2. Unreal Engine 5 — Lumen (Real-Time Global Illumination & Reflections)
- **External Reference:** SIGGRAPH 2022 (*Lumen: Real-Time Global Illumination in Unreal Engine 5*)
- **Mapped Vertical Layers:** `L19_Blender_3D_MultiPass_Scene` → `L18_Shader_GPU_Pipeline` → `L04_Color_RGB_Frame`
- **Core Structural Mechanism:**
  1. **Multi-Scale Scene Representation:** Per-object Mesh Distance Fields (MDF) for near-field accuracy + Global Distance Field (GDF) for far-field open-world bounces + Surface Cache virtual atlas storing direct/indirect radiance.
  2. **Hybrid Multi-Tier Tracing:** Screen-Space HZB trace (crisp contact detail) → MDF trace → GDF trace (or Hardware Ray Tracing BVH).
  3. **Spatiotemporal Denoising (SVGF):** Reprojects sparse rays (~1 ray/px) across frames via motion vectors + bilateral spatial filtering preserving normal/depth boundaries.
- **Direct Lesson for Elysia:** Real-time light transport is NEVER a single flat formula; it is a **scale hierarchy** (Screen HZB micro → MDF meso → GDF/Radiance Cache macro + temporal accumulation).

---

## 3. Jolt Physics (Horizon Forbidden West / Death Stranding 2)
- **External Reference:** Jolt Physics C++ Production Architecture (Jorrit Rouwe)
- **Mapped Vertical Layers:** `L10_Physical_Velocity_Law` → `L12_CPU_ISA_Register_Cache` → `L13_RAM_Virtual_Memory_Page`
- **Core Structural Mechanism:**
  1. **Broadphase:** Lock-free multi-threaded BVH / QuadTree with 16/32-bit Object Layer bitmask filtering before spatial overlap checks.
  2. **Narrowphase (GJK + EPA + Mandatory Convex Radius):** Shrinks & virtually reinflates convex shapes by a convex radius to eliminate sharp-corner numerical instability, then clips faces (`ManifoldBetweenTwoFaces`) and reduces contact manifolds to ≤ 4 stable points.
  3. **Island-Parallel Sequential Impulse Solver:** Splits interacting bodies into independent Simulation Islands solved lock-free across CPU cores, with Velocity Solver (warm-starting) + Position Solver (drift correction) + Sleeping Islands.
- **Direct Lesson for Elysia:** Stable real-time physics requires scale separation (`Broadphase BVH → Narrowphase GJK/EPA + Convex Radius → Island-Parallel Solver`), NOT naive $O(N^2)$ pair loops.

---

## 4. 4D Gaussian Splatting (4D-GS) ↔ Video Codec Temporal Prediction Convergence
- **External Reference:** P-4DGS / RD4DGS / HexPlane 4D-GS vs HEVC/VVC/AV1 Temporal Prediction
- **Mapped Vertical Layers:** `L21_Multimodal_Sync_Timeline` → `L05_Temporal_Motion_Sequence` → `L02_PNG_Chunk_IHDR`
- **Core Structural Mechanism:**
  1. **Video Codecs (2D):** Block Motion Estimation (`ME/MC`) + DCT/DST residual + Entropy coding — fails under 6-DOF camera motion because 2D pixels lack 3D occlusion/geometry truth.
  2. **4D-GS (3D/4D):** Canonical 3D Gaussians (`t=0`) + continuous deformation field (HexPlane / 3D Anchor trajectories) supporting arbitrary 6-DOF camera + continuous `t`.
  3. **Convergence:** Packing 4D-GS attributes into spatially smooth 2D attribute maps compressed by HW video codecs, plus Anchor/Child Inter-Gaussian prediction + Rate-Distortion pruning (90×+ compression).

---

## 5. Real Headless Blender 5.3.0 Engine Dissection (`elysia_fractal_forest_world.blend`)
- **Engine:** `BLENDER_EEVEE` (`Blender 5.3.0`), Camera `OpticalCamera` (`35.0 mm`, `[0.0, -5.0, 0.05]`)
- **Real Scene Datablocks:** `ForestSun` (`LIGHT`), `Ice_L0_SphericalDome` (`1,986` verts), `Ice_L1_RockTerrain` (`7,168` verts / `6,993` polys), `Ice_L2_ForestCanopy` (`7,168` verts), `Rotor_L3_WaterFlow` (`7,168` verts)
- **Real Shader Node Trees:** `Principled BSDF` + `TEX_COORD` + `MAPPING` + `TEX_IMAGE` + `TEX_NOISE` + `BUMP` → `OUTPUT_MATERIAL`
- **Verified Render:** `data/open_sandbox/blender_real_dissected_render.png` (`640×360`)
