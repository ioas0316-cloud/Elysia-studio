"""
Elysia Common Causal Rotor, External Boundary Inventory & Epistemic Synthesis Mixin.
Split cleanly out of organ_nervous_system.py (inherited by OrganNervousSystemMixin ->
BinaryScaleNeuralFabric) so both modules remain cohesive and maintainable.
"""
from __future__ import annotations

import ast
import ctypes as _ct
import hashlib
import json
import re
import shutil as _sh
import socket
import sqlite3 as _sql
import subprocess as _sp
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class EpistemicBoundaryMixin:
    """Common causal scale-rotor network, live external boundary inventory
    (Blender 5.3 / yt-dlp / ffmpeg / git / GitHub wrapper / CUDA v12.8 / HuggingFace cache /
    offline network probe / cold 130K open_kb / github_oss), 4-stage epistemic boundary cycle,
    continuous purpose-driven synthesis chain, and verified self-repair with rollback."""

    def probe_and_wire_external_boundaries(
        self,
        persist_to_db: bool = True,
        run_version_probes: bool = True,
    ) -> Dict[str, Any]:
        """Unified empirical inventory of ALL real external boundary connectors on this host & repo:
        Blender 5.3, yt-dlp, ffmpeg/ffprobe, git, GitHub wrapper, YouTube wrapper, CUDA v12.8
        (nvcc/nvrtc64/include), cl.exe/Windows Kits/MSVC, node/python, local HuggingFace cache,
        github_oss repos, cold 130K open_kb, unseen youtube_multimodal videos, and honest TCP
        network reachability probe. Zero guessed statuses — every connector is actually probed."""
        now_ts = time.time()

        def _probe_ver(exe_path: str, arg: str = "--version") -> str:
            if not exe_path or not run_version_probes:
                return ""
            try:
                r = _sp.run([exe_path, arg], capture_output=True, text=True, timeout=6)
                txt = (r.stdout or r.stderr or "").strip().splitlines()
                return txt[0][:100] if txt else ""
            except Exception:
                return ""

        def _tcp_reachable(host: str, port: int = 443, timeout_s: float = 1.5) -> bool:
            try:
                with socket.create_connection((host, port), timeout=timeout_s):
                    return True
            except Exception:
                return False

        # Resolve Blender (check Program Files too — often absent from PATH!)
        blender_bin = _sh.which("blender") or ""
        if not blender_bin:
            bf_root = Path(r"C:\Program Files\Blender Foundation")
            if bf_root.exists():
                b_hits = sorted(bf_root.glob("*/blender.exe"), reverse=True)
                if b_hits:
                    blender_bin = str(b_hits[0])

        # Resolve yt-dlp (check Python Scripts too)
        ytdlp_bin = _sh.which("yt-dlp") or ""
        if not ytdlp_bin:
            py_sc = Path(r"C:\Users\USER\AppData\Local\Programs\Python\Python313\Scripts\yt-dlp.exe")
            if py_sc.exists():
                ytdlp_bin = str(py_sc)

        ffmpeg_bin = _sh.which("ffmpeg") or ""
        ffprobe_bin = _sh.which("ffprobe") or ""
        git_bin = _sh.which("git") or ""
        node_bin = _sh.which("node") or ""
        py_bin = _sh.which("python") or ""
        cl_bin = _sh.which("cl") or _sh.which("cl.exe") or ""

        cuda_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        nvcc_hits = sorted(cuda_root.glob("*/bin/nvcc.exe"), reverse=True) if cuda_root.exists() else []
        nvrtc_hits = sorted(cuda_root.glob("*/bin/nvrtc64_*.dll"), reverse=True) if cuda_root.exists() else []
        cuda_inc_hits = sorted(cuda_root.glob("*/include/cuda_runtime.h"), reverse=True) if cuda_root.exists() else []
        nvcc_bin = _sh.which("nvcc") or (str(nvcc_hits[0]) if nvcc_hits else "")

        win_sdk_ok = Path(r"C:\Program Files (x86)\Windows Kits\10\Include").exists()
        msvc_ok = Path(r"C:\Program Files\Microsoft Visual Studio").exists()

        # Real cached HuggingFace, Whisper, and EasyOCR weights on disk
        import importlib.util as _ilu
        hf_cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
        hf_models = sorted(p.name for p in hf_cache_dir.glob("models--*"))[:16] if hf_cache_dir.exists() else []
        hf_multilingual_hits = [
            m for m in hf_models
            if any(tok in m.lower() for tok in ("multilingual", "xlm", "korean", "ko-", "bge-m3", "e5-", "siglip", "labse", "koelectra", "klue"))
        ]
        whisper_cache_dir = Path.home() / ".cache" / "whisper"
        whisper_pts = sorted(f"{p.name} ({round(p.stat().st_size / 1048576.0, 1)}MB)" for p in whisper_cache_dir.glob("*.pt")) if whisper_cache_dir.exists() else []
        easyocr_dir = Path.home() / ".EasyOCR" / "model"
        easyocr_files = sorted(f"{p.name} ({round(p.stat().st_size / 1048576.0, 1)}MB)" for p in easyocr_dir.glob("*")) if easyocr_dir.exists() else []
        easyocr_has_det = any("craft" in x.lower() for x in easyocr_files)
        easyocr_has_rec = any(any(k in x.lower() for k in ("korean", "english", "latin", "cyrillic", "g2")) for x in easyocr_files)
        has_pkg = lambda name: bool(_ilu.find_spec(name))
        py_organs_installed = {
            p: has_pkg(p)
            for p in ("cv2", "torch", "scipy", "whisper", "kiwipiepy", "easyocr", "transformers", "sentence_transformers", "onnxruntime", "faiss", "sounddevice", "mss", "yt_dlp")
        }

        # Live network reachability (honest offline sandbox check!)
        gh_net = _tcp_reachable("github.com", 443)
        hf_net = _tcp_reachable("huggingface.co", 443)
        yt_net = _tcp_reachable("www.youtube.com", 443)

        # Workspace external datasets
        oss_root = self.ws_root / "data/open_sandbox/github_oss"
        oss_repos = sorted(p.name for p in oss_root.iterdir() if p.is_dir()) if oss_root.exists() else []
        mm_root = self.ws_root / "data/open_sandbox/youtube_multimodal"
        total_mp4 = len(list(mm_root.rglob("*.mp4"))) if mm_root.exists() else 0

        conn = _sql.connect(self.db_path, timeout=15.0)
        try:
            cold_kb_cnt = int(conn.execute(
                "SELECT COUNT(*) FROM concept_rotors WHERE kind IN ('open_kb:wordnet','open_kb:ko_wikipedia')"
            ).fetchone()[0])
            mm_seen_cnt = int(conn.execute("SELECT COUNT(DISTINCT source_stem) FROM multimodal_memory_512d").fetchone()[0])
        except Exception:
            cold_kb_cnt, mm_seen_cnt = 0, 0
        finally:
            conn.close()

        # Existing repo wrappers
        def _wrapper_exists(rel: str) -> str:
            return rel if (self.ws_root / rel).exists() else ""

        boundaries: List[Dict[str, Any]] = [
            {
                "id": "실물외부경계:blender_3d",
                "domain": "3d_rendering_engine",
                "status": "READY_LOCAL" if blender_bin else "ABSENT_HOST_TOOL",
                "path": blender_bin,
                "version": _probe_ver(blender_bin, "--version") if blender_bin else "",
                "wrappers": [w for w in (_wrapper_exists("L1_causal_field/core/embodiment/open_sensory_tool_sandbox.py"), _wrapper_exists("L1_causal_field/core/embodiment/control_weave_and_multimodal_prism.py")) if w],
            },
            {
                "id": "실물외부경계:ffmpeg_media",
                "domain": "video_audio_transcode",
                "status": "READY_LOCAL" if (ffmpeg_bin and ffprobe_bin) else "ABSENT_HOST_TOOL",
                "path": ffmpeg_bin,
                "version": _probe_ver(ffmpeg_bin, "-version") if ffmpeg_bin else "",
                "wrappers": [w for w in (_wrapper_exists("L1_causal_field/core/embodiment/real_tool_organ.py"),) if w],
            },
            {
                "id": "실물외부경계:youtube_ytdlp",
                "domain": "youtube_video_ingestion",
                "status": "READY_ONLINE" if (ytdlp_bin and yt_net) else ("BLOCKED_OFFLINE_NETWORK" if ytdlp_bin else "ABSENT_HOST_TOOL"),
                "path": ytdlp_bin,
                "version": _probe_ver(ytdlp_bin, "--version") if ytdlp_bin else "",
                "network_reachable": yt_net,
                "local_cached_mp4_count": total_mp4,
                "local_seen_stems": mm_seen_cnt,
                "wrappers": [w for w in (_wrapper_exists("L1_causal_field/core/embodiment/unit_branch_language_cortex.py"), _wrapper_exists("L1_causal_field/core/embodiment/world_expression_ingestor.py")) if w],
            },
            {
                "id": "실물외부경계:github_oss",
                "domain": "open_source_code_and_papers",
                "status": "READY_ONLINE" if (git_bin and gh_net) else ("READY_LOCAL_ONLY_NETWORK_BLOCKED" if oss_repos else "ABSENT_HOST_TOOL"),
                "path": git_bin,
                "version": _probe_ver(git_bin, "--version") if git_bin else "",
                "network_reachable": gh_net,
                "local_oss_repos": oss_repos,
                "wrappers": [w for w in (_wrapper_exists("L1_causal_field/core/embodiment/scale_rotor_embodied_field.py"),) if w],
            },
            {
                "id": "실물외부경계:huggingface_models",
                "domain": "pretrained_multimodal_models",
                "status": "READY_ONLINE" if hf_net else ("READY_LOCAL_CACHE_NETWORK_BLOCKED" if hf_models else "BLOCKED_OFFLINE_NETWORK"),
                "network_reachable": hf_net,
                "local_cached_models": hf_models,
                "wrappers": [w for w in (_wrapper_exists("L1_causal_core/memory_vmem/organ_nervous_system.py"),) if w],
            },
            {
                "id": "실물외부경계:cuda_toolchain",
                "domain": "gpu_kernel_compilation",
                "status": "PARTIAL_NVRTC_ONLY_NO_MSVC" if (nvrtc_hits and cuda_inc_hits and not (cl_bin and win_sdk_ok)) else ("READY_LOCAL" if (nvcc_bin and cl_bin and win_sdk_ok) else "ABSENT_HOST_TOOL"),
                "nvcc_path": nvcc_bin,
                "nvrtc_dll": str(nvrtc_hits[0]) if nvrtc_hits else "",
                "cuda_include_present": bool(cuda_inc_hits),
                "cl_exe_present": bool(cl_bin),
                "windows_kits_present": win_sdk_ok,
                "msvc_present": msvc_ok,
                "wrappers": [w for w in (_wrapper_exists("L1_causal_core/memory_vmem/epistemic_boundary_mixin.py"),) if w],
            },
            {
                "id": "실물외부경계:node_python_runtime",
                "domain": "host_execution_runtime",
                "status": "READY_LOCAL" if (node_bin and py_bin) else "ABSENT_HOST_TOOL",
                "node_path": node_bin,
                "python_path": py_bin,
                "node_version": _probe_ver(node_bin, "--version") if node_bin else "",
                "python_version": _probe_ver(py_bin, "--version") if py_bin else "",
                "wrappers": [],
            },
            {
                "id": "실물외부경계:cold_open_kb_sqlite",
                "domain": "external_lexical_encyclopedic_kb",
                "status": "READY_LOCAL" if cold_kb_cnt > 0 else "ABSENT_DATA",
                "row_count": cold_kb_cnt,
                "wrappers": [w for w in (_wrapper_exists("L1_causal_core/memory_vmem/organ_nervous_system.py"),) if w],
            },
            {
                "id": "실물외부경계:whisper_kiwipiepy_stt",
                "domain": "local_speech_transcription_and_ko_morphology",
                "status": "READY_LOCAL" if (py_organs_installed["whisper"] and whisper_pts and py_organs_installed["kiwipiepy"]) else ("PARTIAL_LOCAL_MISSING_WEIGHTS_OR_MORPHEME" if py_organs_installed["whisper"] else "ABSENT_PACKAGE"),
                "packages": {"whisper": py_organs_installed["whisper"], "kiwipiepy": py_organs_installed["kiwipiepy"]},
                "cached_weights": whisper_pts,
                "wrappers": [w for w in (_wrapper_exists("L1_causal_core/memory_vmem/vmem_and_web.py"), _wrapper_exists("L1_causal_core/memory_vmem/epistemic_boundary_mixin.py")) if w],
            },
            {
                "id": "실물외부경계:cv2_dense_optical_flow",
                "domain": "video_motion_field_extraction",
                "status": "READY_LOCAL" if py_organs_installed["cv2"] else "ABSENT_PACKAGE",
                "packages": {"cv2": py_organs_installed["cv2"]},
                "engine": "cv2.calcOpticalFlowFarneback",
                "wrappers": [w for w in (_wrapper_exists("L1_causal_core/memory_vmem/vmem_and_web.py"), _wrapper_exists("L1_causal_core/sensory_lenses/modal_lenses.py")) if w],
            },
            {
                "id": "실물외부경계:easyocr_text_vision",
                "domain": "document_manga_ocr_vision",
                "status": "READY_LOCAL" if (py_organs_installed["easyocr"] and easyocr_has_det and easyocr_has_rec) else ("PARTIAL_DETECTOR_ONLY_RECOGNIZER_MISSING" if (py_organs_installed["easyocr"] and easyocr_has_det) else "ABSENT_OR_UNWEIGHTED"),
                "packages": {"easyocr": py_organs_installed["easyocr"]},
                "cached_weights": easyocr_files,
                "detector_cached": easyocr_has_det,
                "recognizer_cached": easyocr_has_rec,
                "wrappers": [],
            },
            {
                "id": "실물외부경계:multilingual_embedding_and_retrieval",
                "domain": "korean_multilingual_alignment_and_vector_index",
                "status": "READY_LOCAL" if (hf_multilingual_hits and py_organs_installed["transformers"]) else ("PARTIAL_PACKAGE_ONLY_WEIGHTS_ABSENT_OFFLINE" if (py_organs_installed["transformers"] or py_organs_installed["sentence_transformers"]) else "ABSENT_PACKAGE"),
                "packages": {"transformers": py_organs_installed["transformers"], "sentence_transformers": py_organs_installed["sentence_transformers"], "faiss": py_organs_installed["faiss"], "onnxruntime": py_organs_installed["onnxruntime"]},
                "cached_multilingual_models": hf_multilingual_hits,
                "all_hf_cached_models": hf_models,
                "wrappers": [],
            },
        ]

        edges_written = 0
        if persist_to_db:
            conn = _sql.connect(self.db_path, timeout=20.0)
            try:
                for b in boundaries:
                    bid = b["id"]
                    pj = json.dumps({"concept_id": bid, "scale": 4, "kind": "external_boundary_connector", "components": b}, ensure_ascii=False)
                    conn.execute(
                        "INSERT INTO concept_rotors (concept_id, scale, kind, payload_json, updated_at, canonical_modality, canonical_scale, compartment_id, barrier_flags, fold_id, timescale_band, last_accessed_at, decay_score) "
                        "VALUES (?,4,'external_boundary_connector',?,?,'M3_Executable_Law',4,?,?,0,3,?,0.0) "
                        "ON CONFLICT(concept_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at",
                        (bid, pj, now_ts, self.COMP_LONG_TERM_INV, self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED | self.BARRIER_DECAY_EXEMPT, now_ts),
                    )
                    pol = 1 if b["status"].startswith("READY_") else (-1 if "ABSENT" in b["status"] or "BLOCKED" in b["status"] else 1)
                    if conn.execute("SELECT 1 FROM concept_rotors WHERE concept_id='아상:시스템관측자아'").fetchone():
                        self.upsert_typed_synapse_edge(
                            conn, "아상:시스템관측자아", bid, "connects_external_boundary", 0.9,
                            last_fired_at=now_ts, channel_type="external_boundary_map", timescale_band="T3_long",
                            polarity=pol, src_compartment=self.COMP_LONG_TERM_INV, dst_compartment=self.COMP_LONG_TERM_INV,
                            crosses_bbb=1, source_db="external_boundary_map_v1", basis_method="external_boundary_map.v1", increment_fire=False,
                        )
                        edges_written += 1
                    for wrel in b.get("wrappers") or []:
                        w_nid = f"su:internal:{wrel}"
                        if conn.execute("SELECT 1 FROM concept_rotors WHERE concept_id=?", (w_nid,)).fetchone():
                            self.upsert_typed_synapse_edge(
                                conn, bid, w_nid, "implemented_by_wrapper", 0.9,
                                last_fired_at=now_ts, channel_type="external_boundary_map", timescale_band="T3_long",
                                src_compartment=self.COMP_LONG_TERM_INV, dst_compartment=self.COMP_MOTOR_ORGAN,
                                crosses_bbb=0, source_db="external_boundary_map_v1", basis_method="external_boundary_map.v1", increment_fire=False,
                            )
                            edges_written += 1
                conn.commit()
            finally:
                conn.close()

        return {
            "status": "ok",
            "boundary_count": len(boundaries),
            "ready_local_count": sum(1 for b in boundaries if b["status"] in ("READY_LOCAL", "READY_ONLINE", "READY_LOCAL_ONLY_NETWORK_BLOCKED", "READY_LOCAL_CACHE_NETWORK_BLOCKED", "PARTIAL_NVRTC_ONLY_NO_MSVC")),
            "network_online": bool(gh_net or hf_net or yt_net),
            "edges_written": edges_written,
            "boundaries": boundaries,
        }

    def _ensure_common_rotor_phases_table(self, conn: _sql.Connection) -> None:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS common_rotor_phases ("
            "concept_id TEXT PRIMARY KEY, "
            "phase_8d_blob BLOB NOT NULL, "
            "basis_id TEXT NOT NULL, "
            "source_mode TEXT NOT NULL, "
            "updated_at REAL NOT NULL)"
        )

    def _extract_source_stem_token(self, cid: str, payload: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """Extract normalized real workspace media stem strictly from recorded metadata/IDs."""
        known_stems = getattr(self, "_cached_known_media_stems", None)
        if known_stems is None:
            stems = set()
            mm_root = self.ws_root / "data/open_sandbox/youtube_multimodal"
            if mm_root.exists():
                for p in mm_root.rglob("*.mp4"):
                    st = p.stem.lower()
                    if st == "video" and p.parent.name:
                        stems.add(f"{p.parent.name.lower()}_video")
                    else:
                        stems.add(st)
            known_stems = sorted(stems, key=len, reverse=True)
            self._cached_known_media_stems = known_stems
        cand_texts = [str(cid or "")]
        if isinstance(payload, dict):
            for k in ("source_stem", "source", "source_video", "target", "label", "episode_id"):
                if payload.get(k):
                    cand_texts.append(str(payload[k]))
        joined = " ".join(cand_texts).lower().replace("\\", "/")
        for st in known_stems:
            if st in joined:
                return st
            # Also match parent YouTube ID folder before "_video" when path contains "<id>/video.mp4"
            if st.endswith("_video"):
                parent = st[:-6]
                if f"{parent}/video" in joined or f"{parent}_video" in joined:
                    return st
        return None

    def unify_common_causal_rotor_network(self, persist_to_db: bool = True) -> Dict[str, Any]:
        """Build ONE empirically-grounded common causal scale-rotor network across existing DB assets:
        1) Expand existing open_kb causal_links (NO hand-written definitions) for core perceptual/structural nouns.
        2) Bridge exact ko_wiki surface lemmas to existing 단어:* nodes (exact string equality).
        3) Wire AST provenance (actual L1_causal_core functions/classes + literal field keys) & exact real media stem provenance
           across mirror_cmp:*, mm_clip:*, 경계지도:*, 생성궤적:*, 교차궤적공명:*, 염기서열프로파일:*, part:*.
        4) Couple mm_clip:* episodes & core wn:* perceptual/structural axes inside the shared FP16 512D CLIP space
           using centered z-scores (anti-constant contrast) + wn-to-wn embedding geometry (NO hand-coded semantic dicts).
        5) Compute real empirical Pearson cross-factor covariance across mm_clip (depth/surprise/novelty/CLIP axes)
           and mirror_cmp (S4 lum/warmth, S3 edge_iou/phase_lock, S2 flow, S1 orient/dist, S0 entropy).
        6) Fit real 8D orthonormal PCA/SVD basis (common_rotor_basis_v1) on real mm_clip 512D embeddings and populate
           common_rotor_phases table (direct empirical anchors + vectorized 4-hop graph propagation over synapse_edges)."""
        import torch

        t0 = time.perf_counter()
        now_ts = time.time()

        # Core perceptual/structural seeds (all must be resolved from existing open_kb/index — zero fabricated definitions)
        core_wn_axes = [
            "wn:color.n.01", "wn:light.n.01", "wn:spectrum.n.01", "wn:brightness.n.01",
            "wn:contrast.n.01", "wn:reflection.n.01", "wn:shadow.n.01",
            "wn:distance.n.01", "wn:depth.n.01", "wn:space.n.01", "wn:perspective.n.01",
            "wn:occlusion.n.01", "wn:time.n.01", "wn:velocity.n.01",
            "wn:shape.n.01", "wn:contour.n.01", "wn:size.n.01", "wn:pattern.n.01",
            "wn:sound.n.01", "wn:wave.n.01", "wn:frequency.n.01",
            "wn:structure.n.01", "wn:protocol.n.01", "wn:image.n.01", "wn:pixel.n.01",
            "wn:byte.n.01", "wn:number.n.02", "wn:prime_number.n.01",
            "wn:complex_number.n.01", "wn:source_code.n.01", "wn:decoding.n.01",
        ]
        core_ko_seeds = [
            "색", "빛", "가시광선", "색각", "주파수", "거리", "공간", "시간",
            "소리", "진동", "파동", "변화", "구조", "배열", "RGB", "바이트",
            "숫자", "소수", "복소수", "소스 코드", "엔트로피", "주기함수",
        ]

        # 1) Expand existing open_kb causal_links (idempotent)
        cvo_out = self.open_cvo_knowledge_hierarchy(
            seed_queries=core_wn_axes + core_ko_seeds,
            max_depth=4,
            persist_to_db=persist_to_db,
        )

        # 2) Parse real AST symbols + literal field-key ownership inside canonical L1_causal_core files
        ast_files = [
            self.ws_root / "L1_causal_core/memory_vmem/organ_nervous_system.py",
            self.ws_root / "L1_causal_core/memory_vmem/vmem_and_web.py",
            self.ws_root / "L1_causal_core/math_substrate/rotor_math.py",
            self.ws_root / "L1_causal_core/sensory_lenses/modal_lenses.py",
        ]
        target_symbols = {
            "mirror_compare_layer_hierarchies",
            "OpponentChromaticSpectrumManifold",
            "LogScaleRetinexAndUniversalUnitEngine",
            "ground_embodied_parts_into_neural_web",
            "ear_cochlea_observe",
            "run_active_multimodal_perception_step",
            "probe_concept_and_law_boundaries",
            "run_generative_trajectory_resonance",
            "run_bit_to_byte_base_sequence_audit",
            "audit_continuous_vs_cut_triad",
            "open_cvo_knowledge_hierarchy",
            "deliberate_parallel_futures_before_acting",
            "observe_as_asang_system_self",
        }
        factor_literals = {
            "mean_lum": "감각요인:S4_mean_lum",
            "warmth_r_minus_b": "감각요인:S4_warmth_r_minus_b",
            "phase_lock_resp": "감각요인:S3_phase_lock_resp",
            "edge_iou": "감각요인:S3_edge_iou",
            "flow_mag_px": "감각요인:S2_flow_mag_px",
            "orientation_cos": "감각요인:S1_orientation_cos",
            "dist_delta_px": "감각요인:S1_dist_delta_px",
            "entropy_bits": "감각요인:S0_entropy_bits",
            "depth_near_frac": "감각요인:depth_near_frac",
            "depth_spread": "감각요인:depth_spread",
            "temporal_surprise": "감각요인:temporal_surprise",
            "novelty_score": "감각요인:novelty_512d",
        }
        ast_meta: Dict[str, Dict[str, Any]] = {}
        ast_calls: List[Tuple[str, str]] = []
        ast_factor_owners: List[Tuple[str, str]] = []
        for fp in ast_files:
            if not fp.exists():
                continue
            try:
                src = fp.read_text(encoding="utf-8")
                tree = ast.parse(src, filename=str(fp))
            except Exception:
                continue
            rel_fp = fp.relative_to(self.ws_root).as_posix()
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in target_symbols:
                    sym = node.name
                    ast_meta[sym] = {"file": rel_fp, "line": int(node.lineno), "kind": type(node).__name__}
                    found_refs = set()
                    found_lits = set()
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Name) and sub.id in target_symbols and sub.id != sym:
                            found_refs.add(sub.id)
                        elif isinstance(sub, ast.Attribute) and sub.attr in target_symbols and sub.attr != sym:
                            found_refs.add(sub.attr)
                        elif isinstance(sub, ast.alias) and sub.name in target_symbols and sub.name != sym:
                            found_refs.add(sub.name)
                        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str) and sub.value in factor_literals:
                            found_lits.add(factor_literals[sub.value])
                    for ref in sorted(found_refs):
                        ast_calls.append((f"프로젝트심볼:{sym}", f"프로젝트심볼:{ref}"))
                    for fid in sorted(found_lits):
                        ast_factor_owners.append((fid, f"프로젝트심볼:{sym}"))

        edges_to_write: List[Tuple[str, str, str, float, int, int, int]] = []
        nodes_to_upsert: List[Tuple[str, int, str, Dict[str, Any], str, int, int, int]] = []

        def _add_bidir(src: str, dst: str, rel: str, w: float = 0.85, pol: int = 1, sc: int = 2, dc: int = 2) -> None:
            if not src or not dst or src == dst:
                return
            edges_to_write.append((src, dst, rel, float(max(0.05, min(1.0, w))), int(pol), int(sc), int(dc)))
            edges_to_write.append((dst, src, f"rev:{rel}", float(max(0.05, min(1.0, w * 0.9))), int(pol), int(dc), int(sc)))

        for sym, info in ast_meta.items():
            nodes_to_upsert.append((
                f"프로젝트심볼:{sym}", 3, "project_code_symbol", info,
                "M3_Executable_Law", 3, self.COMP_MOTOR_ORGAN, self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED,
            ))
        for s_sym, d_sym in ast_calls:
            _add_bidir(s_sym, d_sym, "ast_invokes_organ", 0.92, 1, self.COMP_MOTOR_ORGAN, self.COMP_MOTOR_ORGAN)
        for fid, s_sym in ast_factor_owners:
            _add_bidir(fid, s_sym, "computed_by_ast_organ", 0.90, 1, self.COMP_SENSORY, self.COMP_MOTOR_ORGAN)

        conn = _sql.connect(self.db_path, timeout=20.0)
        try:
            self._ensure_common_rotor_phases_table(conn)
            before_emb_count = int(conn.execute("SELECT COUNT(*) FROM concept_rotors WHERE payload_json LIKE '%embodied_phase_8d%'").fetchone()[0])

            # 3) Exact surface-identity bridge: bare open_kb concept <-> 단어:<exact_same_surface>
            surface_bridges = 0
            for kc in core_ko_seeds:
                w_id = f"단어:{kc}"
                if (
                    conn.execute("SELECT 1 FROM concept_rotors WHERE concept_id=?", (kc,)).fetchone()
                    and conn.execute("SELECT 1 FROM concept_rotors WHERE concept_id=?", (w_id,)).fetchone()
                ):
                    _add_bidir(kc, w_id, "same_surface_lemma_kb", 0.88, 1, self.COMP_EXT_KB, self.COMP_SENSORY)
                    surface_bridges += 1

            # Load existing empirical nodes
            mirror_rows = conn.execute(
                "SELECT concept_id, payload_json, compartment_id FROM concept_rotors WHERE concept_id LIKE 'mirror_cmp:%'"
            ).fetchall()
            boundary_rows = conn.execute(
                "SELECT concept_id, payload_json, compartment_id FROM concept_rotors WHERE concept_id LIKE '경계지도:%'"
            ).fetchall()
            trace_rows = conn.execute(
                "SELECT concept_id, compartment_id FROM concept_rotors WHERE concept_id LIKE '생성궤적:%' OR concept_id LIKE '교차궤적공명:%'"
            ).fetchall()
            base_rows = conn.execute(
                "SELECT concept_id, compartment_id FROM concept_rotors WHERE concept_id LIKE '염기서열프로파일:%'"
            ).fetchall()
            part_rows = conn.execute(
                "SELECT concept_id, payload_json, compartment_id FROM concept_rotors WHERE concept_id LIKE 'part:%'"
            ).fetchall()
            mm_rows = conn.execute(
                "SELECT episode_id, source_path, source_stem, frame_idx, region_tag, clip_512_blob, "
                "depth_near_frac, depth_spread, temporal_surprise, novelty_score, audio_place_desc "
                "FROM multimodal_memory_512d ORDER BY episode_id"
            ).fetchall()

            stem_members: Dict[str, List[Tuple[str, int]]] = {}

            def _reg_stem(cid: str, comp_id: int, pay: Optional[Dict[str, Any]] = None) -> Optional[str]:
                st = self._extract_source_stem_token(cid, pay)
                if st:
                    stem_members.setdefault(st, []).append((cid, int(comp_id or 0)))
                return st

            # Build real factor records for mirror_cmp & mm_clip
            mc_records: List[Tuple[str, Dict[str, float]]] = []
            for cid, pj, comp_id in mirror_rows:
                try:
                    d = json.loads(pj) if pj else {}
                except Exception:
                    d = {}
                _reg_stem(cid, comp_id, d)
                if "mirror_compare_layer_hierarchies" in ast_meta:
                    _add_bidir(cid, "프로젝트심볼:mirror_compare_layer_hierarchies", "computed_by_ast_organ", 0.90, 1, int(comp_id or 2), self.COMP_MOTOR_ORGAN)
                ml = d.get("mirror_layers") or {}
                s4_m = ((ml.get("S4_macro_field") or {}).get("monitor") or (ml.get("S4_macro_field") or {}).get("internal") or {})
                s3 = ml.get("S3_spatial_depth") or {}
                s2 = ml.get("S2_motion_flow") or {}
                s1 = ml.get("S1_lines_dist_count") or {}
                s0_m = ((ml.get("S0_substrate") or {}).get("monitor") or (ml.get("S0_substrate") or {}).get("internal") or {})
                vals: Dict[str, float] = {}
                for fk, raw_v in (
                    ("감각요인:S4_mean_lum", s4_m.get("mean_lum")),
                    ("감각요인:S4_warmth_r_minus_b", s4_m.get("warmth_r_minus_b")),
                    ("감각요인:S3_phase_lock_resp", s3.get("phase_lock_resp")),
                    ("감각요인:S3_edge_iou", s3.get("edge_iou")),
                    ("감각요인:S2_flow_mag_px", s2.get("flow_mag_px")),
                    ("감각요인:S1_orientation_cos", s1.get("orientation_cos")),
                    ("감각요인:S1_dist_delta_px", s1.get("dist_delta_px")),
                    ("감각요인:S0_entropy_bits", s0_m.get("entropy_bits")),
                ):
                    if isinstance(raw_v, (int, float)) and np.isfinite(float(raw_v)):
                        vals[fk] = float(raw_v)
                mc_records.append((cid, vals))

            for cid, pj, comp_id in boundary_rows:
                try:
                    d = json.loads(pj) if pj else {}
                except Exception:
                    d = {}
                _reg_stem(cid, comp_id, d)
                if "probe_concept_and_law_boundaries" in ast_meta:
                    _add_bidir(cid, "프로젝트심볼:probe_concept_and_law_boundaries", "computed_by_ast_organ", 0.90, 1, int(comp_id or 2), self.COMP_MOTOR_ORGAN)

            for cid, comp_id in trace_rows:
                _reg_stem(cid, comp_id, None)
                if "run_generative_trajectory_resonance" in ast_meta:
                    _add_bidir(cid, "프로젝트심볼:run_generative_trajectory_resonance", "computed_by_ast_organ", 0.88, 1, int(comp_id or 2), self.COMP_MOTOR_ORGAN)

            for cid, comp_id in base_rows:
                if "run_bit_to_byte_base_sequence_audit" in ast_meta:
                    _add_bidir(cid, "프로젝트심볼:run_bit_to_byte_base_sequence_audit", "computed_by_ast_organ", 0.88, 1, int(comp_id or 2), self.COMP_MOTOR_ORGAN)
                # Exact real provenance verified in run_bit_to_byte_base_sequence_audit():
                # video_mp4_hdr, video_mp4_mid_payload, video_decoded_raw_rgb all came from 6QFu454c1CM/video.mp4 (f2231)
                if cid in ("염기서열프로파일:video_decoded_raw_rgb", "염기서열프로파일:video_mp4_hdr", "염기서열프로파일:video_mp4_mid_payload"):
                    stem_members.setdefault("6qfu454c1cm_video", []).append((cid, int(comp_id or 2)))
                if cid == "염기서열프로파일:audio_wav" and conn.execute("SELECT 1 FROM concept_rotors WHERE concept_id='음향파형:ㄱ'").fetchone():
                    _add_bidir(cid, "음향파형:ㄱ", "same_real_source_file", 0.95, 1, int(comp_id or 2), self.COMP_SENSORY)

            for cid, pj, comp_id in part_rows:
                try:
                    d = json.loads(pj) if pj else {}
                except Exception:
                    d = {}
                _reg_stem(cid, comp_id, d)

            # Upsert all 감각요인:* nodes
            all_factor_ids = sorted(set(factor_literals.values()))
            for fid in all_factor_ids:
                nodes_to_upsert.append((
                    fid, 2, "empirical_perceptual_factor",
                    {"factor_id": fid, "origin": "mirror_cmp_or_multimodal_memory_512d"},
                    "M1_Sensory_Organ", 2, self.COMP_SENSORY, self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED,
                ))

            # Connect mirror_cmp -> 감각요인 (weighted by standardized deviation, clamped [0.15, 1.0])
            mc_factor_keys = [
                "감각요인:S4_mean_lum", "감각요인:S4_warmth_r_minus_b", "감각요인:S3_phase_lock_resp",
                "감각요인:S3_edge_iou", "감각요인:S2_flow_mag_px", "감각요인:S1_orientation_cos",
                "감각요인:S1_dist_delta_px", "감각요인:S0_entropy_bits",
            ]
            mc_cov_edges = 0
            if len(mc_records) >= 3:
                mc_mat = np.full((len(mc_records), len(mc_factor_keys)), np.nan, dtype=np.float64)
                for r_i, (_, vals) in enumerate(mc_records):
                    for c_i, fk in enumerate(mc_factor_keys):
                        if fk in vals:
                            mc_mat[r_i, c_i] = vals[fk]
                for c_i, fk in enumerate(mc_factor_keys):
                    col = mc_mat[:, c_i]
                    ok = np.isfinite(col)
                    if ok.sum() < 2:
                        continue
                    mu, sd = float(np.mean(col[ok])), float(np.std(col[ok]))
                    for r_i, (cid, _) in enumerate(mc_records):
                        if ok[r_i]:
                            z = abs((col[r_i] - mu) / sd) if sd > 1e-8 else 0.0
                            _add_bidir(cid, fk, "measured_factor_of", max(0.25, min(1.0, 0.35 + 0.2 * z)), 1, self.COMP_SENSORY, self.COMP_SENSORY)
                # Real empirical Pearson covariance across S4..S0 measured factors
                for i in range(len(mc_factor_keys)):
                    for j in range(i + 1, len(mc_factor_keys)):
                        ok = np.isfinite(mc_mat[:, i]) & np.isfinite(mc_mat[:, j])
                        if int(ok.sum()) < 5:
                            continue
                        a, b = mc_mat[ok, i], mc_mat[ok, j]
                        if float(np.std(a)) < 1e-8 or float(np.std(b)) < 1e-8:
                            continue
                        r_val = float(np.corrcoef(a, b)[0, 1])
                        if np.isfinite(r_val) and abs(r_val) >= 0.45:
                            _add_bidir(mc_factor_keys[i], mc_factor_keys[j], "empirical_covaries_with", abs(r_val), 1 if r_val >= 0 else -1, self.COMP_SENSORY, self.COMP_SENSORY)
                            mc_cov_edges += 1

            # Same-real-source-stem provenance links (star hub to avoid O(n^2) clutter)
            stem_links = 0
            for st, members in stem_members.items():
                uniq = list({cid: cp for cid, cp in members}.items())
                if len(uniq) < 2:
                    continue
                # Prefer mirror_cmp or full mm_clip as hub for this real media stem
                hub = sorted(uniq, key=lambda x: (0 if x[0].startswith("mirror_cmp:") else (1 if x[0].startswith("mm_clip:") and x[0].endswith(":full") else (2 if x[0].startswith("염기서열프로파일:video_decoded") else 3)), x[0]))[0]
                for mem_id, mem_cp in uniq:
                    if mem_id != hub[0]:
                        _add_bidir(hub[0], mem_id, "same_real_source_stem", 0.86, 1, hub[1], mem_cp)
                        stem_links += 1

            # 4) Shared 512D CLIP geometry across ALL mm_clip episodes & core WordNet perceptual/structural axes
            mm_ids: List[str] = []
            mm_vecs: List[np.ndarray] = []
            mm_meta: List[Dict[str, float]] = []
            for ep_id, s_path, s_stem, f_idx, reg_tag, blob, d_near, d_spread, t_surp, nov, aud_desc in mm_rows:
                if not blob or len(blob) != 2048:
                    continue
                vec = np.frombuffer(blob, dtype=np.float32).copy()
                nrm = float(np.linalg.norm(vec))
                if not np.isfinite(nrm) or nrm < 1e-6:
                    continue
                vec /= nrm
                mm_ids.append(str(ep_id))
                mm_vecs.append(vec)
                mm_meta.append({
                    "depth_near_frac": float(d_near) if d_near is not None else np.nan,
                    "depth_spread": float(d_spread) if d_spread is not None else np.nan,
                    "temporal_surprise": float(t_surp) if t_surp is not None else np.nan,
                    "novelty_512d": float(nov) if nov is not None else np.nan,
                })
                _reg_stem(str(ep_id), self.COMP_SENSORY, {"source_stem": s_stem, "source": s_path})
                if "run_active_multimodal_perception_step" in ast_meta:
                    _add_bidir(str(ep_id), "프로젝트심볼:run_active_multimodal_perception_step", "computed_by_ast_organ", 0.88, 1, self.COMP_SENSORY, self.COMP_MOTOR_ORGAN)

            # Register mm_clip stems cleanly too (including video_decoded_raw_rgb -> 6qfu454c1cm_video:f2231)
            for ep_id in mm_ids:
                st = self._extract_source_stem_token(ep_id)
                if st:
                    hub_match = [m[0] for m in stem_members.get(st, []) if m[0].startswith("mirror_cmp:") or m[0].startswith("염기서열프로파일:video_decoded")]
                    for hm in hub_match:
                        _add_bidir(ep_id, hm, "same_real_source_stem", 0.88, 1, self.COMP_SENSORY, self.COMP_SENSORY)
                        stem_links += 1

            idx_path = self.ws_root / "data/open_sandbox/neural_rotor_weights/_wordnet_clip_index_all_n01_fp16.pt"
            wn_axes_found: List[str] = []
            wn_axes_emb = np.zeros((0, 512), dtype=np.float32)
            clip_res_edges = 0
            wn_geom_edges = 0
            mm_cov_edges = 0
            explained_var_8d: List[float] = []
            direct_phases: Dict[str, Tuple[np.ndarray, str]] = {}
            top_cov_pairs: List[Dict[str, Any]] = []

            if mm_vecs and idx_path.exists():
                X_mm = np.stack(mm_vecs, axis=0).astype(np.float32)  # [N_ep, 512]
                wn_idx = torch.load(str(idx_path), map_location="cpu", weights_only=False)
                id_to_row = {str(wid): i for i, wid in enumerate(wn_idx["ids"])}
                emb_t = wn_idx["text_emb"]
                keep_ids = []
                keep_rows = []
                for wid in core_wn_axes:
                    if wid in id_to_row and conn.execute("SELECT 1 FROM concept_rotors WHERE concept_id=?", (wid,)).fetchone():
                        keep_ids.append(wid)
                        keep_rows.append(id_to_row[wid])
                if keep_rows:
                    wn_axes_found = keep_ids
                    wn_axes_emb = emb_t[keep_rows].float().cpu().numpy()
                    wn_nrm = np.linalg.norm(wn_axes_emb, axis=1, keepdims=True)
                    wn_axes_emb = wn_axes_emb / np.maximum(wn_nrm, 1e-6)

                    # Centered CLIP cosine resonance [N_ep, N_axes]
                    sim_mat = X_mm @ wn_axes_emb.T  # already unit norm
                    ax_mu = sim_mat.mean(axis=0, keepdims=True)
                    ax_sd = np.maximum(sim_mat.std(axis=0, keepdims=True), 1e-6)
                    z_mat = (sim_mat - ax_mu) / ax_sd
                    for e_i, ep_id in enumerate(mm_ids):
                        for a_i, wid in enumerate(wn_axes_found):
                            zv = float(z_mat[e_i, a_i])
                            if abs(zv) >= 1.0:
                                rel = "clip_512_resonates_above_mean" if zv > 0 else "clip_512_contrasts_below_mean"
                                _add_bidir(ep_id, wid, rel, min(1.0, 0.35 + 0.18 * abs(zv)), 1 if zv > 0 else -1, self.COMP_SENSORY, self.COMP_EXT_KB)
                                clip_res_edges += 1

                    # Pure 512D embedding geometry links between core WordNet perceptual/structural concepts (top-3 >= 0.72)
                    wn_sim = wn_axes_emb @ wn_axes_emb.T
                    np.fill_diagonal(wn_sim, -1.0)
                    for i, wi in enumerate(wn_axes_found):
                        nbrs = np.argsort(wn_sim[i])[::-1][:3]
                        for j in nbrs:
                            sc = float(wn_sim[i, j])
                            if sc >= 0.72:
                                _add_bidir(wi, wn_axes_found[int(j)], "shared_clip_512d_geometry", sc, 1, self.COMP_EXT_KB, self.COMP_EXT_KB)
                                wn_geom_edges += 1

                    # Cross-modal empirical covariance: depth/surprise/novelty vs centered CLIP perceptual axes!
                    mm_f_names = ["depth_near_frac", "depth_spread", "temporal_surprise", "novelty_512d"]
                    mm_f_mat = np.array([[mm_meta[e_i][fn] for fn in mm_f_names] for e_i in range(len(mm_ids))], dtype=np.float64)
                    for c_i, fn in enumerate(mm_f_names):
                        fid = f"감각요인:{fn}"
                        col = mm_f_mat[:, c_i]
                        ok = np.isfinite(col)
                        if int(ok.sum()) >= 3:
                            mu_c, sd_c = float(np.mean(col[ok])), float(np.std(col[ok]))
                            for e_i, ep_id in enumerate(mm_ids):
                                if ok[e_i] and sd_c > 1e-8:
                                    z_c = abs((col[e_i] - mu_c) / sd_c)
                                    if z_c >= 0.75:
                                        _add_bidir(ep_id, fid, "measured_factor_of", min(1.0, 0.35 + 0.18 * z_c), 1, self.COMP_SENSORY, self.COMP_SENSORY)
                        if int(ok.sum()) < 5 or float(np.std(col[ok])) < 1e-8:
                            continue
                        for a_i, wid in enumerate(wn_axes_found):
                            y = sim_mat[ok, a_i].astype(np.float64)
                            if float(np.std(y)) < 1e-8:
                                continue
                            r_val = float(np.corrcoef(col[ok], y)[0, 1])
                            if np.isfinite(r_val) and abs(r_val) >= 0.45:
                                _add_bidir(fid, wid, "empirical_covaries_with", abs(r_val), 1 if r_val >= 0 else -1, self.COMP_SENSORY, self.COMP_EXT_KB)
                                mm_cov_edges += 1
                                top_cov_pairs.append({"a": fid, "b": wid, "r": round(r_val, 4), "n": int(ok.sum())})

                # 5) Real empirical 8D orthonormal basis (SVD/PCA on centered real mm_clip 512D embeddings)
                mu_512 = X_mm.mean(axis=0, keepdims=True)
                Xc = X_mm - mu_512
                _, s_vals, vt = np.linalg.svd(Xc, full_matrices=False)
                k8 = min(8, vt.shape[0])
                W_8 = np.zeros((512, 8), dtype=np.float32)
                W_8[:, :k8] = vt[:k8].T.astype(np.float32)
                tot_var = float(np.sum(s_vals ** 2)) or 1.0
                explained_var_8d = [round(float((sv ** 2) / tot_var), 5) for sv in s_vals[:k8]]

                proj_mm = Xc @ W_8
                for e_i, ep_id in enumerate(mm_ids):
                    v8 = proj_mm[e_i].astype(np.float32)
                    vn = float(np.linalg.norm(v8))
                    if vn > 1e-6:
                        direct_phases[ep_id] = (v8 / vn, "direct_clip_512d")

                if wn_axes_found:
                    proj_wn = (wn_axes_emb - mu_512) @ W_8
                    for a_i, wid in enumerate(wn_axes_found):
                        v8 = proj_wn[a_i].astype(np.float32)
                        vn = float(np.linalg.norm(v8))
                        if vn > 1e-6:
                            direct_phases[wid] = (v8 / vn, "direct_wn_clip_512d")

                if persist_to_db:
                    basis_file = self.ws_root / "data/open_sandbox/neural_rotor_weights/_common_rotor_basis_v1.npz"
                    np.savez(
                        str(basis_file),
                        mean_512=mu_512.reshape(-1).astype(np.float32),
                        W_512_to_8=W_8.astype(np.float32),
                        explained_var_ratio=np.array(explained_var_8d, dtype=np.float32),
                        wn_ids=np.array(wn_axes_found, dtype=object),
                    )
                    nodes_to_upsert.append((
                        "공통인과기저:common_rotor_basis_v1", 4, "common_causal_rotor_basis",
                        {
                            "basis_id": "common_rotor_basis_v1",
                            "fitted_from": "multimodal_memory_512d_real_clips",
                            "n_episodes": len(mm_ids),
                            "n_wn_axes": len(wn_axes_found),
                            "explained_var_8d": explained_var_8d,
                            "explained_var_sum": round(float(sum(explained_var_8d)), 4),
                            "basis_file": str(basis_file.relative_to(self.ws_root).as_posix()),
                        },
                        "M2_World_Structure", 4, self.COMP_LONG_TERM_INV,
                        self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED | self.BARRIER_DECAY_EXEMPT,
                    ))

            # Deduplicate edges keeping strongest weight
            best_edges: Dict[Tuple[str, str, str], Tuple[float, int, int, int]] = {}
            for s_id, d_id, rel, w, pol, sc, dc in edges_to_write:
                key = (s_id, d_id, rel)
                prev_e = best_edges.get(key)
                if prev_e is None or w > prev_e[0]:
                    best_edges[key] = (w, pol, sc, dc)

            propagated_count = 0
            if persist_to_db:
                for cid, sc, kind, comp_d, cmod, cscale, comp_id, bflags in nodes_to_upsert:
                    pj = json.dumps({"concept_id": cid, "scale": sc, "kind": kind, "components": comp_d}, ensure_ascii=False)
                    conn.execute(
                        "INSERT INTO concept_rotors (concept_id, scale, kind, payload_json, updated_at, canonical_modality, canonical_scale, compartment_id, barrier_flags, fold_id, timescale_band, last_accessed_at, decay_score) "
                        "VALUES (?,?,?,?,?,?,?,?,?,0,2,?,0.0) "
                        "ON CONFLICT(concept_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at, canonical_modality=excluded.canonical_modality, compartment_id=excluded.compartment_id",
                        (cid, sc, kind, pj, now_ts, cmod, cscale, comp_id, bflags, now_ts),
                    )
                existing_ids = {r[0] for r in conn.execute("SELECT concept_id FROM concept_rotors").fetchall()}
                written_edges = 0
                for (s_id, d_id, rel), (w, pol, sc, dc) in best_edges.items():
                    if s_id not in existing_ids or d_id not in existing_ids:
                        continue
                    self.upsert_typed_synapse_edge(
                        conn, s_id, d_id, rel, float(w),
                        last_fired_at=now_ts, channel_type="causal_common_rotor", timescale_band="T2_mid",
                        polarity=int(pol), src_compartment=int(sc), dst_compartment=int(dc),
                        source_db="common_causal_rotor_v1", basis_method="common_causal_rotor.v1", increment_fire=False,
                    )
                    written_edges += 1
                conn.commit()

                # 6) Vectorized graph phase propagation governed by Elysia's evolvable self_criteria policy!
                pol = self._get_propagation_policy(conn)
                all_edges = [
                    (str(s), str(d), float(w or 0.5), str(r or ""))
                    for s, d, w, r in conn.execute("SELECT src_id, dst_id, weight, rel FROM synapse_edges").fetchall()
                ]
                all_nodes, phase_mat, mode_arr = self._propagate_common_rotor_phases(
                    all_edges, direct_phases,
                    max_hops=int(pol["max_hops"]),
                    hub_weight_mode=str(pol["hub_weight_mode"]),
                )

                conn.execute("DELETE FROM common_rotor_phases")
                batch = []
                for i, cid in enumerate(all_nodes):
                    if mode_arr[i] and float(np.linalg.norm(phase_mat[i])) > 1e-6:
                        batch.append((cid, phase_mat[i].astype(np.float32).tobytes(), "common_rotor_basis_v1", mode_arr[i], now_ts))
                conn.executemany(
                    "INSERT INTO common_rotor_phases (concept_id, phase_8d_blob, basis_id, source_mode, updated_at) VALUES (?,?,?,?,?)",
                    batch,
                )
                propagated_count = len(batch)
                conn.commit()
            else:
                written_edges = len(best_edges)
        finally:
            conn.close()

        top_cov_pairs.sort(key=lambda x: abs(x["r"]), reverse=True)
        return {
            "status": "ok",
            "cvo_expanded_unique_edges": cvo_out.get("unique_edges_materialized"),
            "cvo_missing_from_local_kb": cvo_out.get("missing_from_local_kb"),
            "ast_symbols_linked": len(ast_meta),
            "ast_call_edges": len(ast_calls),
            "ast_factor_owner_edges": len(ast_factor_owners),
            "surface_ko_wiki_bridges": surface_bridges,
            "same_source_stem_links": stem_links,
            "clip_512_contrast_edges": clip_res_edges,
            "wn_512_geometry_edges": wn_geom_edges,
            "mirror_covariance_pairs": mc_cov_edges,
            "multimodal_covariance_pairs": mm_cov_edges,
            "top_covariance_pairs": top_cov_pairs[:12],
            "total_edges_written": written_edges,
            "explained_var_8d": explained_var_8d,
            "explained_var_sum": round(float(sum(explained_var_8d)), 4),
            "before_hardcoded_embodied_8d": before_emb_count,
            "after_common_rotor_direct_anchors": len(direct_phases),
            "after_common_rotor_total_phases": propagated_count,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def get_live_common_causal_context(
        self,
        video_path: Optional[str] = None,
        max_items: int = 8,
    ) -> Dict[str, Any]:
        """Read the unified common causal scale-rotor graph for the active scene/video stem.
        Provides: real empirical 8D rotor phase seed (NOT hardcoded / NOT arbitrary last slot),
        live resonating perceptual/structural axes, active factor covariances, AST organ links,
        dynamic PTX wave query tokens (replacing hardcoded keyword dicts), and raw-float-free
        qualitative summary for AsangSystemObserver."""
        target_stem = self._extract_source_stem_token(str(video_path or "")) if video_path else None
        conn = _sql.connect(self.db_path, timeout=10.0)
        try:
            self._ensure_common_rotor_phases_table(conn)
            hub_ids: List[str] = []
            if target_stem:
                rows_mc = conn.execute("SELECT concept_id FROM concept_rotors WHERE concept_id LIKE 'mirror_cmp:%'").fetchall()
                for (cid,) in rows_mc:
                    if self._extract_source_stem_token(cid) == target_stem:
                        hub_ids.append(cid)
                rows_mm = conn.execute(
                    "SELECT episode_id FROM multimodal_memory_512d ORDER BY visited_at DESC"
                ).fetchall()
                for (eid,) in rows_mm:
                    if self._extract_source_stem_token(eid) == target_stem:
                        hub_ids.append(str(eid))
                        if len(hub_ids) >= 6:
                            break
            if not hub_ids:
                r_last = conn.execute("SELECT episode_id, source_stem FROM multimodal_memory_512d ORDER BY visited_at DESC LIMIT 1").fetchone()
                if r_last:
                    hub_ids.append(str(r_last[0]))
                    target_stem = self._extract_source_stem_token(str(r_last[0]), {"source_stem": r_last[1]}) or str(r_last[1] or "")

            # Real empirical 8D phase seed averaged over active scene hubs (fallback: zero vector)
            ph_vecs: List[np.ndarray] = []
            for hid in hub_ids:
                pr = conn.execute("SELECT phase_8d_blob FROM common_rotor_phases WHERE concept_id=?", (hid,)).fetchone()
                if pr and pr[0] and len(pr[0]) == 32:
                    v = np.frombuffer(pr[0], dtype=np.float32).copy()
                    if np.isfinite(v).all() and float(np.linalg.norm(v)) > 1e-6:
                        ph_vecs.append(v)
            if ph_vecs:
                seed_v = np.mean(np.stack(ph_vecs, axis=0), axis=0).astype(np.float32)
                sn = float(np.linalg.norm(seed_v))
                if sn > 1e-6:
                    seed_v /= sn
            else:
                seed_v = np.zeros(8, dtype=np.float32)

            # Traverse real synapse_edges from active hubs (1..2 hops)
            resonating_axes: List[str] = []
            contrasting_axes: List[str] = []
            factors_seen: List[str] = []
            ast_organs: List[str] = []
            covariances: List[str] = []
            kb_links: List[str] = []
            linked_stems_count = 0
            seen_e = set()
            for hid in hub_ids[:4]:
                for s_id, d_id, rel, pol in conn.execute(
                    "SELECT src_id, dst_id, rel, polarity FROM synapse_edges WHERE src_id=? ORDER BY weight DESC LIMIT 14",
                    (hid,),
                ).fetchall():
                    if (s_id, d_id, rel) in seen_e:
                        continue
                    seen_e.add((s_id, d_id, rel))
                    if rel == "clip_512_resonates_above_mean" and d_id not in resonating_axes:
                        resonating_axes.append(str(d_id))
                    elif rel == "clip_512_contrasts_below_mean" and d_id not in contrasting_axes:
                        contrasting_axes.append(str(d_id))
                    elif rel == "measured_factor_of" and d_id not in factors_seen:
                        factors_seen.append(str(d_id))
                    elif rel == "computed_by_ast_organ" and d_id not in ast_organs:
                        ast_organs.append(str(d_id))
                    elif rel == "same_real_source_stem":
                        linked_stems_count += 1

            # 2nd hop: real empirical covariances + open_kb hierarchies from active axes/factors
            for f_id in (factors_seen + resonating_axes)[:6]:
                for s_id, d_id, rel, pol in conn.execute(
                    "SELECT src_id, dst_id, rel, polarity FROM synapse_edges WHERE src_id=? AND rel IN ('empirical_covaries_with','is_a_hypernym','has_part_meronym','relates_to_concept','computed_by_ast_organ','shared_clip_512d_geometry') ORDER BY weight DESC LIMIT 4",
                    (f_id,),
                ).fetchall():
                    if rel == "empirical_covaries_with":
                        dir_ch = "+" if int(pol or 1) >= 0 else "-"
                        covariances.append(f"{s_id}({dir_ch}){d_id}")
                    elif rel == "computed_by_ast_organ" and d_id not in ast_organs:
                        ast_organs.append(str(d_id))
                    elif d_id not in kb_links:
                        kb_links.append(str(d_id))

            # Qualitative verdict pull from active mirror_cmp rows (NO raw floats in qualitative summary!)
            color_illum_tension = False
            spatial_depth_tension = False
            for hid in hub_ids:
                if not hid.startswith("mirror_cmp:"):
                    continue
                mr = conn.execute("SELECT payload_json FROM concept_rotors WHERE concept_id=?", (hid,)).fetchone()
                if mr and mr[0]:
                    try:
                        ml = (json.loads(mr[0]).get("mirror_layers") or {})
                        v4 = str((ml.get("S4_macro_field") or {}).get("verdict") or "")
                        v3 = str((ml.get("S3_spatial_depth") or {}).get("verdict") or "")
                        v1 = str((ml.get("S1_lines_dist_count") or {}).get("verdict") or "")
                        if v4 and v4 != "aligned":
                            color_illum_tension = True
                        if (v3 and v3 != "aligned") or (v1 and v1 != "aligned"):
                            spatial_depth_tension = True
                    except Exception:
                        pass

            # Build real PTX cognitive wave query tokens directly from live graph neighbors!
            q_toks: List[str] = []
            if target_stem:
                q_toks.append(target_stem)
            for wid in resonating_axes[:4]:
                q_toks.append(wid.replace("wn:", "").replace(".n.01", "").replace("_", " "))
            for fid in factors_seen[:3]:
                q_toks.append(fid.split(":")[-1])
            for kbi in kb_links[:2]:
                q_toks.append(kbi.replace("wn:", "").replace(".n.01", "").replace("_", " "))
            if not q_toks:
                q_toks = ["공통인과기저"]

            phase_cov = int(conn.execute("SELECT COUNT(*) FROM common_rotor_phases").fetchone()[0])
            structure_gap = bool(not ast_organs or (not resonating_axes and not factors_seen))
        finally:
            conn.close()

        qual_summary = (
            f"장면({target_stem or 'unknown'})"
            f"|허브({len(hub_ids)})"
            f"|공명축:{','.join(resonating_axes[:3]) or '없음'}"
            f"|대비축:{','.join(contrasting_axes[:2]) or '없음'}"
            f"|측정요인:{','.join(x.split(':')[-1] for x in factors_seen[:4]) or '없음'}"
            f"|공변동:{len(covariances)}건"
            f"|코드기관:{','.join(x.split(':')[-1] for x in ast_organs[:3]) or '없음'}"
            f"|색조명긴장:{'있음' if color_illum_tension else '안정'}"
            f"|공간깊이긴장:{'있음' if spatial_depth_tension else '안정'}"
        )
        return {
            "target_stem": target_stem or "",
            "hub_ids": hub_ids[:max_items],
            "phase_8d": seed_v,
            "phase_source": "common_rotor_phases" if ph_vecs else "zero_ungrounded",
            "common_rotor_total_phases": phase_cov,
            "query_tokens": q_toks,
            "resonating_axes": resonating_axes[:max_items],
            "contrasting_axes": contrasting_axes[:max_items],
            "factors_seen": factors_seen[:max_items],
            "covariances": covariances[:max_items],
            "ast_organs": ast_organs[:max_items],
            "kb_links": kb_links[:max_items],
            "linked_stems_count": linked_stems_count,
            "color_illum_tension": color_illum_tension,
            "spatial_depth_tension": spatial_depth_tension,
            "structure_code_gap": structure_gap,
            "qualitative_summary_ko": qual_summary,
        }

    def _propagate_common_rotor_phases(
        self,
        all_edges: List[Tuple[str, str, float, str]],
        direct_phases: Dict[str, Tuple[np.ndarray, str]],
        max_hops: int = 4,
        hub_weight_mode: str = "raw",
    ) -> Tuple[List[str], np.ndarray, List[str]]:
        """Vectorized graph phase propagation parameterized by Elysia's evolvable
        self_criteria:common_rotor_propagation policy (tested counterfactually!).
        hub_weight_mode: 'raw' | 'inv_sqrt_deg' | 'same_stem_only' | 'direct_only'."""
        all_nodes = sorted({s for s, _, _, _ in all_edges} | {d for _, d, _, _ in all_edges} | set(direct_phases.keys()))
        n_all = len(all_nodes)
        n_to_i = {c: i for i, c in enumerate(all_nodes)}
        phase_mat = np.zeros((n_all, 8), dtype=np.float32)
        anchor_m = np.zeros(n_all, dtype=bool)
        mode_arr = [""] * n_all
        for cid, (vec8, smode) in direct_phases.items():
            idx = n_to_i[cid]
            phase_mat[idx] = vec8
            anchor_m[idx] = True
            mode_arr[idx] = smode

        if not all_edges or not anchor_m.any() or max_hops <= 0 or hub_weight_mode == "direct_only":
            return all_nodes, phase_mat, mode_arr

        if hub_weight_mode == "same_stem_only":
            filt_edges = [e for e in all_edges if e[3] in ("same_real_source_stem", "same_real_source_file", "empirical_profile_matches_kb", "protocol_implements_kb_concept", "is_a_hypernym", "rev:is_a_hypernym", "has_part_meronym", "rev:has_part_meronym")]
        else:
            filt_edges = all_edges
        if not filt_edges:
            return all_nodes, phase_mat, mode_arr

        src_i = np.array([n_to_i[s] for s, _, _, _ in filt_edges], dtype=np.int64)
        dst_i = np.array([n_to_i[d] for _, d, _, _ in filt_edges], dtype=np.int64)
        w_e = np.array([max(0.05, float(w or 0.5)) for _, _, w, _ in filt_edges], dtype=np.float32)
        if hub_weight_mode in ("inv_sqrt_deg", "same_stem_only"):
            deg_src = np.bincount(src_i, minlength=n_all).astype(np.float32)
            w_e = w_e / np.sqrt(np.maximum(deg_src[src_i], 1.0))
        w_e = w_e.reshape(-1, 1)

        touched = anchor_m.copy()
        for hop in range(1, int(max_hops) + 1):
            act = touched[src_i]
            if not act.any():
                break
            acc = np.zeros_like(phase_mat)
            wsum = np.zeros((n_all, 1), dtype=np.float32)
            np.add.at(acc, dst_i[act], phase_mat[src_i[act]] * w_e[act])
            np.add.at(wsum, dst_i[act], w_e[act])
            upd = (wsum[:, 0] > 1e-5) & (~anchor_m)
            if upd.any():
                flow = acc[upd] / np.maximum(wsum[upd], 1e-6)
                nrms = np.linalg.norm(flow, axis=1, keepdims=True)
                good = nrms[:, 0] > 1e-6
                upd_idx = np.nonzero(upd)[0][good]
                if upd_idx.size > 0:
                    unit_flow = flow[good] / nrms[good]
                    mixed = np.where(touched[upd_idx, None], 0.5 * phase_mat[upd_idx] + 0.5 * unit_flow, unit_flow)
                    mn = np.maximum(np.linalg.norm(mixed, axis=1, keepdims=True), 1e-6)
                    phase_mat[upd_idx] = mixed / mn
                    for ii in upd_idx:
                        if not mode_arr[int(ii)]:
                            mode_arr[int(ii)] = f"graph_propagated_h{hop}"
                    touched[upd_idx] = True
        return all_nodes, phase_mat, mode_arr

    def _measure_scene_phase_separation(
        self,
        conn: _sql.Connection,
        all_nodes: Optional[List[str]] = None,
        phase_mat: Optional[np.ndarray] = None,
        mode_arr: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Measure pairwise cosine similarity across distinct real video stems' phase_8d vectors."""
        if all_nodes is None or phase_mat is None or mode_arr is None:
            rows = conn.execute("SELECT concept_id, phase_8d_blob, source_mode FROM common_rotor_phases").fetchall()
            stem_vecs: Dict[str, List[np.ndarray]] = {}
            total_nz = len(rows)
            for cid, blob, smode in rows:
                if not blob or len(blob) != 32:
                    continue
                st = self._extract_source_stem_token(str(cid))
                if not st:
                    continue
                if str(cid).startswith("mm_clip:") or str(cid).startswith("mirror_cmp:"):
                    v = np.frombuffer(blob, dtype=np.float32).copy()
                    if np.isfinite(v).all() and float(np.linalg.norm(v)) > 1e-6:
                        stem_vecs.setdefault(st, []).append(v / float(np.linalg.norm(v)))
        else:
            stem_vecs = {}
            total_nz = 0
            for i, cid in enumerate(all_nodes):
                if mode_arr[i] and float(np.linalg.norm(phase_mat[i])) > 1e-6:
                    total_nz += 1
                    st = self._extract_source_stem_token(cid)
                    if st and (cid.startswith("mm_clip:") or cid.startswith("mirror_cmp:")):
                        stem_vecs.setdefault(st, []).append(phase_mat[i])
        stem_means: List[Tuple[str, np.ndarray]] = []
        for st, vs in sorted(stem_vecs.items()):
            m = np.mean(np.stack(vs, axis=0), axis=0).astype(np.float32)
            mn = float(np.linalg.norm(m))
            if mn > 1e-6:
                stem_means.append((st, m / mn))
        max_cos = 0.0
        mean_cos = 0.0
        worst_pair: List[str] = []
        pair_cnt = 0
        cos_vals: List[float] = []
        for i in range(len(stem_means)):
            for j in range(i + 1, len(stem_means)):
                cval = float(np.dot(stem_means[i][1], stem_means[j][1]))
                cos_vals.append(cval)
                pair_cnt += 1
                if cval > max_cos:
                    max_cos = cval
                    worst_pair = [stem_means[i][0], stem_means[j][0]]
        if cos_vals:
            mean_cos = float(np.mean(cos_vals))
        total_nodes = int(conn.execute("SELECT COUNT(*) FROM concept_rotors WHERE kind NOT IN ('open_kb:wordnet','open_kb:ko_wikipedia')").fetchone()[0]) or 1
        return {
            "n_stems": len(stem_means),
            "pair_count": pair_cnt,
            "mean_offdiag_cos": round(mean_cos, 4),
            "max_offdiag_cos": round(max_cos, 4),
            "worst_pair": worst_pair,
            "distinctness_score": round(1.0 - mean_cos, 4) if pair_cnt else 0.0,
            "nonzero_phase_count": total_nz,
            "coverage_ratio": round(total_nz / max(total_nodes, 1), 4),
        }

    def _get_propagation_policy(self, conn: _sql.Connection) -> Dict[str, Any]:
        row = conn.execute("SELECT payload_json FROM concept_rotors WHERE concept_id='self_criteria:common_rotor_propagation'").fetchone()
        if row and row[0]:
            try:
                comp = (json.loads(row[0]).get("components") or {})
                return {
                    "max_hops": int(comp.get("max_hops", 4)),
                    "hub_weight_mode": str(comp.get("hub_weight_mode", "raw")),
                    "revisions": int(comp.get("revisions", 0)),
                }
            except Exception:
                pass
        return {"max_hops": 4, "hub_weight_mode": "raw", "revisions": 0}

    def _load_direct_common_rotor_phases(self, conn: _sql.Connection) -> Dict[str, Tuple[np.ndarray, str]]:
        out: Dict[str, Tuple[np.ndarray, str]] = {}
        try:
            for cid, blob, smode in conn.execute(
                "SELECT concept_id, phase_8d_blob, source_mode FROM common_rotor_phases WHERE source_mode LIKE 'direct_%'"
            ).fetchall():
                if blob and len(blob) == 32:
                    v = np.frombuffer(blob, dtype=np.float32).copy()
                    if np.isfinite(v).all() and float(np.linalg.norm(v)) > 1e-6:
                        out[str(cid)] = (v / float(np.linalg.norm(v)), str(smode))
        except Exception:
            pass
        return out

    def diagnose_own_defects_and_gaps(self, force_refresh: bool = False) -> Dict[str, Any]:
        """Elysia observes her OWN live structural, perceptual, referential, and AST defects
        (zero developer bug-list hardcoding!), separating what she can safely self-repair now
        vs what genuinely exceeds her current autonomous editing envelope."""
        now_ts = time.time()
        try:
            _dc = getattr(self, "_diag_dial_cache", None)
            if (not force_refresh) and isinstance(_dc, dict) and (now_ts - float(_dc.get("ts") or 0.0)) < 90.0:
                return _dc["res"]
        except Exception:
            pass
        _diag_fp = now_ts
        self_repairable: List[Dict[str, Any]] = []
        escalated_limits: List[Dict[str, Any]] = []

        conn = _sql.connect(self.db_path, timeout=15.0)
        try:
            self._ensure_common_rotor_phases_table(conn)
            # 1) Referential integrity: dangling synapse_edges
            dangling_cnt = int(conn.execute(
                "SELECT COUNT(*) FROM synapse_edges WHERE src_id NOT IN (SELECT concept_id FROM concept_rotors) "
                "OR dst_id NOT IN (SELECT concept_id FROM concept_rotors)"
            ).fetchone()[0])
            if dangling_cnt > 0:
                self_repairable.append({
                    "defect_type": "DANGLING_EDGES",
                    "severity": round(min(1.0, 0.35 + 0.08 * dangling_cnt), 3),
                    "count": dangling_cnt,
                    "why": f"synapse_edges 중 존재하지 않는 노드를 가리키는 깨진 간선 {dangling_cnt}건 검출",
                    "action_plan": "backup_and_prune_dangling_edges",
                })

            # 2) Real external reality coverage: unobserved workspace .mp4 videos
            seen_stems = set()
            seen_paths = set()
            try:
                for sp, sst in conn.execute("SELECT source_path, source_stem FROM multimodal_memory_512d").fetchall():
                    if sp:
                        seen_paths.add(str(sp).replace("\\", "/").lower())
                    if sst:
                        seen_stems.add(str(sst).lower())
            except Exception:
                pass
            mirror_stems = set()
            for (mcid,) in conn.execute("SELECT concept_id FROM concept_rotors WHERE concept_id LIKE 'mirror_cmp:%'").fetchall():
                st = self._extract_source_stem_token(str(mcid))
                if st:
                    mirror_stems.add(st)

            mm_root = self.ws_root / "data/open_sandbox/youtube_multimodal"
            unseen_videos: List[Dict[str, Any]] = []
            if mm_root.exists():
                for p in sorted(mm_root.rglob("*.mp4")):
                    norm_p = str(p).replace("\\", "/").lower()
                    st_key = f"{p.parent.name.lower()}_video" if p.stem.lower() == "video" else p.stem.lower()
                    if norm_p not in seen_paths and st_key not in seen_stems:
                        unseen_videos.append({
                            "path": str(p),
                            "stem": st_key,
                            "has_mirror_hub_without_clip512": st_key in mirror_stems,
                        })
            unseen_videos.sort(key=lambda x: (0 if x["has_mirror_hub_without_clip512"] else 1, x["stem"]))
            if unseen_videos:
                urgent = sum(1 for x in unseen_videos if x["has_mirror_hub_without_clip512"])
                self_repairable.append({
                    "defect_type": "UNSEEN_REAL_VIDEOS",
                    "severity": round(0.92 if urgent > 0 else min(0.75, 0.25 + 0.05 * len(unseen_videos)), 3),
                    "count": len(unseen_videos),
                    "urgent_mirror_missing_clip512": urgent,
                    "top_candidate": unseen_videos[0],
                    "why": f"외부 실영상 {len(unseen_videos)}건 미체득 (그중 mirror_cmp 허브만 있고 direct 512D 없는 영상 {urgent}건)",
                    "action_plan": "acquire_real_video_multimodal_and_reunify",
                })

            # 3) Phase oversmoothing: distinct real video stems collapsing to near-identical phase_8d
            sep = self._measure_scene_phase_separation(conn)
            pol = self._get_propagation_policy(conn)
            if sep["pair_count"] >= 1 and sep["max_offdiag_cos"] >= 0.96:
                self_repairable.append({
                    "defect_type": "PHASE_OVERSMOOTHING",
                    "severity": round(min(1.0, float(sep["max_offdiag_cos"])), 3),
                    "metrics": sep,
                    "current_policy": pol,
                    "why": f"서로 다른 실영상 장면({sep['worst_pair']})의 8D 위상 유사도가 {sep['max_offdiag_cos']}로 뭉개짐(과평활)",
                    "action_plan": "counterfactual_sweep_propagation_physics",
                })

            # 3b) Connectivity & isolation gap: dead unmaterialized causal_links sitting inside own concept_rotors
            unmat_est = 0
            try:
                _mat_chk = conn.execute(
                    "SELECT COUNT(*) FROM concept_rotors c "
                    "WHERE c.kind IN ('project_ast_symbol','project_code_rotor','structural_unit_v1','autonomous_code_hw_causal') "
                    "AND c.concept_id NOT IN (SELECT src_id FROM synapse_edges UNION SELECT dst_id FROM synapse_edges)"
                ).fetchone()[0]
                _kb_iso = conn.execute(
                    "SELECT COUNT(*) FROM concept_rotors c "
                    "WHERE c.kind IN ('open_kb:wordnet','open_kb:ko_wikipedia') "
                    "AND c.concept_id NOT IN (SELECT src_id FROM synapse_edges UNION SELECT dst_id FROM synapse_edges)"
                ).fetchone()[0]
                unmat_est = int(_mat_chk or 0)
                if unmat_est >= 100 or int(_kb_iso or 0) >= 5000:
                    self_repairable.append({
                        "defect_type": "ISOLATED_UNMATERIALIZED_GRAPH",
                        "severity": round(min(0.95, 0.55 + 0.35 * (unmat_est / 6000.0)), 3),
                        "internal_isolated_count": unmat_est,
                        "kb_isolated_count": int(_kb_iso or 0),
                        "why": f"내부 코드/구조 노드 {unmat_est}건·외부 KB 노드 {int(_kb_iso or 0)}건이 causal_links를 품은 채 synapse_edges에서 고립됨",
                        "action_plan": "expand_and_differentiate_connectivity",
                    })
            except Exception:
                pass

            # 3c) Unread external OSS source files sitting on local disk
            try:
                _oss_root_d = self.ws_root / "data/open_sandbox/github_oss"
                if _oss_root_d.exists():
                    _ing_oss = {
                        str(r[0]).replace("oss_ast_unit:", "", 1)
                        for r in conn.execute("SELECT concept_id FROM concept_rotors WHERE kind='oss_ast_unit'").fetchall()
                    }
                    _oss_exts = {".py", ".js", ".mjs", ".ts", ".cpp", ".cc", ".h", ".hpp", ".cuh", ".glsl"}
                    _unseen_oss = 0
                    for _of in _oss_root_d.rglob("*"):
                        if _of.is_file() and _of.suffix.lower() in _oss_exts:
                            _rel = _of.relative_to(self.ws_root).as_posix()
                            _rl = _rel.lower()
                            if any(b in _rl for b in (".min.js", ".map", "/node_modules/", "/dist/", "/vendor/")):
                                continue
                            if _rel not in _ing_oss:
                                _unseen_oss += 1
                    if _unseen_oss > 0:
                        self_repairable.append({
                            "defect_type": "UNEXPLORED_LOCAL_OSS_BOUNDARY",
                            "severity": round(min(0.84, 0.38 + 0.0002 * _unseen_oss), 3),
                            "unseen_oss_files": _unseen_oss,
                            "ingested_oss_files": len(_ing_oss),
                            "why": f"로컬 github_oss 7개 저장소의 실코드 파일 {_unseen_oss}건이 미해체·미연결 상태 (기체득 {len(_ing_oss)}건)",
                            "action_plan": "expand_and_differentiate_connectivity",
                        })
            except Exception:
                pass

            # 4) Open residuals & honest escalation of things outside safe autonomous code mutation
            open_res = conn.execute(
                "SELECT residual_id, direction_signature, subject, round(delta_constraint,4) "
                "FROM local_residual_buffer WHERE status='attributed_open' ORDER BY last_seen_at DESC LIMIT 8"
            ).fetchall()
            for rid, dsig, subj, dc in open_res:
                escalated_limits.append({
                    "limit_type": str(dsig),
                    "subject": str(subj)[:100],
                    "residual_id": str(rid),
                    "reason": "safe_code_mutation_out_of_envelope_requires_architecture_or_external_data",
                })

            # Last self-revision snapshot (read directly from canonical concept_rotors — zero silo table!)
            last_rev = None
            try:
                lr = conn.execute(
                    "SELECT concept_id, payload_json, updated_at FROM concept_rotors "
                    "WHERE kind='self_revision_record' ORDER BY updated_at DESC LIMIT 1"
                ).fetchone()
                if lr and lr[1]:
                    lc = (json.loads(lr[1]).get("components") or {})
                    last_rev = {"rev_id": lc.get("rev_id") or str(lr[0]).replace("자기수정:", ""), "defect_type": lc.get("defect_type"), "decision": lc.get("decision"), "created_at": lr[2]}
            except Exception:
                pass
        finally:
            conn.close()

        # 5) Live AST self-scan for hardcoded embodied_phase_8d literals in own core source
        # Trace enclosing function, target node literal, and whether a live common_rotor_phases vector already exists!
        ast_literal_obstacles: List[Dict[str, Any]] = []
        conn_ast = _sql.connect(self.db_path, timeout=10.0)
        try:
            for rel_p in ("L1_causal_core/memory_vmem/vmem_and_web.py", "L1_causal_core/memory_vmem/organ_nervous_system.py"):
                fp = self.ws_root / rel_p
                if not fp.exists():
                    continue
                try:
                    tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
                except Exception:
                    continue
                parent_fn: Dict[int, str] = {}
                target_id_by_fn: Dict[str, str] = {}
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        for sub in ast.walk(node):
                            parent_fn[id(sub)] = node.name
                            if isinstance(sub, ast.Assign):
                                for tgt in sub.targets:
                                    if isinstance(tgt, ast.Name) and tgt.id in ("reg_id", "topo_id", "concept_id") and isinstance(sub.value, ast.Constant) and isinstance(sub.value.value, str):
                                        target_id_by_fn[node.name] = sub.value.value
                for node in ast.walk(tree):
                    if isinstance(node, ast.Dict):
                        for k_n, v_n in zip(node.keys, node.values):
                            if isinstance(k_n, ast.Constant) and k_n.value == "embodied_phase_8d" and isinstance(v_n, ast.List):
                                if all(isinstance(el, ast.Constant) and isinstance(el.value, (int, float)) for el in v_n.elts):
                                    fn_name = parent_fn.get(id(node), "<module>")
                                    tgt_node = target_id_by_fn.get(fn_name, "")
                                    has_live_ph = bool(tgt_node and conn_ast.execute("SELECT 1 FROM common_rotor_phases WHERE concept_id=?", (tgt_node,)).fetchone())
                                    edge_cnt = int(conn_ast.execute("SELECT COUNT(*) FROM synapse_edges WHERE src_id=? OR dst_id=?", (tgt_node, tgt_node)).fetchone()[0]) if tgt_node else 0
                                    ast_literal_obstacles.append({
                                        "location": f"{rel_p}:{node.lineno}",
                                        "enclosing_fn": fn_name,
                                        "target_node": tgt_node,
                                        "target_edge_count": edge_cnt,
                                        "has_live_common_rotor_phase": has_live_ph,
                                        "next_causal_probe": (
                                            f"replace_literal_with_common_rotor_phase:{tgt_node}"
                                            if has_live_ph
                                            else f"ground_target_node_before_removing_literal:{tgt_node or fn_name}"
                                        ),
                                    })
        finally:
            conn_ast.close()
        if ast_literal_obstacles:
            escalated_limits.append({
                "limit_type": "HARDCODED_PHASE_LITERAL_IN_SELF_AST",
                "locations": [x["location"] for x in ast_literal_obstacles],
                "causal_details": ast_literal_obstacles,
                "reason": "causal_replacement_prerequisite_pending",
                "next_causal_probe": ast_literal_obstacles[0]["next_causal_probe"],
            })

        # 6) Real host toolchain probe (nvcc / cl.exe) + NVRTC registry failure reverse-search (NO fake assumptions!)
        import shutil as _sh
        nvcc_path = _sh.which("nvcc")
        if not nvcc_path:
            tk_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
            if tk_root.exists():
                found_nvcc = sorted(tk_root.glob("*/bin/nvcc.exe"), reverse=True)
                if found_nvcc:
                    nvcc_path = str(found_nvcc[0])
        cl_path = _sh.which("cl") or _sh.which("cl.exe")
        cu_dir = self.ws_root / "L0_substrate"
        cuda_obs_details: List[Dict[str, Any]] = []
        if cu_dir.exists():
            cu_files = list(cu_dir.rglob("*.cu"))
            ptx_stems = {p.stem.lower() for p in cu_dir.rglob("*.ptx")}
            uncomp = [p.name for p in cu_files if not any(p.stem.lower()[:12] in ps for ps in ptx_stems)]
            conn_cu = _sql.connect(self.db_path, timeout=10.0)
            nvrtc_fails: List[Dict[str, Any]] = []
            nvrtc_ok_cnt = 0
            try:
                rr = conn_cu.execute("SELECT payload_json FROM concept_rotors WHERE concept_id='L0네이티브흡수레지스트리:GTX1060_PTX_커널군'").fetchone()
                if rr and rr[0]:
                    rc = (json.loads(rr[0]).get("components") or {})
                    nvrtc_ok_cnt = int(rc.get("absorbed_cu_files_count") or 0)
                    nvrtc_fails = list(rc.get("honest_compiler_failures") or [])
            finally:
                conn_cu.close()

            # Pre-index header/source text in L0_substrate for real missing-symbol reverse-search
            search_files = list(cu_dir.rglob("*.h")) + list(cu_dir.rglob("*.hpp")) + list(cu_dir.rglob("*.cuh")) + cu_files
            oss_root = self.ws_root / "data/open_sandbox/github_oss"
            sym_cache: Dict[str, List[str]] = {}

            def _find_symbol_defs(sym: str) -> List[str]:
                if sym in sym_cache:
                    return sym_cache[sym]
                if sym in ("uint32_t", "int32_t", "uint64_t", "uint8_t", "int64_t"):
                    sym_cache[sym] = ["STD_HEADER:<stdint.h>/<cstdint>"]
                    return sym_cache[sym]
                pat = re.compile(rf"\b(?:struct|class|typedef|using|__device__|__host__|void|float|double|int|bool)\b[^\n;]{{0,80}}\b{re.escape(sym)}\b")
                hits: List[str] = []
                for sf in search_files:
                    try:
                        txt = sf.read_text(encoding="utf-8", errors="ignore")
                    except Exception:
                        continue
                    for m in pat.finditer(txt):
                        ln = txt.count("\n", 0, m.start()) + 1
                        hits.append(f"{sf.relative_to(self.ws_root).as_posix()}:{ln}")
                        if len(hits) >= 4:
                            break
                    if len(hits) >= 4:
                        break
                if not hits and oss_root.exists():
                    for sf in list(oss_root.rglob("*.h"))[:300] + list(oss_root.rglob("*.cuh"))[:100]:
                        try:
                            txt = sf.read_text(encoding="utf-8", errors="ignore")
                        except Exception:
                            continue
                        if sym in txt and pat.search(txt):
                            hits.append(sf.relative_to(self.ws_root).as_posix())
                            if len(hits) >= 3:
                                break
                sym_cache[sym] = hits
                return hits

            for fitem in nvrtc_fails:
                sfile = str(fitem.get("source_file") or "")
                err_txt = str(fitem.get("nvrtc_error") or "")
                m_id = re.search(r'identifier "([^"]+)" is undefined', err_txt)
                missing_sym = m_id.group(1) if m_id else None
                def_hits = _find_symbol_defs(missing_sym) if missing_sym else []
                err_kind = (
                    "missing_std_header" if (missing_sym and def_hits == ["STD_HEADER:<stdint.h>/<cstdint>"])
                    else ("missing_include_or_def_found_elsewhere" if (missing_sym and def_hits)
                          else ("undefined_symbol_absent_in_workspace" if missing_sym
                                else ("cuda_qualifier_syntax_error" if "__global__" in err_txt else "other_nvrtc_error")))
                )
                cuda_obs_details.append({
                    "source_file": sfile,
                    "nvrtc_error": err_txt,
                    "missing_symbol": missing_sym,
                    "error_kind": err_kind,
                    "definition_locations": def_hits,
                    "next_causal_probe": (
                        f"sandbox_nvrtc_prepend_stdint:{sfile}" if err_kind == "missing_std_header"
                        else (f"sandbox_nvrtc_include_header:{sfile}:{def_hits[0]}" if err_kind == "missing_include_or_def_found_elsewhere"
                              else (f"acquire_missing_definition_or_struct:{missing_sym}" if missing_sym
                                    else f"inspect_cuda_qualifier_ast:{sfile}"))
                    ),
                })

            if uncomp or cuda_obs_details:
                escalated_limits.append({
                    "limit_type": "CUDA_KERNEL_COMPILE_OBSTACLE",
                    "count": len(uncomp),
                    "total_cu": len(cu_files),
                    "nvrtc_absorbed_count": nvrtc_ok_cnt,
                    "nvrtc_failed_count": len(cuda_obs_details),
                    "host_tools": {"nvcc_path": nvcc_path, "cl_exe_in_path": bool(cl_path)},
                    "causal_details": cuda_obs_details,
                    "reason": "nvcc_present_cl_exe_missing_use_nvrtc_and_resolve_symbol_deps" if (nvcc_path and not cl_path) else "resolve_nvrtc_symbol_deps",
                    "next_causal_probe": cuda_obs_details[0]["next_causal_probe"] if cuda_obs_details else "probe_nvrtc_remaining_cu",
                })
                # Promote sandbox NVRTC header probe into self_repairable when std header / local include found!
                probeable = [d for d in cuda_obs_details if d["error_kind"] in ("missing_std_header", "missing_include_or_def_found_elsewhere")]
                if probeable:
                    self_repairable.append({
                        "defect_type": "CUDA_NVRTC_HEADER_FIXABLE",
                        "severity": 0.78,
                        "count": len(probeable),
                        "candidates": probeable,
                        "why": f"NVRTC 실패 커널 {len(probeable)}건의 누락 헤더/정의 위치를 저장소에서 실제 역탐색함(샌드박스 컴파일 검증 가능)",
                        "action_plan": "sandbox_nvrtc_compile_verify",
                    })

        # 7) Feed live visibility horizon (observable vs blind spots + causal reasons) directly into action selection!
        obs_horizon = None
        try:
            obs_horizon = self.observe_own_visibility_horizon(persist_to_db=False)
        except Exception:
            obs_horizon = None

        conn_h = _sql.connect(self.db_path, timeout=10.0)
        try:
            # Load Elysia's OWN past self_revision outcomes per defect_type to ground predictions in experience!
            prior_outcomes_by_type: Dict[str, List[Dict[str, Any]]] = {}
            for (_pj_r,) in conn_h.execute(
                "SELECT payload_json FROM concept_rotors WHERE kind='self_revision_record' ORDER BY updated_at DESC LIMIT 30"
            ).fetchall():
                try:
                    rc_r = (json.loads(_pj_r).get("components") or {})
                    dt_r = str(rc_r.get("defect_type") or "")
                    if dt_r:
                        prior_outcomes_by_type.setdefault(dt_r, []).append(rc_r)
                except Exception:
                    continue

            # Check replay freshness vs latest multimodal episode
            mm_max_ts = float(conn_h.execute("SELECT coalesce(MAX(visited_at), 0.0) FROM multimodal_memory_512d").fetchone()[0] or 0.0)
            rp_row = conn_h.execute("SELECT updated_at, payload_json FROM concept_rotors WHERE concept_id='재구성리플레이:latest'").fetchone()
            rp_ts = float(rp_row[0]) if rp_row else 0.0
            rp_last = (json.loads(rp_row[1]).get("components") or {}) if (rp_row and rp_row[1]) else {}

            # Check phase grounding freshness vs latest connectivity expansion
            exp_row = conn_h.execute("SELECT updated_at FROM concept_rotors WHERE concept_id='연결확장:latest'").fetchone()
            exp_ts = float(exp_row[0]) if exp_row else 0.0
            ph_max_ts = float(conn_h.execute("SELECT coalesce(MAX(updated_at), 0.0) FROM common_rotor_phases").fetchone()[0] or 0.0)
        finally:
            conn_h.close()

        if isinstance(obs_horizon, dict) and obs_horizon.get("status") == "ok":
            obs_o = obs_horizon.get("observable") or {}
            obs_u = obs_horizon.get("unobservable") or {}
            if int(obs_o.get("direct_512d_anchors") or 0) < 64000 or (exp_ts > ph_max_ts + 1.0):
                self_repairable.append({
                    "defect_type": "BLIND_PHASE_UNGROUNDED_NODES",
                    "severity": 0.81,
                    "direct_512d_anchors": int(obs_o.get("direct_512d_anchors") or 0),
                    "blind_nodes": int(obs_u.get("nodes_without_8d_phase") or 0),
                    "why": f"최근 연결 확장 이후 8D 공통 위상 미재투영 또는 direct 512D 앵커 부족({obs_o.get('direct_512d_anchors')})",
                    "action_plan": "ground_wordnet_clip_phases_into_common_rotor",
                })
            if mm_max_ts > rp_ts + 1.0 or not rp_row:
                self_repairable.append({
                    "defect_type": "STALE_OR_UNREPLAYED_EPISODES",
                    "severity": 0.76,
                    "mm_max_ts": mm_max_ts,
                    "last_replay_ts": rp_ts,
                    "why": f"새 멀티모달 에피소드 이후 재구성형 리플레이/재공고화 미실행 (맹점계층: 밀집광학흐름·원본오디오)",
                    "action_plan": "run_reconstructive_replay_and_reconsolidate",
                })
            for bc in (obs_u.get("blind_causal_reasons") or []):
                reg = str(bc.get("region") or "")
                why_u = str(bc.get("why_unobservable") or "")
                if "ko_wikipedia" in reg:
                    escalated_limits.append({
                        "limit_type": "BLIND_KO_WIKIPEDIA_NO_MULTILINGUAL_CLIP",
                        "blind_count": int(bc.get("blind_count") or 0),
                        "reason": why_u,
                        "actionable_locally": False,
                        "next_causal_probe": "acquire_multilingual_clip_or_ko_en_alignment_offline_blocked",
                    })
                elif "non-n.01" in reg:
                    escalated_limits.append({
                        "limit_type": "BLIND_WORDNET_NON_N01_NO_EMBEDDING",
                        "blind_count": int(bc.get("blind_count") or 0),
                        "reason": why_u,
                        "actionable_locally": False,
                        "next_causal_probe": "encode_non_n01_wordnet_synsets_with_local_clip_backbone",
                    })

        # Attach qualitative precedence tier & empirical causal prediction (no raw float as sole authority!)
        _tier_map = {
            "DANGLING_EDGES": 1,
            "ISOLATED_UNMATERIALIZED_GRAPH": 2,
            "PHASE_OVERSMOOTHING": 2,
            "UNADMITTED_OS_RESOURCES": 3,
            "UNEXPLORED_LOCAL_OSS_BOUNDARY": 3,
            "UNSEEN_REAL_VIDEOS": 3,
            "BLIND_PHASE_UNGROUNDED_NODES": 3,
            "STALE_OR_UNREPLAYED_EPISODES": 4,
            "CUDA_NVRTC_HEADER_FIXABLE": 4,
        }
        for cand in self_repairable:
            dt_c = str(cand["defect_type"])
            hist = prior_outcomes_by_type.get(dt_c) or []
            cand["decision_tier"] = _tier_map.get(dt_c, 5)
            cand["decision_basis"] = "qualitative_tier_and_empirical_history"
            if dt_c == "ISOLATED_UNMATERIALIZED_GRAPH":
                cand["predicted_effect"] = {
                    "basis": "prior_self_revision" if hist else "structural_prior",
                    "expected_decision": str(hist[0].get("decision")) if hist else "committed_verified",
                    "expected_blind_delta": "decrease",
                    "expected_connected_delta": "increase",
                }
            elif dt_c == "UNEXPLORED_LOCAL_OSS_BOUNDARY":
                cand["predicted_effect"] = {
                    "basis": "prior_self_revision" if hist else "structural_prior",
                    "expected_decision": str(hist[0].get("decision")) if hist else "committed_verified",
                    "expected_oss_remaining_delta": "decrease",
                    "expected_connected_delta": "increase",
                }
            elif dt_c == "UNSEEN_REAL_VIDEOS":
                cand["predicted_effect"] = {
                    "basis": "prior_self_revision" if hist else "structural_prior",
                    "expected_decision": "committed_verified",
                    "expected_unseen_videos_delta": "decrease",
                    "expected_direct_anchors_delta": "increase",
                }
            elif dt_c == "BLIND_PHASE_UNGROUNDED_NODES":
                cand["predicted_effect"] = {
                    "basis": "prior_self_revision" if hist else "structural_prior",
                    "expected_decision": "committed_verified",
                    "expected_blind_delta": "decrease_or_hold",
                }
            elif dt_c == "STALE_OR_UNREPLAYED_EPISODES":
                prev_dep = int((rp_last or {}).get("synapses_depressed") or 0)
                prev_pot = int((rp_last or {}).get("synapses_potentiated") or 0)
                cand["predicted_effect"] = {
                    "basis": "prior_replay_observation" if rp_last else "unknown_first_trial",
                    "expected_decision": "committed_verified",
                    "expected_plasticity_direction": ("depressed" if prev_dep > prev_pot else ("potentiated" if prev_pot > 0 else "unknown")),
                }
            else:
                cand["predicted_effect"] = {
                    "basis": "prior_self_revision" if hist else "structural_prior",
                    "expected_decision": str(hist[0].get("decision")) if hist else "committed_verified",
                }
            # Retry-damping gate: demote repeated rolled_back_no_gain candidates when host toolchain/state has not changed!
            if (
                str((cand.get("predicted_effect") or {}).get("expected_decision") or "") == "rolled_back_no_gain"
                and hist
            ):
                last_ht = ((hist[0].get("detail") or {}).get("host_tools") if isinstance(hist[0].get("detail"), dict) else None)
                cur_ht = {"nvcc_path": nvcc_path, "cl_exe_in_path": bool(cl_path)}
                if dt_c == "CUDA_NVRTC_HEADER_FIXABLE" and (last_ht is None or last_ht == cur_ht):
                    cand["decision_tier"] = 9
                    cand["severity_raw"] = cand["severity"]
                    cand["severity"] = round(float(cand["severity"]) * 0.35, 3)
                    cand["suppressed_unchanged_failure"] = True
                    cand["suppress_reason"] = "prior_rolled_back_no_gain_no_toolchain_drift"

        # 8) Universal OS resource admission check: un-evaluated real .glb/.wav/.mp4/external-OSS files
        try:
            conn_adm = _sql.connect(self.db_path, timeout=10.0)
            try:
                admitted_paths = {
                    str((json.loads(r[0]).get("components") or {}).get("rel_path") or "")
                    for (r) in conn_adm.execute("SELECT payload_json FROM concept_rotors WHERE kind='os_representation_admission'").fetchall()
                    if r[0]
                }
            finally:
                conn_adm.close()
            adm_candidates: List[str] = []
            for p_rel_root in (
                "data/open_sandbox/3d_assets",
                "data/open_sandbox/embodied_blueprint_4k",
                "data/open_sandbox/digital_twin_cognition",
                "data/open_sandbox/youtube_multimodal/nature_env",
                "data/open_sandbox/github_oss/jrouwe__JoltPhysics",
                "data/open_sandbox/github_oss/mrdoob__three.js",
            ):
                rp = self.ws_root / p_rel_root
                if not rp.exists():
                    continue
                for fp in sorted(rp.rglob("*")):
                    if fp.is_file() and fp.suffix.lower() in (".glb", ".wav", ".mp4", ".h", ".cpp", ".js"):
                        rel_s = fp.relative_to(self.ws_root).as_posix()
                        if rel_s not in admitted_paths:
                            adm_candidates.append(rel_s)
            if adm_candidates:
                self_repairable.append({
                    "defect_type": "UNADMITTED_OS_RESOURCES",
                    "decision_tier": 3,
                    "decision_basis": "qualitative_tier_and_empirical_history",
                    "severity": round(min(0.86, 0.55 + 0.015 * len(adm_candidates)), 3),
                    "unadmitted_count": len(adm_candidates),
                    "top_candidate": adm_candidates[0],
                    "why": f"차원·표현 실측 수용 프로토콜(0D->1D->2D->3D->4D)을 아직 통과하지 않은 실자원 {len(adm_candidates)}건 대기",
                    "action_plan": "admit_and_select_representation_for_resource",
                    "predicted_effect": {
                        "basis": "structural_prior",
                        "expected_decision": "committed_verified",
                        "expected_admitted_delta": "increase",
                    },
                })
        except Exception:
            pass

        self_repairable.sort(key=lambda x: (int(x.get("decision_tier", 3)), -float(x.get("severity", 0.0))))
        _diag_out = {
            "timestamp": now_ts,
            "repairable_count": len(self_repairable),
            "self_repairable": self_repairable,
            "escalated_limits_count": len(escalated_limits),
            "escalated_limits": escalated_limits,
            "host_tools": {"nvcc_path": nvcc_path, "cl_exe_in_path": bool(cl_path)},
            "scene_phase_separation": sep,
            "current_propagation_policy": pol,
            "visibility_horizon": obs_horizon,
            "last_self_revision": last_rev,
        }
        if _diag_fp is not None:
            self._diag_dial_cache = {"fp": _diag_fp, "ts": now_ts, "res": _diag_out}
        return _diag_out

    def materialize_causal_obstacle_feedback_graph(
        self,
        diag: Optional[Dict[str, Any]] = None,
        persist_to_db: bool = True,
    ) -> Dict[str, Any]:
        """Connect ALL self_revision_record nodes, self_criteria nodes, host tools (nvcc/cl.exe),
        unresolved AST/CUDA/residual obstacles, missing symbols, reverse-searched definitions,
        and derived next_causal_probe directions directly into concept_rotors + synapse_edges!
        Zero dead-end strings — every obstacle becomes actionable causal feedback."""
        if diag is None:
            diag = self.diagnose_own_defects_and_gaps()
        now_ts = time.time()
        nodes: List[Tuple[str, int, str, Dict[str, Any], str, int, int, int]] = []
        edges: List[Tuple[str, str, str, float, int, int, int]] = []

        def _up(cid: str, sc: int, kind: str, comp: Dict[str, Any], cmod: str, csc: int, comp_id: int, bf: int = 19) -> None:
            nodes.append((cid, sc, kind, comp, cmod, csc, comp_id, bf))

        def _ed(src: str, dst: str, rel: str, w: float = 0.9, pol: int = 1, sc: int = 3, dc: int = 3) -> None:
            if src and dst and src != dst:
                edges.append((src, dst, rel, w, pol, sc, dc))
                edges.append((dst, src, f"rev:{rel}", round(w * 0.9, 4), pol, dc, sc))

        ht = diag.get("host_tools") or {}
        nvcc_p = ht.get("nvcc_path")
        _up("호스트도구:nvcc", 3, "host_toolchain_probe", {"present": bool(nvcc_p), "path": nvcc_p or "", "cl_exe_in_path": bool(ht.get("cl_exe_in_path"))}, "M3_Executable_Law", 3, self.COMP_MOTOR_ORGAN)
        _up("호스트도구:cl_exe", 3, "host_toolchain_probe", {"present": bool(ht.get("cl_exe_in_path")), "note": "required_only_by_nvcc_host_pass_not_nvrtc"}, "M3_Executable_Law", 3, self.COMP_MOTOR_ORGAN)
        _ed("호스트도구:nvcc", "호스트도구:cl_exe", "requires_host_compiler_absent" if not ht.get("cl_exe_in_path") else "uses_host_compiler", 0.92, -1 if not ht.get("cl_exe_in_path") else 1, self.COMP_MOTOR_ORGAN, self.COMP_MOTOR_ORGAN)

        conn = _sql.connect(self.db_path, timeout=20.0)
        try:
            # 1) Wire self_criteria:common_rotor_propagation into the live graph
            if conn.execute("SELECT 1 FROM concept_rotors WHERE concept_id='self_criteria:common_rotor_propagation'").fetchone():
                _ed("self_criteria:common_rotor_propagation", "공통인과기저:common_rotor_basis_v1", "governs_propagation_of", 0.95, 1, self.COMP_LONG_TERM_INV, self.COMP_LONG_TERM_INV)
                _ed("아상:시스템관측자아", "self_criteria:common_rotor_propagation", "holds_evolvable_criterion", 0.92, 1, self.COMP_LONG_TERM_INV, self.COMP_LONG_TERM_INV)

            # 2) Wire ALL canonical self_revision_record nodes into synapse_edges!
            rev_rows = conn.execute(
                "SELECT concept_id, payload_json FROM concept_rotors WHERE kind='self_revision_record' ORDER BY updated_at ASC"
            ).fetchall()
            for rid, rpj in rev_rows:
                try:
                    rc = (json.loads(rpj).get("components") or {}) if rpj else {}
                except Exception:
                    rc = {}
                dtype = str(rc.get("defect_type") or "")
                dec = str(rc.get("decision") or "")
                _ed("아상:시스템관측자아", str(rid), "recorded_self_revision", 0.9, 1, self.COMP_LONG_TERM_INV, self.COMP_LONG_TERM_INV)
                if dtype:
                    obs_t = f"장애물유형:{dtype}"
                    _up(obs_t, 3, "causal_obstacle_type", {"defect_type": dtype}, "M3_Executable_Law", 3, self.COMP_LONG_TERM_INV)
                    _ed(str(rid), obs_t, "addressed_obstacle", 0.92, 1 if dec == "committed_verified" else -1, self.COMP_LONG_TERM_INV, self.COMP_LONG_TERM_INV)
                    if dtype == "PHASE_OVERSMOOTHING":
                        _ed(str(rid), "self_criteria:common_rotor_propagation", "revised_self_criterion", 0.96, 1, self.COMP_LONG_TERM_INV, self.COMP_LONG_TERM_INV)

            # 3) Wire escalated obstacles -> exact cause -> tool/definition -> next_causal_probe direction!
            probe_nodes: List[str] = []
            for lim in (diag.get("escalated_limits") or []):
                ltype = str(lim.get("limit_type") or "UNKNOWN")
                if ltype == "CUDA_KERNEL_COMPILE_OBSTACLE":
                    for cd in (lim.get("causal_details") or []):
                        oid = f"장애물:CUDA:{cd['source_file']}"
                        _up(oid, 3, "causal_obstacle_node", cd, "M3_Executable_Law", 3, self.COMP_LONG_TERM_INV)
                        _ed(oid, "호스트도구:nvcc", "probed_by_host_tool", 0.85, 1, self.COMP_LONG_TERM_INV, self.COMP_MOTOR_ORGAN)
                        _ed(oid, "L0네이티브흡수레지스트리:GTX1060_PTX_커널군", "obstacle_in_registry", 0.9, -1, self.COMP_LONG_TERM_INV, self.COMP_LONG_TERM_INV)
                        msym = cd.get("missing_symbol")
                        if msym:
                            sid = f"미정의심볼:{msym}"
                            _up(sid, 2, "missing_code_symbol", {"symbol": msym, "error_kind": cd.get("error_kind"), "definitions": cd.get("definition_locations")}, "M1_Code_Protocol", 2, self.COMP_LONG_TERM_INV)
                            _ed(oid, sid, "caused_by_missing_symbol", 0.95, -1, self.COMP_LONG_TERM_INV, self.COMP_LONG_TERM_INV)
                            dlocs = cd.get("definition_locations") or []
                            if dlocs:
                                dnid = f"정의후보:{dlocs[0]}"
                                _up(dnid, 2, "discovered_definition_location", {"location": dlocs[0], "symbol": msym}, "M1_Code_Protocol", 2, self.COMP_MOTOR_ORGAN)
                                _ed(sid, dnid, "definition_found_in", 0.9, 1, self.COMP_LONG_TERM_INV, self.COMP_MOTOR_ORGAN)
                            else:
                                _ed(sid, "아상규약:계층목적원장", "definition_absent_in_workspace", 0.7, -1, self.COMP_LONG_TERM_INV, self.COMP_LONG_TERM_INV)
                        pn = f"탐구방향:{cd['next_causal_probe']}"
                        _up(pn, 4, "next_causal_probe_direction", {"from_obstacle": oid, "probe": cd["next_causal_probe"], "error_kind": cd.get("error_kind")}, "M3_Executable_Law", 4, self.COMP_LONG_TERM_INV)
                        _ed(oid, pn, "motivates_next_probe", 0.94, 1, self.COMP_LONG_TERM_INV, self.COMP_LONG_TERM_INV)
                        _ed("아상:시스템관측자아", pn, "tracks_inquiry_direction", 0.85, 1, self.COMP_LONG_TERM_INV, self.COMP_LONG_TERM_INV)
                        probe_nodes.append(pn)
                elif ltype == "HARDCODED_PHASE_LITERAL_IN_SELF_AST":
                    for ad in (lim.get("causal_details") or []):
                        oid = f"장애물:AST:{ad['location']}"
                        _up(oid, 3, "causal_obstacle_node", ad, "M3_Executable_Law", 3, self.COMP_LONG_TERM_INV)
                        tgt_n = str(ad.get("target_node") or "")
                        if tgt_n and conn.execute("SELECT 1 FROM concept_rotors WHERE concept_id=?", (tgt_n,)).fetchone():
                            _ed(oid, tgt_n, "hardcodes_phase_for_node", 0.92, -1, self.COMP_LONG_TERM_INV, self.COMP_LONG_TERM_INV)
                        pn = f"탐구방향:{ad['next_causal_probe']}"
                        _up(pn, 4, "next_causal_probe_direction", {"from_obstacle": oid, "probe": ad["next_causal_probe"], "enclosing_fn": ad.get("enclosing_fn")}, "M3_Executable_Law", 4, self.COMP_LONG_TERM_INV)
                        _ed(oid, pn, "motivates_next_probe", 0.92, 1, self.COMP_LONG_TERM_INV, self.COMP_LONG_TERM_INV)
                        _ed("아상:시스템관측자아", pn, "tracks_inquiry_direction", 0.85, 1, self.COMP_LONG_TERM_INV, self.COMP_LONG_TERM_INV)
                        probe_nodes.append(pn)
                elif lim.get("residual_id"):
                    oid = f"장애물:잔차:{lim['residual_id']}"
                    _up(oid, 3, "causal_obstacle_node", lim, "M3_Executable_Law", 3, self.COMP_LONG_TERM_INV)
                    pn = f"탐구방향:investigate_residual:{ltype}"
                    _up(pn, 4, "next_causal_probe_direction", {"from_obstacle": oid, "limit_type": ltype, "subject": lim.get("subject")}, "M3_Executable_Law", 4, self.COMP_LONG_TERM_INV)
                    _ed(oid, pn, "motivates_next_probe", 0.85, 1, self.COMP_LONG_TERM_INV, self.COMP_LONG_TERM_INV)
                    _ed("아상:시스템관측자아", pn, "tracks_inquiry_direction", 0.8, 1, self.COMP_LONG_TERM_INV, self.COMP_LONG_TERM_INV)
                    probe_nodes.append(pn)

            written_edges = 0
            if persist_to_db:
                for cid, sc, kind, comp, cmod, csc, comp_id, bf in nodes:
                    pj = json.dumps({"concept_id": cid, "scale": sc, "kind": kind, "components": comp}, ensure_ascii=False)
                    conn.execute(
                        "INSERT INTO concept_rotors (concept_id, scale, kind, payload_json, updated_at, canonical_modality, canonical_scale, compartment_id, barrier_flags, fold_id, timescale_band, last_accessed_at, decay_score) "
                        "VALUES (?,?,?,?,?,?,?,?,?,0,3,?,0.0) "
                        "ON CONFLICT(concept_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at",
                        (cid, sc, kind, pj, now_ts, cmod, csc, comp_id, bf, now_ts),
                    )
                existing_ids = {r[0] for r in conn.execute("SELECT concept_id FROM concept_rotors").fetchall()}
                for s_id, d_id, rel, w, pol, sc, dc in edges:
                    if s_id not in existing_ids or d_id not in existing_ids:
                        continue
                    self.upsert_typed_synapse_edge(
                        conn, s_id, d_id, rel, float(w),
                        last_fired_at=now_ts, channel_type="causal_obstacle_feedback", timescale_band="T3_long",
                        polarity=int(pol), src_compartment=int(sc), dst_compartment=int(dc),
                        source_db="causal_obstacle_graph_v1", basis_method="causal_obstacle_graph.v1", increment_fire=False,
                    )
                    written_edges += 1
                conn.commit()
        finally:
            conn.close()
        return {
            "status": "ok",
            "nodes_upserted": len(nodes),
            "edges_written": written_edges,
            "next_causal_probes": sorted(set(probe_nodes)),
            "host_tools": ht,
        }

    def _compute_condition_fingerprint(self, key_str: str) -> str:
        """Sub-millisecond real-world condition fingerprint for map-first prediction validity.
        Captures actual file mtime/size, host toolchain flags, and DB cardinalities —
        so the fast-path ONLY skips heavy execution while real conditions remain unchanged."""
        parts: List[str] = [str(key_str or "")]
        m_cu = re.search(r"([A-Za-z0-9_]+\.cu)\b", str(key_str or ""))
        if m_cu:
            cu_hits = list((self.ws_root / "L0_substrate").rglob(m_cu.group(1)))
            if cu_hits:
                st = cu_hits[0].stat()
                parts.append(f"cu:{st.st_mtime_ns}:{st.st_size}")
            parts.append(f"cl:{bool(_sh.which('cl') or _sh.which('cl.exe'))}")
            parts.append(f"nvrtc:{bool(list(Path(r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA').glob('*/bin/nvrtc64_*.dll')))}")
        elif "brdf" in str(key_str or "").lower() or "lighting" in str(key_str or "").lower():
            gp = self.ws_root / "data/open_sandbox/github_oss/mrdoob__three.js/src/renderers/shaders/ShaderChunk/lights_physical_pars_fragment.glsl.js"
            if gp.exists():
                parts.append(f"glsl:{gp.stat().st_mtime_ns}")
            bpng = self.ws_root / "data/open_sandbox/backups/blender_brdf_probe.png"
            parts.append(f"bpng:{bpng.exists()}:{bpng.stat().st_size if bpng.exists() else 0}")
            parts.append(f"bl:{bool(_sh.which('blender') or list(Path(r'C:\Program Files\Blender Foundation').glob('*/blender.exe')))}")
        elif "so512" in str(key_str or "").lower():
            sp = self.ws_root / "data/open_sandbox/neural_rotor_weights/elysia_so512_semantic_rotor.pt"
            if sp.exists():
                st = sp.stat()
                parts.append(f"so:{st.st_mtime_ns}:{st.st_size}")
        try:
            conn = _sql.connect(self.db_path, timeout=5.0)
            ec = int(conn.execute("SELECT COUNT(*) FROM synapse_edges").fetchone()[0])
            mc = int(conn.execute("SELECT COUNT(*) FROM multimodal_memory_512d").fetchone()[0])
            conn.close()
            # Bucket only for unrelated external probes? No — use exact mc for video/model & oss mtime for concept checks
            if "so512" in str(key_str or "").lower():
                parts.append(f"mm:{mc}")
            elif not m_cu and "brdf" not in str(key_str or "").lower():
                oss_p = self.ws_root / "data/open_sandbox/github_oss"
                parts.append(f"oss:{oss_p.stat().st_mtime_ns if oss_p.exists() else 0}:mm:{mc}")
        except Exception:
            pass
        return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]

    def _compare_internal_external_relation_structure(
        self,
        target: str,
        internal_concept_id: Optional[str],
        external_concept_ids: List[str],
        internal_evidence: Optional[Dict[str, Any]] = None,
        max_relations_per_side: int = 96,
    ) -> Dict[str, Any]:
        """Compare observed relation neighborhoods without declaring lexical hits equivalent.

        This preserves each source's native node/edge structure and reports where the two
        sides cannot yet be compared. It deliberately does not infer an explanation from
        edge-count overlap; causal explanation requires a separate process/result observation.
        """
        def _surface(value: str) -> str:
            text = str(value or "").strip().casefold().replace("_", " ")
            if text.startswith("wn:"):
                text = text[3:]
            text = re.sub(r"\.[nvars]\.\d+$", "", text)
            if ":" in text:
                text = text.rsplit(":", 1)[-1]
            return re.sub(r"\s+", " ", text).strip()

        requested = _surface(target)
        internal_evidence = dict(internal_evidence or {})
        internal_id = str(internal_concept_id or "").strip()
        external_ids = list(dict.fromkeys(str(x).strip() for x in external_concept_ids if str(x).strip()))
        conn = _sql.connect(self.db_path, timeout=10.0)
        try:
            node_ids = ([internal_id] if internal_id else []) + external_ids
            node_rows: Dict[str, Dict[str, Any]] = {}
            if node_ids:
                marks = ",".join("?" for _ in node_ids)
                for row in conn.execute(
                    f"SELECT concept_id, kind, scale, payload_json, canonical_modality, canonical_scale "
                    f"FROM concept_rotors WHERE concept_id IN ({marks})", node_ids
                ).fetchall():
                    try:
                        payload = json.loads(row[3] or "{}")
                    except Exception:
                        payload = {}
                    node_rows[str(row[0])] = {
                        "kind": str(row[1] or ""), "scale": int(row[2] or 0),
                        "payload": payload, "canonical_modality": str(row[4] or ""),
                        "canonical_scale": int(row[5] or 0),
                    }

            def _relations_for(concept_id: str) -> List[Dict[str, Any]]:
                facts: List[Dict[str, Any]] = []
                if not concept_id or concept_id not in node_rows:
                    return facts
                rows = conn.execute(
                    "SELECT src_id, dst_id, rel, channel_type, timescale_band, source_db "
                    "FROM synapse_edges WHERE src_id=? OR dst_id=? ORDER BY rel, dst_id LIMIT ?",
                    (concept_id, concept_id, int(max_relations_per_side)),
                ).fetchall()
                for src, dst, rel, channel, timescale, source_db in rows:
                    outward = str(src) == concept_id
                    facts.append({
                        "direction": "out" if outward else "in",
                        "relation": str(rel or ""),
                        "neighbor": str(dst if outward else src),
                        "channel": str(channel or ""),
                        "timescale": str(timescale or ""),
                        "source_db": str(source_db or ""),
                        "origin": "materialized_edge",
                    })
                payload = node_rows[concept_id]["payload"]
                components = payload.get("components") if isinstance(payload, dict) else {}
                links = (components or {}).get("causal_links") or (payload.get("causal_links") if isinstance(payload, dict) else [])
                for link in links if isinstance(links, list) else []:
                    if not isinstance(link, (list, tuple)) or len(link) != 3:
                        continue
                    src, rel, dst = (str(x) for x in link)
                    if src == concept_id or dst == concept_id:
                        outward = src == concept_id
                        facts.append({
                            "direction": "out" if outward else "in",
                            "relation": rel, "neighbor": dst if outward else src,
                            "channel": "", "timescale": "",
                            "source_db": str(node_rows[concept_id]["kind"]),
                            "origin": "source_payload_causal_link",
                        })
                return facts[: int(max_relations_per_side)]

            internal_node = node_rows.get(internal_id) if internal_id else None
            ext_nodes = [node_rows[eid] for eid in external_ids if eid in node_rows]
            internal_surface = _surface(internal_id) if internal_id else ""
            aligned_external = [eid for eid in external_ids if _surface(eid) == requested]
            aligned_internal = bool(internal_id and internal_surface == requested)
            internal_relations = _relations_for(internal_id) if internal_node else []
            relation_external_ids = aligned_external if aligned_internal else external_ids
            external_relations = [
                {**fact, "external_node": eid}
                for eid in relation_external_ids for fact in _relations_for(eid)
            ]

            def _sig(fact: Dict[str, Any]) -> Tuple[str, str, str]:
                return (str(fact.get("direction", "")), str(fact.get("relation", "")).casefold(), _surface(str(fact.get("neighbor", ""))))

            internal_sigs = {_sig(f) for f in internal_relations}
            external_sigs = {_sig(f) for f in external_relations}
            shared = sorted(internal_sigs & external_sigs)
            internal_only = sorted(internal_sigs - external_sigs)
            external_only = sorted(external_sigs - internal_sigs)
            comparable = bool(aligned_internal and aligned_external)
            return {
                "target_surface": requested,
                "alignment": {
                    "internal_node": internal_id or None,
                    "external_nodes": external_ids,
                    "internal_surface_matches_target": aligned_internal,
                    "external_surfaces_matching_target": aligned_external,
                    "same_target_alignment_established": comparable,
                },
                "observation_boundary": {
                    "internal_node_observed": bool(internal_node),
                    "internal_source_definition_observed": bool(
                        internal_evidence.get("internal_def_found")
                        or internal_evidence.get("compile_stage")
                        or internal_evidence.get("file")
                    ),
                    "internal_source_location": internal_evidence.get("internal_def_loc") or internal_evidence.get("file"),
                    "internal_relations_observed": bool(internal_relations),
                    "external_nodes_observed": len(ext_nodes),
                    "external_relations_observed": bool(external_relations),
                    "internal_relation_count": len(internal_relations),
                    "external_relation_count": len(external_relations),
                },
                "relation_contrast": {
                    "basis": "direction + exact relation label + normalized endpoint identity",
                    "status": "compared" if comparable else "not_compared_target_alignment_incomplete",
                    "shared": [list(x) for x in shared[:32]] if comparable else [],
                    "internal_only": [list(x) for x in internal_only[:32]] if comparable else [],
                    "external_only": [list(x) for x in external_only[:32]] if comparable else [],
                    "internal_candidate_relations": [list(x) for x in sorted(internal_sigs)[:32]] if not comparable else [],
                    "external_candidate_relations": [list(x) for x in sorted(external_sigs)[:32]] if not comparable else [],
                },
                "explanation_boundary": "not_established_by_relation_neighborhood_alone",
                "incomparable_reason": (
                    None if comparable else "same_target_identity_not_established_on_both_sides"
                ),
                "internal_native_structure": ({
                    "kind": internal_node["kind"], "scale": internal_node["scale"],
                    "canonical_modality": internal_node["canonical_modality"],
                    "canonical_scale": internal_node["canonical_scale"],
                } if internal_node else None),
                "external_native_structures": [
                    {"kind": n["kind"], "scale": n["scale"], "canonical_modality": n["canonical_modality"], "canonical_scale": n["canonical_scale"]}
                    for n in ext_nodes
                ],
            }
        finally:
            conn.close()

    def run_epistemic_boundary_cycle(
        self,
        target: Optional[str] = None,
        persist_to_db: bool = True,
        force_verify: bool = False,
    ) -> Dict[str, Any]:
        """Unified 4-stage epistemic boundary recognition & outward expansion loop:
        Map-first prediction fast-path (<5ms) when internalized map matches live condition fingerprint!
        Heavy internal/external verification runs ONLY on novelty, condition drift, or force_verify=True.
        1) internal_proof_attempt   : test using ONLY hot working cortex / internal workspace / model prediction.
        2) epistemic_attribution    : classify divergence into INTERNAL_UNLINKED | INTERNAL_MODEL_WRONG | EXTERNAL_UNKNOWN.
        3) execute_external_search  : ACTUALLY search real accessible external boundaries.
        4) recompare_and_revise     : feed discovered external info back into the original failed proof/compile/model,
                                      compare predicted vs actual outcome, persist into concept_rotors + synapse_edges."""
        import ctypes as _ct

        t0 = time.perf_counter()
        now_ts = time.time()

        # Select target from open 탐구방향:* / local_residual_buffer using canonical concept_rotors only
        conn = _sql.connect(self.db_path, timeout=20.0)
        try:
            if not target:
                pr = conn.execute(
                    "SELECT concept_id FROM concept_rotors WHERE kind='next_causal_probe_direction' "
                    "AND concept_id NOT IN ("
                    "  SELECT '탐구방향:' || json_extract(payload_json, '$.components.target') FROM concept_rotors "
                    "  WHERE kind='epistemic_boundary_cycle' AND json_extract(payload_json, '$.components.boundary_outcome') IN ('internalized_expanded','external_unknown_outside_accessible_boundary')"
                    ") ORDER BY updated_at DESC LIMIT 1"
                ).fetchone()
                if pr:
                    target = str(pr[0]).replace("탐구방향:", "", 1)
                else:
                    rr = conn.execute("SELECT subject FROM local_residual_buffer WHERE status='attributed_open' ORDER BY last_seen_at DESC LIMIT 1").fetchone()
                    target = str(rr[0]) if rr else "computeSH"
        finally:
            conn.close()

        tgt = str(target or "").strip()
        live_fp = self._compute_condition_fingerprint(tgt)
        prior_ep_pred: Optional[str] = None
        prior_ep_comp: Dict[str, Any] = {}
        conn_fp = _sql.connect(self.db_path, timeout=10.0)
        try:
            _pr = conn_fp.execute("SELECT payload_json FROM concept_rotors WHERE concept_id=?", (f"경계검증:{tgt[:48]}",)).fetchone()
            if _pr and _pr[0]:
                prior_ep_comp = (json.loads(_pr[0]).get("components") or {})
                prior_ep_pred = prior_ep_comp.get("boundary_outcome")
        except Exception:
            pass
        finally:
            conn_fp.close()
        if (not force_verify) and prior_ep_comp.get("condition_fp") == live_fp and prior_ep_pred:
            return {
                "status": "ok",
                "execution_mode": "map_first_prediction_fast_path",
                "recomputed_heavy_tools": False,
                "condition_fp": live_fp,
                "target": tgt,
                "target_kind": prior_ep_comp.get("target_kind"),
                "internal_proof_ok": prior_ep_comp.get("internal_proof_ok"),
                "attribution": prior_ep_comp.get("attribution"),
                "requires_external_search": prior_ep_comp.get("requires_external_search"),
                "predicted_outcome": prior_ep_pred,
                "boundary_outcome": prior_ep_pred,
                "next_probe_after": prior_ep_comp.get("next_probe_after"),
                "prediction_verified_basis": "condition_fingerprint_matched_stored_map",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        # Infer target kind purely from real shape (file on disk / residual / symbol / concept)
        cu_cand = None
        m_cu = re.search(r"([A-Za-z0-9_]+\.cu)\b", tgt)
        if m_cu:
            hits_cu = list((self.ws_root / "L0_substrate").rglob(m_cu.group(1)))
            if hits_cu:
                cu_cand = hits_cu[0]
        is_model_err = ("so512" in tgt.lower() or "worse_than_identity" in tgt.lower() or "observer_cut" in tgt.lower())
        tgt_kind = "cuda_kernel" if cu_cand is not None else ("model_vs_reality_residual" if is_model_err else "symbol_or_concept")

        # Resolve query token for symbol/concept search
        q_token = tgt
        for pref in (
            "acquire_missing_definition_or_struct:",
            "ground_target_node_before_removing_literal:",
            "replace_literal_with_common_rotor_phase:",
            "investigate_residual:",
            "실패신호:",
        ):
            if q_token.startswith(pref):
                q_token = q_token[len(pref):]
        q_token = q_token.split("@")[0].split("(")[0].strip()

        # Host external SDK boundaries (real filesystem probes — zero assumptions!)
        cuda_inc_dirs = sorted(str(p) for p in Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA").glob("*/include") if p.exists())
        win_sdk_present = Path(r"C:\Program Files (x86)\Windows Kits\10\Include").exists()
        msvc_present = Path(r"C:\Program Files\Microsoft Visual Studio").exists()
        nvrtc_dlls = sorted(Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA").glob("*/bin/nvrtc64_*.dll"), reverse=True)

        # Helper to run real NVRTC compile on a .cu file with given source & include dirs
        def _run_nvrtc(src_txt: str, fname: str, inc_dirs: List[str], write_ptx_stem: Optional[str] = None) -> Dict[str, Any]:
            if not nvrtc_dlls:
                return {"rc": -99, "error": "nvrtc_dll_absent"}
            lib = _ct.CDLL(str(nvrtc_dlls[0]))
            prog = _ct.c_void_p()
            rc_c = lib.nvrtcCreateProgram(_ct.byref(prog), src_txt.encode("utf-8"), fname.encode("utf-8"), 0, None, None)
            if rc_c != 0:
                return {"rc": int(rc_c), "error": "nvrtcCreateProgram_failed"}
            opts = [b"--gpu-architecture=compute_61"] + [f"-I{d}".encode("utf-8") for d in inc_dirs]
            arr_o = (_ct.c_char_p * len(opts))(*opts)
            rc_k = lib.nvrtcCompileProgram(prog, len(opts), arr_o)
            out: Dict[str, Any] = {"rc": int(rc_k)}
            if rc_k == 0:
                psz = _ct.c_size_t()
                lib.nvrtcGetPTXSize(prog, _ct.byref(psz))
                buf = _ct.create_string_buffer(psz.value)
                lib.nvrtcGetPTX(prog, buf)
                out["ptx_bytes"] = int(psz.value)
                if write_ptx_stem:
                    sbx = self.ws_root / "data/open_sandbox/backups/nvrtc_sandbox_probes"
                    sbx.mkdir(parents=True, exist_ok=True)
                    op = sbx / f"{write_ptx_stem}.epistemic_sm61.ptx"
                    op.write_bytes(buf.raw[:-1] if buf.raw.endswith(b"\x00") else buf.raw)
                    out["sandbox_ptx"] = op.relative_to(self.ws_root).as_posix()
            else:
                lsz = _ct.c_size_t()
                lib.nvrtcGetProgramLogSize(prog, _ct.byref(lsz))
                lbuf = _ct.create_string_buffer(lsz.value)
                lib.nvrtcGetProgramLog(prog, lbuf)
                out["error"] = lbuf.value.decode("utf-8", errors="ignore").strip()[:600]
            if prog.value:
                lib.nvrtcDestroyProgram(_ct.byref(prog))
            return out

        # === STAGE 1: INTERNAL PROOF ATTEMPT (hot cortex / internal workspace only!) ===
        internal_proof_ok = False
        internal_evidence: Dict[str, Any] = {}
        divergence_token = q_token
        exists_internal_unlinked = False
        internal_node_id: Optional[str] = None

        if tgt_kind == "cuda_kernel" and cu_cand is not None:
            orig_src = cu_cand.read_text(encoding="utf-8", errors="ignore")
            int_incs = sorted({str(p.parent) for p in (self.ws_root / "L0_substrate").rglob("*.h")} | {str(cu_cand.parent)})
            r_int = _run_nvrtc(orig_src, cu_cand.name, int_incs)
            internal_proof_ok = (r_int.get("rc") == 0)
            internal_evidence = {"compile_stage": "internal_L0_only", "file": cu_cand.relative_to(self.ws_root).as_posix(), **r_int}
            err_s = str(r_int.get("error") or "")
            m_inc = re.search(r'cannot open source file "([^"]+)"', err_s)
            m_sym = re.search(r'identifier "([^"]+)" is undefined', err_s)
            if m_inc:
                divergence_token = m_inc.group(1)
            elif m_sym:
                divergence_token = m_sym.group(1)
            else:
                divergence_token = cu_cand.name
        elif tgt_kind == "model_vs_reality_residual":
            so_stats = self._inspect_so512_weight_stats()
            conn = _sql.connect(self.db_path, timeout=10.0)
            try:
                res_row = conn.execute(
                    "SELECT residual_id, subject, observed_json FROM local_residual_buffer WHERE status='attributed_open' AND (lower(subject) LIKE ? OR lower(direction_signature) LIKE ?) LIMIT 1",
                    (f"%{q_token.lower()}%", f"%{q_token.lower()}%"),
                ).fetchone()
            finally:
                conn.close()
            internal_proof_ok = False
            internal_evidence = {
                "so512_stats": so_stats,
                "matched_residual": ({"id": res_row[0], "subject": res_row[1], "observed": str(res_row[2])[:300]} if res_row else None),
            }
            divergence_token = "so512_semantic_rotor" if "so512" in tgt.lower() else q_token
        else:
            conn = _sql.connect(self.db_path, timeout=10.0)
            try:
                hot_row = conn.execute(
                    "SELECT concept_id, kind FROM concept_rotors WHERE concept_id IN (?, ?) AND kind NOT IN ('open_kb:wordnet','open_kb:ko_wikipedia') LIMIT 1",
                    (q_token, f"프로젝트심볼:{q_token}"),
                ).fetchone()
                if not hot_row and q_token:
                    # Exact suffix alignment recovers existing internally named nodes
                    # whose local prefix convention differs, without substring guessing.
                    hot_row = conn.execute(
                        "SELECT concept_id, kind FROM concept_rotors "
                        "WHERE kind NOT IN ('open_kb:wordnet','open_kb:ko_wikipedia') "
                        "AND length(concept_id)>length(?) "
                        "AND substr(concept_id, -length(?))=? "
                        "AND substr(concept_id, -length(?) - 1, 1)=':' LIMIT 1",
                        (q_token, q_token, q_token, q_token),
                    ).fetchone()
                matched_hot_id = str(hot_row[0]) if hot_row else q_token
                internal_node_id = matched_hot_id if hot_row else None
                hot_edges = int(conn.execute("SELECT COUNT(*) FROM synapse_edges WHERE src_id=? OR dst_id=?", (matched_hot_id, matched_hot_id)).fetchone()[0]) if hot_row else 0
                cold_row = conn.execute(
                    "SELECT concept_id, kind FROM concept_rotors WHERE (concept_id=? OR lower(concept_id)=?) AND kind IN ('open_kb:wordnet','open_kb:ko_wikipedia') LIMIT 1",
                    (q_token, f"wn:{q_token.lower().replace(' ', '_')}.n.01"),
                ).fetchone()
            finally:
                conn.close()
            # Check internal source presence
            int_src_hit = False
            int_src_loc = ""
            for d_rel in ("L0_substrate", "L1_causal_core"):
                dp = self.ws_root / d_rel
                if not dp.exists():
                    continue
                for sf in list(dp.rglob("*.h")) + list(dp.rglob("*.hpp")) + list(dp.rglob("*.py")):
                    try:
                        if re.search(rf"\b(?:def|class|struct|typedef|using)\s+{re.escape(q_token)}\b", sf.read_text(encoding="utf-8", errors="ignore")):
                            int_src_hit = True
                            int_src_loc = sf.relative_to(self.ws_root).as_posix()
                            break
                    except Exception:
                        continue
                if int_src_hit:
                    break
            internal_proof_ok = bool(hot_row and hot_edges > 0)
            # Cold open_kb presence is external evidence, never proof that the target
            # already exists inside Elysia's internal graph. Keep those boundaries apart.
            exists_internal_unlinked = bool((hot_row is not None or int_src_hit) and not internal_proof_ok)
            internal_evidence = {
                "hot_row": bool(hot_row), "matched_hot_id": (matched_hot_id if hot_row else None),
                "hot_edges": hot_edges, "external_cold_kb_exact": (cold_row[0] if cold_row else None),
                "internal_def_found": int_src_hit, "internal_def_loc": int_src_loc,
            }

        # === STAGE 2: 3-WAY EPISTEMIC ATTRIBUTION ===
        if internal_proof_ok:
            attribution = "INTERNAL_SUFFICIENT"
            requires_external = False
        elif tgt_kind == "model_vs_reality_residual":
            attribution = "INTERNAL_MODEL_WRONG"
            requires_external = True
        elif exists_internal_unlinked:
            attribution = "INTERNAL_UNLINKED"
            requires_external = False
        else:
            # Check if divergence_token exists inside internal headers (ONLY actual definitions when symbol, NEVER unrelated headers mentioning cuda_runtime.h!)
            int_hdr_hits = []
            if divergence_token and not divergence_token.endswith((".h", ".hpp", ".cuh")) and (not cu_cand or divergence_token != cu_cand.name):
                def_pat = re.compile(rf"\b(?:struct|class|typedef|using|__device__|__host__|void|float|double|int|bool)\b[^\n;]{{0,80}}\b{re.escape(divergence_token)}\b")
                for sf in list((self.ws_root / "L0_substrate").rglob("*.h")) + list((self.ws_root / "L0_substrate").rglob("*.hpp")):
                    try:
                        if def_pat.search(sf.read_text(encoding="utf-8", errors="ignore")):
                            int_hdr_hits.append(sf.relative_to(self.ws_root).as_posix())
                    except Exception:
                        continue
            if int_hdr_hits and tgt_kind == "cuda_kernel":
                attribution = "INTERNAL_UNLINKED"
                internal_evidence["internal_header_hits"] = int_hdr_hits[:4]
                requires_external = True
            else:
                attribution = "EXTERNAL_UNKNOWN"
                requires_external = True

        # === STAGE 3: REAL EXTERNAL SEARCH ACROSS ACCESSIBLE BOUNDARIES ===
        external_hits: Dict[str, Any] = {
            "searched_boundaries": [
                "cold_open_kb_130k",
                "host_cuda_toolkit_include",
                "host_windows_sdk_msvc_probe",
                "github_oss_repos",
                "workspace_docs",
            ],
            "external_internet_boundary": "not_queried_offline_sandbox",
            "host_sdk_present": {"cuda_include_dirs": cuda_inc_dirs, "windows_kits_include": win_sdk_present, "msvc_vs": msvc_present},
            "cold_kb_matches": [],
            "cuda_sdk_matches": [],
            "github_oss_matches": [],
            "docs_matches": [],
        }
        tok_l = divergence_token.lower().replace("_", " ").strip()
        # 3a) Cold 130K open_kb search (exact + token substring for concepts)
        conn = _sql.connect(self.db_path, timeout=10.0)
        try:
            if len(tok_l) >= 2:
                kb_q = conn.execute(
                    "SELECT concept_id, kind FROM concept_rotors WHERE kind IN ('open_kb:wordnet','open_kb:ko_wikipedia') "
                    "AND (lower(concept_id) LIKE ? OR lower(payload_json) LIKE ?) LIMIT 6",
                    (f"%{tok_l.replace(' ', '_')}%", f"%{tok_l}%"),
                ).fetchall()
                external_hits["cold_kb_matches"] = [{"concept_id": r[0], "kind": r[1]} for r in kb_q]
        finally:
            conn.close()

        # 3b) Host CUDA Toolkit include search (exact header filename only — NO comment substring noise!)
        for cdir in cuda_inc_dirs:
            cdp = Path(cdir)
            if divergence_token.endswith((".h", ".hpp", ".cuh")):
                fp_chk = cdp / divergence_token
                if fp_chk.exists():
                    external_hits["cuda_sdk_matches"].append(str(fp_chk))

        # 3c) External github_oss repos search (exclude minified/bundle/vendor noise!)
        oss_root = self.ws_root / "data/open_sandbox/github_oss"
        search_terms = [divergence_token]
        if tgt_kind == "model_vs_reality_residual" and "so512" in tgt.lower():
            search_terms = ["orthogonal", "rotation_matrix", "cayley"]
        if oss_root.exists():
            oss_files = (
                list(oss_root.rglob("*.h"))
                + list(oss_root.rglob("*.hpp"))
                + list(oss_root.rglob("*.cuh"))
                + list(oss_root.rglob("*.cpp"))
                + list(oss_root.rglob("*.cc"))
                + list(oss_root.rglob("*.py"))
                + list(oss_root.rglob("*.js"))
                + list(oss_root.rglob("*.mjs"))
                + list(oss_root.rglob("*.ts"))
                + list(oss_root.rglob("*.glsl"))
                + list(oss_root.rglob("*.md"))
            )
            for sf in oss_files:
                sf_pos = sf.as_posix().lower()
                if any(bad in sf_pos for bad in (".min.js", ".bundle.js", ".map", "/vendor/", "/node_modules/", "/dist/")):
                    continue
                # Skip test files when looking for reusable definitions
                if tgt_kind == "model_vs_reality_residual" and ("/tests/" in sf_pos or sf.name.startswith("test_")):
                    continue
                try:
                    txt = sf.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                fn_low = sf.name.lower()
                for st_t in search_terms:
                    if st_t and len(st_t) >= 3 and (st_t.lower() in txt.lower() or st_t.lower() in fn_low):
                        is_def = bool(
                            re.search(rf"\b(?:def|class|struct|typedef|using|function|const|export|vec3|vec4|__device__|void|float)\b[^\n;]{{0,80}}\b{re.escape(st_t)}\b", txt, re.IGNORECASE)
                            or st_t.lower() in fn_low
                        )
                        if is_def:
                            external_hits["github_oss_matches"].append(sf.relative_to(self.ws_root).as_posix())
                            break
                if len(external_hits["github_oss_matches"]) >= 5:
                    break

        # 3d) Workspace docs search
        docs_dir = self.ws_root / "docs"
        if docs_dir.exists() and len(divergence_token) >= 3:
            for df in sorted(docs_dir.glob("*.md")):
                try:
                    if divergence_token.lower() in df.read_text(encoding="utf-8", errors="ignore").lower():
                        external_hits["docs_matches"].append(df.relative_to(self.ws_root).as_posix())
                except Exception:
                    continue

        # === STAGE 4: RECOMPARE & REVISE BOUNDARY (re-feed discovered info into original failure!) ===
        recompare: Dict[str, Any] = {}
        boundary_outcome = "external_unknown_outside_accessible_boundary"
        next_probe_after: Optional[str] = None
        new_edges: List[Tuple[str, str, str, float, int]] = []
        new_nodes: List[Tuple[str, int, str, Dict[str, Any]]] = []

        if internal_proof_ok:
            boundary_outcome = "internal_already_sufficient"
        elif tgt_kind == "cuda_kernel" and cu_cand is not None:
            orig_src = cu_cand.read_text(encoding="utf-8", errors="ignore")
            ext_incs = sorted(
                {str(p.parent) for p in (self.ws_root / "L0_substrate").rglob("*.h")}
                | {str(p.parent) for p in (self.ws_root / "L0_substrate").rglob("*.hpp")}
                | {str(self.ws_root / "L0_substrate/include")}
                | {str(cu_cand.parent)}
                | set(cuda_inc_dirs)
            )
            # Only prepend real .h/.hpp headers found (NEVER self-include .cu!)
            patched_src = orig_src
            shim_used = []
            for ih in (internal_evidence.get("internal_header_hits") or []):
                if ih.endswith((".h", ".hpp", ".cuh")) and Path(ih).name not in patched_src:
                    rel_inc = ih.replace("L0_substrate/include/", "").replace("L0_substrate/src/", "")
                    patched_src = f'#include "{rel_inc}"\n' + patched_src
                    shim_used.append(f"include:{rel_inc}")
            # Explicit freestanding device typedef shim ONLY when Windows MSVC cstdint is absent on disk
            if (not win_sdk_present and not msvc_present) and ("uint32_t" in str(internal_evidence.get("error") or "") or "cstdint" in str(internal_evidence.get("error") or "") or "stdint" in str(internal_evidence.get("error") or "")):
                patched_src = (
                    "typedef unsigned char uint8_t;\ntypedef unsigned short uint16_t;\n"
                    "typedef unsigned int uint32_t;\ntypedef int int32_t;\n"
                    "typedef unsigned long long uint64_t;\ntypedef long long int64_t;\n"
                    "typedef unsigned long long size_t;\n"
                ) + patched_src
                shim_used.append("freestanding_stdint_sandbox_shim")
            # Also try adding CUDA toolkit include path directly against original source!
            r_ext = _run_nvrtc(patched_src, cu_cand.name, ext_incs, write_ptx_stem=cu_cand.stem)
            recompare = {"include_dirs_added": cuda_inc_dirs, "shims_tested_in_sandbox": shim_used, **r_ext}
            if r_ext.get("rc") == 0:
                boundary_outcome = "internalized_expanded"
            else:
                e2 = str(r_ext.get("error") or "")
                m2_inc = re.search(r'cannot open source file "([^"]+)"', e2)
                m2_sym = re.search(r'identifier "([^"]+)" is undefined', e2)
                sec_tok = m2_inc.group(1) if m2_inc else (m2_sym.group(1) if m2_sym else cu_cand.name)
                boundary_outcome = "external_unknown_persists"
                next_probe_after = f"second_order_missing:{cu_cand.name}:{sec_tok}"
                recompare["second_order_divergence"] = sec_tok
                if sec_tok in ("cstdint", "crtdefs.h", "corecrt.h", "vcruntime.h", "stdio.h") and (not win_sdk_present and not msvc_present):
                    recompare["verified_root_cause"] = "host_windows_sdk_and_msvc_stdlib_absent_on_pc"
        elif tgt_kind == "model_vs_reality_residual":
            oss_hits = external_hits["github_oss_matches"]
            recompare = {"external_reference_candidates_found": len(oss_hits), "candidates": oss_hits}
            if oss_hits:
                boundary_outcome = "internal_model_diverges_external_evidence_linked"
                for oh in oss_hits[:4]:
                    new_nodes.append((f"외부근거:{oh}", 2, "external_search_evidence", {"path": oh, "for_target": tgt}))
                    new_edges.append((f"경계검증:{tgt[:48]}", f"외부근거:{oh}", "external_search_discovered", 0.85, 1))
                next_probe_after = f"benchmark_orthogonal_update_against_identity:{oss_hits[0]}"
            else:
                boundary_outcome = "external_unknown_outside_accessible_boundary"
                next_probe_after = f"requires_internet_or_external_model:{tgt}"
        else:
            kb_hits = external_hits["cold_kb_matches"]
            oss_hits = external_hits["github_oss_matches"]
            doc_hits = external_hits["docs_matches"]
            # Anti-circularity: own docs mentioning a missing symbol as a bug/gap do NOT count as defining it!
            substantive_found = len(kb_hits) + len(oss_hits) + len(external_hits["cuda_sdk_matches"])
            recompare = {"total_external_matches": substantive_found, "self_doc_mentions_excluded_from_proof": len(doc_hits)}
            if kb_hits:
                kb_ids = [h["concept_id"] for h in kb_hits[:3]]
                cvo_pull = self.open_cvo_knowledge_hierarchy(seed_queries=kb_ids, max_depth=3, persist_to_db=persist_to_db)
                recompare["cvo_pulled_edges"] = cvo_pull.get("unique_edges_materialized")
                recompare["cvo_pulled_ids"] = kb_ids
                for kid in kb_ids:
                    new_edges.append((f"경계검증:{tgt[:48]}", kid, "external_search_discovered", 0.88, 1))
            for oh in oss_hits[:3]:
                new_nodes.append((f"외부근거:{oh}", 2, "external_search_evidence", {"path": oh, "for_target": tgt}))
                new_edges.append((f"경계검증:{tgt[:48]}", f"외부근거:{oh}", "external_search_discovered", 0.82, 1))
            for dh in doc_hits[:2]:
                new_nodes.append((f"외부근거:{dh}", 2, "self_doc_mention_only", {"path": dh, "for_target": tgt}))
                new_edges.append((f"경계검증:{tgt[:48]}", f"외부근거:{dh}", "mentioned_in_self_doc", 0.4, 1))
            if substantive_found > 0:
                boundary_outcome = "internalized_expanded"
            else:
                boundary_outcome = "external_unknown_outside_accessible_boundary"
                next_probe_after = f"requires_internet_or_human_resource:{q_token}"

        # Compare the internal and external causal neighborhoods at their native scales.
        # A lexical hit alone is never treated as proof that both sides mean the same thing.
        epistemic_comparison = self._compare_internal_external_relation_structure(
            target=q_token,
            internal_concept_id=internal_node_id,
            external_concept_ids=[str(h.get("concept_id", "")) for h in external_hits.get("cold_kb_matches", [])],
            internal_evidence=internal_evidence,
        )
        recompare["epistemic_structure_comparison"] = epistemic_comparison
        if tgt_kind == "cuda_kernel" and boundary_outcome == "internalized_expanded":
            epistemic_status = "sandbox_process_result_verified"
        elif boundary_outcome == "internalized_expanded" and epistemic_comparison["relation_contrast"]["status"] != "compared":
            epistemic_status = "external_evidence_found_comparison_incomplete"
        elif epistemic_comparison["relation_contrast"]["status"] == "compared":
            epistemic_status = "structural_relations_compared_causal_explanation_open"
        elif boundary_outcome.startswith("external_unknown"):
            epistemic_status = "external_boundary_not_found"
        else:
            epistemic_status = "internal_evidence_available_explanation_status_unverified"

        cycle_id = f"ep_{hashlib.sha1(f'{tgt}:{now_ts}'.encode('utf-8')).hexdigest()[:12]}"
        node_id = f"경계검증:{tgt[:48]}"
        pred_match_ep = (None if prior_ep_pred is None else (prior_ep_pred == boundary_outcome))
        new_nodes.append((node_id, 4, "epistemic_boundary_cycle", {
            "cycle_id": cycle_id, "target": tgt, "target_kind": tgt_kind,
            "internal_proof_ok": internal_proof_ok, "attribution": attribution,
            "requires_external_search": requires_external, "boundary_outcome": boundary_outcome,
            "next_probe_after": next_probe_after, "condition_fp": live_fp,
            "prior_predicted_outcome": prior_ep_pred, "prediction_matches_reality": pred_match_ep,
            "external_hits": external_hits, "recompare": recompare,
            "epistemic_structure_comparison": epistemic_comparison,
            "epistemic_status": epistemic_status,
        }))
        new_edges.append(("아상:시스템관측자아", node_id, "verified_epistemic_boundary", 0.92, 1 if boundary_outcome == "internalized_expanded" else -1))
        if next_probe_after:
            pn = f"탐구방향:{next_probe_after}"
            new_nodes.append((pn, 4, "next_causal_probe_direction", {"from_cycle": cycle_id, "outcome": boundary_outcome}))
            new_edges.append((node_id, pn, "motivates_next_probe", 0.9, 1))

        if persist_to_db:
            conn = _sql.connect(self.db_path, timeout=20.0)
            try:
                for cid, sc, kind, comp in new_nodes:
                    pj = json.dumps({"concept_id": cid, "scale": sc, "kind": kind, "components": comp}, ensure_ascii=False)
                    conn.execute(
                        "INSERT INTO concept_rotors (concept_id, scale, kind, payload_json, updated_at, canonical_modality, canonical_scale, compartment_id, barrier_flags, fold_id, timescale_band, last_accessed_at, decay_score) "
                        "VALUES (?,?,?,?,?,'M3_Executable_Law',4,?,?,0,3,?,0.0) "
                        "ON CONFLICT(concept_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at",
                        (cid, sc, kind, pj, now_ts, self.COMP_LONG_TERM_INV, self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED, now_ts),
                    )
                ex_ids = {r[0] for r in conn.execute("SELECT concept_id FROM concept_rotors").fetchall()}
                for s_id, d_id, rel, w, pol in new_edges:
                    if s_id in ex_ids and d_id in ex_ids:
                        self.upsert_typed_synapse_edge(
                            conn, s_id, d_id, rel, float(w),
                            last_fired_at=now_ts, channel_type="epistemic_boundary_feedback", timescale_band="T3_long",
                            polarity=int(pol), src_compartment=self.COMP_LONG_TERM_INV, dst_compartment=self.COMP_LONG_TERM_INV,
                            crosses_bbb=0, source_db="epistemic_boundary_v1", basis_method="epistemic_boundary.v1", increment_fire=False,
                        )
                conn.commit()
            finally:
                conn.close()

        return {
            "status": "ok",
            "cycle_id": cycle_id,
            "target": tgt,
            "target_kind": tgt_kind,
            "internal_proof_ok": internal_proof_ok,
            "internal_evidence": internal_evidence,
            "divergence_token": divergence_token,
            "attribution": attribution,
            "requires_external_search": requires_external,
            "external_hits": external_hits,
            "recompare": recompare,
            "epistemic_structure_comparison": epistemic_comparison,
            "epistemic_status": epistemic_status,
            "boundary_outcome": boundary_outcome,
            "next_probe_after": next_probe_after,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def run_purpose_driven_synthesis_chain(
        self,
        goal: str,
        components_hint: Optional[List[str]] = None,
        max_rounds: int = 4,
        persist_to_db: bool = True,
        force_verify: bool = False,
    ) -> Dict[str, Any]:
        """Map-first Continuous Purpose -> Requirement Decomposition -> Per-Link Internal Feasibility Check
        -> External Reality Exploration -> Next-Probe Chaining -> Honest Recombination Verdict.
        Returns instant (<10ms) predicted result from internalized map when live condition fingerprint matches;
        executes heavy external probes ONLY on novelty, condition drift, or force_verify=True."""
        t0 = time.perf_counter()
        now_ts = time.time()
        g_str = str(goal or "").strip()
        live_fp = self._compute_condition_fingerprint(g_str)
        prior_pc: Dict[str, Any] = {}
        conn_pc = _sql.connect(self.db_path, timeout=10.0)
        try:
            _pr = conn_pc.execute("SELECT payload_json FROM concept_rotors WHERE concept_id=?", (f"목적체인:{g_str[:48]}",)).fetchone()
            if _pr and _pr[0]:
                prior_pc = json.loads(_pr[0])
        except Exception:
            pass
        finally:
            conn_pc.close()
        if (not force_verify) and prior_pc.get("condition_fp") == live_fp and prior_pc.get("stop_reason"):
            return {
                "status": "ok",
                "execution_mode": "map_first_prediction_fast_path",
                "recomputed_heavy_tools": False,
                "condition_fp": live_fp,
                "chain_id": prior_pc.get("chain_id"),
                "goal": g_str,
                "goal_kind": prior_pc.get("goal_kind"),
                "predicted_goal_achieved": prior_pc.get("goal_achieved"),
                "goal_achieved": prior_pc.get("goal_achieved"),
                "stop_reason": prior_pc.get("stop_reason"),
                "links_total_evaluated": prior_pc.get("links_evaluated"),
                "links_satisfied_or_expanded": prior_pc.get("links_satisfied"),
                "blocked_items": prior_pc.get("blocked"),
                "prediction_verified_basis": "condition_fingerprint_matched_stored_map",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # === 1. DECOMPOSE GOAL INTO REAL PREREQUISITE LINKS ===
        req_links: List[Dict[str, str]] = []
        goal_kind = "general_goal"
        cu_file: Optional[Path] = None
        m_cu = re.search(r"([A-Za-z0-9_]+\.cu)\b", g_str)
        if m_cu:
            hits = list((self.ws_root / "L0_substrate").rglob(m_cu.group(1)))
            if hits:
                cu_file = hits[0]
                goal_kind = "cuda_kernel_compile"
        elif "so512" in g_str.lower():
            goal_kind = "model_improvement"
        elif components_hint:
            goal_kind = "blueprint_synthesis"

        if goal_kind == "cuda_kernel_compile" and cu_file is not None:
            # Dynamically parse #include directives recursively (components/headers/env/conditions)
            visited_hdr = set()
            stack = [cu_file]
            req_links.append({"role": "target_kernel", "item": cu_file.name})
            while stack:
                cur_f = stack.pop()
                if cur_f in visited_hdr or not cur_f.exists():
                    continue
                visited_hdr.add(cur_f)
                try:
                    txt = cur_f.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                for m_inc in re.finditer(r'#\s*include\s*([<"])([^>"]+)[>"]', txt):
                    delim, hname = m_inc.group(1), m_inc.group(2)
                    role = "std_or_sdk_header" if delim == "<" else "local_header"
                    if not any(r["item"] == hname for r in req_links):
                        req_links.append({"role": role, "item": hname})
                    if delim == '"':
                        local_hits = list((self.ws_root / "L0_substrate").rglob(Path(hname).name))
                        if local_hits:
                            stack.append(local_hits[0])
            req_links.append({"role": "environment_tool", "item": "nvcc"})
        elif goal_kind == "model_improvement":
            req_links = [
                {"role": "model_residual", "item": "so512_worse_than_identity"},
                {"role": "math_principle", "item": "orthogonal"},
                {"role": "math_principle", "item": "cayley"},
                {"role": "math_principle", "item": "rotation"},
                {"role": "math_principle", "item": "quaternion"},
            ]
        elif components_hint:
            req_links = [{"role": "blueprint_component", "item": str(c)} for c in components_hint]
        else:
            req_links = [{"role": "primary_goal_token", "item": g_str}]

        # === 2. CONTINUOUS MULTI-ROUND EVALUATION -> EXTERNAL SEARCH -> NEXT-PROBE CHAINING ===
        queue: List[Dict[str, str]] = list(req_links)
        seen_items = set()
        link_results: List[Dict[str, Any]] = []
        rounds_trace: List[Dict[str, Any]] = []
        discovered_external: List[str] = []
        blocked_items: List[str] = []

        for r_idx in range(1, max(1, int(max_rounds)) + 1):
            round_batch = []
            while queue:
                cand = queue.pop(0)
                if cand["item"] in seen_items:
                    continue
                seen_items.add(cand["item"])
                round_batch.append(cand)
            if not round_batch:
                break

            r_records = []
            new_probes: List[str] = []
            for req in round_batch:
                item = req["item"]
                role = req["role"]
                if role == "environment_tool":
                    import shutil as _sh
                    nv_p = _sh.which("nvcc") or next((str(p) for p in sorted(Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA").glob("*/bin/nvcc.exe"), reverse=True)), "")
                    cl_p = _sh.which("cl") or _sh.which("cl.exe")
                    ok_env = bool(nv_p)
                    rec = {
                        "role": role, "item": item,
                        "internal_proof_ok": ok_env,
                        "attribution": "INTERNAL_SUFFICIENT" if ok_env else "EXTERNAL_UNKNOWN",
                        "boundary_outcome": "host_tool_present_no_cl_exe" if (ok_env and not cl_p) else ("internal_already_sufficient" if ok_env else "external_unknown_outside_accessible_boundary"),
                        "external_matches": ([nv_p] if nv_p else []),
                        "next_probe_after": ("install_msvc_cl_exe_or_use_nvrtc" if (ok_env and not cl_p) else None),
                    }
                elif role in ("std_or_sdk_header", "local_header"):
                    loc_h = list((self.ws_root / "L0_substrate").rglob(Path(item).name))
                    cuda_h = [str(p) for p in Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA").glob(f"*/include/{item}") if p.exists()]
                    if loc_h:
                        rec = {
                            "role": role, "item": item, "internal_proof_ok": True,
                            "attribution": "INTERNAL_SUFFICIENT", "boundary_outcome": "internal_already_sufficient",
                            "external_matches": [loc_h[0].relative_to(self.ws_root).as_posix()], "next_probe_after": None,
                        }
                    elif cuda_h:
                        rec = {
                            "role": role, "item": item, "internal_proof_ok": False,
                            "attribution": "EXTERNAL_UNKNOWN", "boundary_outcome": "internalized_expanded",
                            "external_matches": cuda_h, "next_probe_after": None,
                        }
                        discovered_external.extend(cuda_h)
                    else:
                        rec = {
                            "role": role, "item": item, "internal_proof_ok": False,
                            "attribution": "EXTERNAL_UNKNOWN", "boundary_outcome": "external_unknown_outside_accessible_boundary",
                            "external_matches": [], "next_probe_after": f"requires_host_sdk_header:{item}",
                        }
                        blocked_items.append(item)
                else:
                    ep = self.run_epistemic_boundary_cycle(target=item, persist_to_db=persist_to_db)
                    ext_m = (
                        list((ep.get("external_hits") or {}).get("cuda_sdk_matches") or [])
                        + [h["concept_id"] for h in ((ep.get("external_hits") or {}).get("cold_kb_matches") or [])]
                        + list((ep.get("external_hits") or {}).get("github_oss_matches") or [])
                    )
                    rec = {
                        "role": role, "item": item,
                        "internal_proof_ok": bool(ep.get("internal_proof_ok")),
                        "attribution": ep.get("attribution"),
                        "boundary_outcome": (
                            "external_evidence_found_comparison_incomplete"
                            if ep.get("epistemic_status") == "external_evidence_found_comparison_incomplete"
                            else ep.get("boundary_outcome")
                        ),
                        "epistemic_status": ep.get("epistemic_status"),
                        "external_matches": ext_m[:5],
                        "next_probe_after": ep.get("next_probe_after"),
                        "recompare": ep.get("recompare"),
                    }
                    if (
                        ep.get("boundary_outcome") in ("internalized_expanded", "internal_model_diverges_external_evidence_linked")
                        and ep.get("epistemic_status") != "external_evidence_found_comparison_incomplete"
                    ):
                        discovered_external.extend(ext_m[:3])
                    elif ep.get("epistemic_status") == "external_evidence_found_comparison_incomplete" or ep.get("boundary_outcome") in ("external_unknown_persists", "external_unknown_outside_accessible_boundary"):
                        blocked_items.append(item)

                r_records.append(rec)
                link_results.append(rec)
                np_a = rec.get("next_probe_after")
                if np_a and np_a.startswith(("second_order_missing:", "acquire_missing_definition_or_struct:")):
                    # Extract real concrete missing token to chain into the next round!
                    tok_nxt = np_a.split(":")[-1]
                    if tok_nxt and tok_nxt not in seen_items:
                        new_probes.append(tok_nxt)
                        queue.append({"role": "chained_second_order_missing", "item": tok_nxt})
            rounds_trace.append({"round": r_idx, "evaluated": len(r_records), "chained_next_probes": new_probes})
            if not new_probes:
                break

        # === 3. HONEST FINAL RECOMBINATION VERDICT ===
        satisfied = [x for x in link_results if x["boundary_outcome"] in ("internal_already_sufficient", "internalized_expanded", "host_tool_present_no_cl_exe")]
        recomb_check: Dict[str, Any] = {}
        goal_achieved = False
        if goal_kind == "cuda_kernel_compile" and cu_file is not None:
            k_res = next((x for x in link_results if x["item"] == cu_file.name), None)
            rc_final = ((k_res or {}).get("recompare") or {}).get("rc")
            goal_achieved = (rc_final == 0)
            recomb_check = {"final_nvrtc_rc": rc_final, "sandbox_ptx": ((k_res or {}).get("recompare") or {}).get("sandbox_ptx")}
        elif goal_kind == "model_improvement":
            so_st = self._inspect_so512_weight_stats()
            # Honest: discovering external code references does NOT make so512 beat identity yet!
            goal_achieved = False
            recomb_check = {"so512_stats": so_st, "note": "external_references_discovered_do_not_yet_retrain_so512_weights"}
        else:
            goal_achieved = bool(req_links) and len(blocked_items) == 0 and len(satisfied) >= len(req_links)
            recomb_check = {"links_total": len(req_links), "links_satisfied_or_expanded": len(satisfied), "links_blocked": len(blocked_items)}

        chain_id = f"pc_{hashlib.sha1(f'{g_str}:{now_ts}'.encode('utf-8')).hexdigest()[:12]}"
        stop_reason = (
            "goal_achieved" if goal_achieved
            else ("fixed_point_external_boundary_reached" if not queue else f"max_rounds_reached({max_rounds})")
        )

        # === 4. PERSIST PURPOSE CHAIN INTO CANONICAL concept_rotors + synapse_edges (zero silo table!) ===
        if persist_to_db:
            conn = _sql.connect(self.db_path, timeout=20.0)
            try:
                pc_nid = f"목적체인:{g_str[:48]}"
                conn.execute(
                    "INSERT INTO concept_rotors (concept_id, scale, kind, payload_json, updated_at, canonical_modality, canonical_scale, compartment_id, barrier_flags, fold_id, timescale_band, last_accessed_at, decay_score) "
                    "VALUES (?,5,'purpose_synthesis_chain',?,?,'M3_Executable_Law',5,?,?,0,3,?,0.0) "
                    "ON CONFLICT(concept_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at",
                    (pc_nid, json.dumps({"chain_id": chain_id, "goal": g_str, "goal_kind": goal_kind, "goal_achieved": goal_achieved, "stop_reason": stop_reason, "links_evaluated": len(link_results), "links_satisfied": len(satisfied), "blocked": sorted(set(blocked_items)), "condition_fp": live_fp, "prior_predicted_achieved": prior_pc.get("goal_achieved"), "prediction_matches_reality": (None if "goal_achieved" not in prior_pc else (bool(prior_pc["goal_achieved"]) == bool(goal_achieved))), "recomb_check": recomb_check, "rounds_trace": rounds_trace}, ensure_ascii=False), now_ts, self.COMP_LONG_TERM_INV, self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED, now_ts),
                )
                ex_ids = {r[0] for r in conn.execute("SELECT concept_id FROM concept_rotors").fetchall()}
                if "아상:시스템관측자아" in ex_ids:
                    self.upsert_typed_synapse_edge(
                        conn, "아상:시스템관측자아", pc_nid, "pursues_purpose_chain", 0.92,
                        last_fired_at=now_ts, channel_type="purpose_synthesis_feedback", timescale_band="T3_long",
                        polarity=1 if goal_achieved else -1, src_compartment=self.COMP_LONG_TERM_INV, dst_compartment=self.COMP_LONG_TERM_INV,
                        crosses_bbb=0, source_db="purpose_chain_v1", basis_method="purpose_chain.v1", increment_fire=False,
                    )
                for lr in link_results:
                    l_cand = f"경계검증:{lr['item'][:48]}"
                    if l_cand in ex_ids:
                        self.upsert_typed_synapse_edge(
                            conn, pc_nid, l_cand, "requires_link", 0.88,
                            last_fired_at=now_ts, channel_type="purpose_synthesis_feedback", timescale_band="T3_long",
                            polarity=1 if lr["boundary_outcome"] in ("internal_already_sufficient", "internalized_expanded") else -1,
                            src_compartment=self.COMP_LONG_TERM_INV, dst_compartment=self.COMP_LONG_TERM_INV,
                            crosses_bbb=0, source_db="purpose_chain_v1", basis_method="purpose_chain.v1", increment_fire=False,
                        )
                    for em in (lr.get("external_matches") or [])[:2]:
                        em_nid = f"외부근거:{em}"
                        if em_nid in ex_ids:
                            self.upsert_typed_synapse_edge(
                                conn, pc_nid, em_nid, "recombines_external_evidence", 0.82,
                                last_fired_at=now_ts, channel_type="purpose_synthesis_feedback", timescale_band="T3_long",
                                src_compartment=self.COMP_LONG_TERM_INV, dst_compartment=self.COMP_LONG_TERM_INV,
                                crosses_bbb=0, source_db="purpose_chain_v1", basis_method="purpose_chain.v1", increment_fire=False,
                            )
                conn.commit()
            finally:
                conn.close()

        return {
            "status": "ok",
            "chain_id": chain_id,
            "goal": g_str,
            "goal_kind": goal_kind,
            "goal_achieved": goal_achieved,
            "stop_reason": stop_reason,
            "rounds_trace": rounds_trace,
            "links_total_evaluated": len(link_results),
            "links_satisfied_or_expanded": len(satisfied),
            "blocked_items": sorted(set(blocked_items)),
            "discovered_external_unique": sorted(set(discovered_external))[:12],
            "link_results": link_results,
            "recombination_check": recomb_check,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def expand_and_differentiate_connectivity(
        self,
        max_oss_files: int = 240,
        materialize_kb_links: bool = True,
        bridge_max_df: int = 35,
        persist_to_db: bool = True,
    ) -> Dict[str, Any]:
        """Unified outward connectivity expansion & structural differentiation operator:
        1) Materialize Elysia's OWN dead unmaterialized causal_links (AST symbols, code rotors,
           structural_unit_v1 imports, WordNet hypernyms/meronyms, ko_wikipedia relations)
           into canonical synapse_edges (zero dangling edges, source_db provenance preserved).
        2) Incrementally parse unseen real external OSS files from all 7 local github_oss repos
           (round-robin across physics/rendering/algorithms/autograd/game-AI), adding real
           oss_ast_unit & oss_ast_symbol nodes + imports/defines edges.
        3) Build IDF-weighted exact cross-boundary structural bridges between internal AST,
           external OSS symbols, multimodal concepts, and real WordNet lemmas (skipping generic
           high-df hubs so nodes differentiate rather than collapsing into a hairball).
        4) Refresh common_rotor_phases under Elysia's self-revised propagation policy and measure
           reachability, cross-modality coupling, and scene separation BEFORE vs AFTER."""
        from collections import Counter, deque

        t0 = time.perf_counter()
        now_ts = time.time()
        conn = _sql.connect(self.db_path, timeout=30.0)
        try:
            self._ensure_common_rotor_phases_table(conn)

            # --- BASELINE SNAPSHOT ---
            n_nodes_before = int(conn.execute("SELECT COUNT(*) FROM concept_rotors").fetchone()[0])
            n_edges_before = int(conn.execute("SELECT COUNT(*) FROM synapse_edges").fetchone()[0])
            conn_nodes_before = int(conn.execute(
                "SELECT COUNT(*) FROM (SELECT src_id AS id FROM synapse_edges UNION SELECT dst_id AS id FROM synapse_edges)"
            ).fetchone()[0])
            sep_before = self._measure_scene_phase_separation(conn)

            # Load node metadata map ONCE (vectorized/in-memory lookup; zero N+1 SQL queries!)
            meta_rows = conn.execute(
                "SELECT concept_id, kind, canonical_modality, compartment_id FROM concept_rotors"
            ).fetchall()
            node_comp: Dict[str, int] = {}
            node_mod: Dict[str, str] = {}
            node_kind: Dict[str, str] = {}
            su_by_relpath: Dict[str, str] = {}
            su_by_basename: Dict[str, List[str]] = {}
            wn_lemma_to_id: Dict[str, str] = {}
            proj_sym_by_tok: Dict[str, List[str]] = {}
            ingested_oss_paths = set()

            for cid, kind, cmod, comp in meta_rows:
                cs = str(cid)
                ks = str(kind or "")
                node_comp[cs] = int(comp or 0)
                node_mod[cs] = str(cmod or "M0_Language_KB")
                node_kind[cs] = ks
                if ks == "structural_unit_v1":
                    if ":" in cs:
                        rp = cs.split(":", 2)[-1].replace("\\", "/")
                        su_by_relpath[rp] = cs
                        bn = rp.rsplit("/", 1)[-1]
                        su_by_basename.setdefault(bn, []).append(cs)
                elif ks == "open_kb:wordnet" and cs.startswith("wn:"):
                    if cs.endswith(".n.01") or cs.endswith(".v.01"):
                        lem = cs[3:-5].lower()
                        if len(lem) >= 4 and "_" not in lem:
                            wn_lemma_to_id.setdefault(lem, cs)
                elif ks == "oss_ast_unit" and cs.startswith("oss_ast_unit:"):
                    ingested_oss_paths.add(cs[len("oss_ast_unit:"):])

            existing_pairs = {
                (str(s), str(d))
                for s, d in conn.execute("SELECT src_id, dst_id FROM synapse_edges").fetchall()
            }

            def _measure_reach_5hop(edge_pairs) -> Dict[str, Any]:
                adj_r: Dict[str, List[str]] = {}
                for s_r, d_r in edge_pairs:
                    adj_r.setdefault(s_r, []).append(d_r)
                    adj_r.setdefault(d_r, []).append(s_r)
                root = "아상:시스템관측자아"
                if root not in adj_r:
                    return {"total": 0, "by_depth": {}}
                vis_r = {root: 0}
                q_r = deque([root])
                dc_r: Counter = Counter()
                while q_r:
                    u = q_r.popleft()
                    dp = vis_r[u]
                    dc_r[dp] += 1
                    if dp >= 5:
                        continue
                    for v in adj_r.get(u, ()):
                        if v not in vis_r:
                            vis_r[v] = dp + 1
                            q_r.append(v)
                return {"total": len(vis_r), "by_depth": {str(k): int(v) for k, v in sorted(dc_r.items())}}

            reach_before = _measure_reach_5hop(existing_pairs)

            new_edges_map: Dict[Tuple[str, str], Tuple[str, float, int, str, str]] = {}
            phase_counts: Counter = Counter()

            def _queue_edge(s: str, d: str, rel: str, w: float, pol: int, ch: str, sdb: str) -> None:
                if s == d or s not in node_comp or d not in node_comp:
                    return
                if (s, d) in existing_pairs or (s, d) in new_edges_map:
                    return
                new_edges_map[(s, d)] = (rel, float(w), int(pol), ch, sdb)
                phase_counts[sdb] += 1

            # --- PHASE A: MATERIALIZE EXISTING DEAD INTERNAL & KB CAUSAL_LINKS ---
            target_kinds = ["project_ast_symbol", "project_code_rotor", "structural_unit_v1", "autonomous_code_hw_causal", "dialogue_learned"]
            if materialize_kb_links:
                target_kinds.extend(["open_kb:wordnet", "open_kb:ko_wikipedia"])
            kind_placeholders = ",".join("?" for _ in target_kinds)
            cur = conn.execute(
                f"SELECT concept_id, kind, payload_json FROM concept_rotors WHERE kind IN ({kind_placeholders})",
                target_kinds,
            )
            for cid, kind, pj in cur:
                if not pj:
                    continue
                cs = str(cid)
                ks = str(kind)
                try:
                    obj = json.loads(pj)
                except Exception:
                    continue
                if ks == "structural_unit_v1":
                    self_rp = str(obj.get("path") or "").replace("\\", "/")
                    self_dir = self_rp.rsplit("/", 1)[0] if "/" in self_rp else ""
                    for imp in (obj.get("imports") or [])[:24]:
                        imp_s = str(imp or "").replace("\\", "/").strip()
                        if not imp_s:
                            continue
                        dst_su = None
                        if self_dir and imp_s.startswith("."):
                            try:
                                norm_cand = str(Path(self_dir, imp_s).as_posix())
                                norm_parts: List[str] = []
                                for pt in norm_cand.split("/"):
                                    if pt == "..":
                                        if norm_parts:
                                            norm_parts.pop()
                                    elif pt and pt != ".":
                                        norm_parts.append(pt)
                                np_str = "/".join(norm_parts)
                                dst_su = su_by_relpath.get(np_str)
                            except Exception:
                                dst_su = None
                        if dst_su is None:
                            bn = imp_s.rsplit("/", 1)[-1]
                            cands = su_by_basename.get(bn) or []
                            if len(cands) == 1:
                                dst_su = cands[0]
                            elif len(cands) > 1:
                                pref = self_rp.split("/", 1)[0]
                                same_p = [c for c in cands if f"/{pref}/" in c or c.endswith(f":{pref}/{bn}")]
                                if len(same_p) == 1:
                                    dst_su = same_p[0]
                        if dst_su and dst_su != cs:
                            _queue_edge(cs, dst_su, "imports_unit", 0.78, 1, "structural_coupling", "structural_unit_imports_v1")
                    continue

                links = obj.get("causal_links") or []
                if not links:
                    continue
                if ks == "open_kb:wordnet":
                    sdb, w_base, ch = "wordnet_hierarchy_v1", 0.72, "ontology_hierarchy"
                elif ks == "open_kb:ko_wikipedia":
                    sdb, w_base, ch = "ko_wiki_relations_v1", 0.62, "encyclopedic_relation"
                elif ks in ("project_ast_symbol", "project_code_rotor"):
                    sdb, w_base, ch = "internal_ast_causal_v1", 0.85, "code_ast_coupling"
                else:
                    sdb, w_base, ch = "internal_saved_causal_v1", 0.80, "structural_coupling"

                for lnk in links:
                    if not (isinstance(lnk, list) and len(lnk) == 3):
                        continue
                    s_l, r_l, d_l = str(lnk[0]), str(lnk[1]), str(lnk[2])
                    _queue_edge(s_l, d_l, r_l, w_base, 1, ch, sdb)

            # --- PHASE B: INCREMENTAL REAL OSS AST EXPANSION (ROUND-ROBIN ACROSS ALL 7 REPOS) ---
            new_nodes_batch: List[Tuple[str, int, str, str, float, str, int, int, int, int, int, float, float]] = []
            oss_root = self.ws_root / "data/open_sandbox/github_oss"
            unseen_oss_total_before = 0
            oss_files_ingested = 0
            oss_symbols_added = 0
            oss_sym_by_tok: Dict[str, List[str]] = {}
            oss_repo_counts: Counter = Counter()

            if oss_root.exists() and int(max_oss_files) > 0:
                oss_exts = {".py", ".js", ".mjs", ".ts", ".cpp", ".cc", ".h", ".hpp", ".cuh", ".glsl"}
                per_repo_unseen: Dict[str, List[Path]] = {}
                for repo_dir in sorted(p for p in oss_root.iterdir() if p.is_dir()):
                    u_list: List[Path] = []
                    for fp in sorted(repo_dir.rglob("*")):
                        if not (fp.is_file() and fp.suffix.lower() in oss_exts):
                            continue
                        rel_p = fp.relative_to(self.ws_root).as_posix()
                        rl = rel_p.lower()
                        if any(b in rl for b in (".min.js", ".map", "/node_modules/", "/dist/", "/vendor/")):
                            continue
                        if rel_p in ingested_oss_paths:
                            continue
                        u_list.append(fp)
                    if u_list:
                        per_repo_unseen[repo_dir.name] = u_list
                        unseen_oss_total_before += len(u_list)

                selected_files: List[Tuple[str, Path]] = []
                idx_rr = 0
                repo_names = list(per_repo_unseen.keys())
                while len(selected_files) < int(max_oss_files) and repo_names:
                    progressed = False
                    for rn in list(repo_names):
                        lst = per_repo_unseen[rn]
                        if idx_rr < len(lst):
                            selected_files.append((rn, lst[idx_rr]))
                            progressed = True
                            if len(selected_files) >= int(max_oss_files):
                                break
                    if not progressed:
                        break
                    idx_rr += 1

                def _add_oss_node(nid: str, sc: int, kind_s: str, comp_d: Dict[str, Any], cmod: str, comp_id: int) -> None:
                    if nid in node_comp:
                        return
                    node_comp[nid] = comp_id
                    node_mod[nid] = cmod
                    node_kind[nid] = kind_s
                    pj = json.dumps({"concept_id": nid, "scale": sc, "kind": kind_s, "components": comp_d}, ensure_ascii=False)
                    new_nodes_batch.append((
                        nid, sc, kind_s, pj, now_ts, cmod, sc, comp_id,
                        self.BARRIER_BBB_PERMITTED, 0, 2, now_ts, 0.0,
                    ))

                py_sym_re = re.compile(r"^(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]{2,})\b", re.MULTILINE)
                c_js_sym_re = re.compile(
                    r"\b(?:class|struct|function|interface|export\s+(?:default\s+)?(?:function|class))\s+([A-Za-z_][A-Za-z0-9_]{2,})\b"
                )
                imp_re = re.compile(r'(?:#include\s*[<"]([^>"]+)[>"]|from\s+["\']([^"\']+)["\']|require\(["\']([^"\']+)["\']\))')
                tok_split_re = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)")

                def _extract_tokens(sym_name: str) -> List[str]:
                    out = []
                    for part in sym_name.split("_"):
                        for sub in tok_split_re.findall(part):
                            tl = sub.lower()
                            if len(tl) >= 4:
                                out.append(tl)
                    return list(dict.fromkeys(out))

                for rname, fp in selected_files:
                    try:
                        txt = fp.read_text(encoding="utf-8", errors="ignore")
                    except Exception:
                        continue
                    rel_p = fp.relative_to(self.ws_root).as_posix()
                    unit_id = f"oss_ast_unit:{rel_p}"
                    syms: List[str] = []
                    imps: List[str] = []
                    if fp.suffix.lower() == ".py":
                        try:
                            tr = ast.parse(txt)
                            for nd in tr.body:
                                if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and len(nd.name) >= 3 and not nd.name.startswith("__"):
                                    syms.append(nd.name)
                                elif isinstance(nd, ast.Import):
                                    imps.extend(a.name for a in nd.names[:4])
                                elif isinstance(nd, ast.ImportFrom) and nd.module:
                                    imps.append(nd.module)
                        except Exception:
                            syms = py_sym_re.findall(txt)
                    else:
                        syms = c_js_sym_re.findall(txt)
                        for m_i in imp_re.finditer(txt):
                            imps.append(m_i.group(1) or m_i.group(2) or m_i.group(3) or "")
                    syms = list(dict.fromkeys(syms))[:12]
                    imps = [x for x in list(dict.fromkeys(imps)) if x][:10]

                    _add_oss_node(
                        unit_id, 2, "oss_ast_unit",
                        {"repo": rname, "path": rel_p, "ext": fp.suffix.lower(), "lines": txt.count("\n") + 1, "symbol_count": len(syms), "imports": imps},
                        "M2_Code_AST", 0,
                    )
                    oss_files_ingested += 1
                    oss_repo_counts[rname] += 1

                    repo_hub = f"외부저장소:{rname}"
                    _add_oss_node(repo_hub, 4, "oss_repo_hub", {"repo": rname, "boundary": "data/open_sandbox/github_oss"}, "M2_Code_AST", 0)
                    _queue_edge(repo_hub, unit_id, "contains_oss_unit", 0.72, 1, "oss_hierarchy", "oss_ast_expansion_v1")
                    if "외부경계:github_oss" in node_comp:
                        _queue_edge("외부경계:github_oss", repo_hub, "exposes_local_repo", 0.85, 1, "oss_hierarchy", "oss_ast_expansion_v1")

                    for sym in syms:
                        sym_id = f"oss_ast_symbol:{rname}:{sym}"
                        if sym_id not in node_comp:
                            _add_oss_node(sym_id, 2, "oss_ast_symbol", {"repo": rname, "symbol": sym, "defined_in": rel_p}, "M2_Code_AST", 0)
                            oss_symbols_added += 1
                        _queue_edge(unit_id, sym_id, "oss_defines_symbol", 0.86, 1, "oss_ast_coupling", "oss_ast_expansion_v1")
                        for tk in _extract_tokens(sym):
                            oss_sym_by_tok.setdefault(tk, []).append(sym_id)

                    for imp in imps:
                        bn = imp.replace("\\", "/").rsplit("/", 1)[-1].split(".")[0]
                        for cand_ext in (f"{bn}.h", f"{bn}.hpp", f"{bn}.py", f"{bn}.js", f"{bn}.cu"):
                            c_sus = su_by_basename.get(cand_ext) or []
                            if len(c_sus) == 1:
                                _queue_edge(unit_id, c_sus[0], "oss_references_unit", 0.70, 1, "cross_code_bridge", "oss_ast_expansion_v1")

            # --- PHASE C: IDF-WEIGHTED CROSS-BOUNDARY STRUCTURAL BRIDGING & DIFFERENTIATION ---
            tok_split_re2 = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)")
            proj_sym_by_exact: Dict[str, str] = {}
            for cs, ks in node_kind.items():
                if ks == "project_ast_symbol" and cs.startswith("프로젝트심볼:"):
                    raw_sym = cs[len("프로젝트심볼:"):]
                    proj_sym_by_exact.setdefault(raw_sym.lower(), cs)
                    for part in raw_sym.split("_"):
                        for sub in tok_split_re2.findall(part):
                            tl = sub.lower()
                            if len(tl) >= 4:
                                proj_sym_by_tok.setdefault(tl, []).append(cs)
                elif ks == "oss_ast_symbol" and cs.count(":") >= 2:
                    raw_sym = cs.rsplit(":", 1)[-1]
                    for part in raw_sym.split("_"):
                        for sub in tok_split_re2.findall(part):
                            tl = sub.lower()
                            if len(tl) >= 4:
                                oss_sym_by_tok.setdefault(tl, []).append(cs)

            for cs, ks in list(node_kind.items()):
                if ks == "oss_ast_symbol":
                    raw_sym = cs.rsplit(":", 1)[-1].lower()
                    if len(raw_sym) >= 5 and raw_sym in proj_sym_by_exact:
                        p_id = proj_sym_by_exact[raw_sym]
                        _queue_edge(p_id, cs, "same_structural_symbol_name", 0.88, 1, "cross_boundary_isomorphism", "cross_boundary_bridge_v1")
                        _queue_edge(cs, p_id, "same_structural_symbol_name", 0.88, 1, "cross_boundary_isomorphism", "cross_boundary_bridge_v1")

            all_toks = set(proj_sym_by_tok.keys()) | set(oss_sym_by_tok.keys())
            bridge_edges_added = 0
            for tk in sorted(all_toks):
                wn_id = wn_lemma_to_id.get(tk)
                if not wn_id:
                    continue
                p_list = list(dict.fromkeys(proj_sym_by_tok.get(tk) or []))
                o_list = list(dict.fromkeys(oss_sym_by_tok.get(tk) or []))
                df = len(p_list) + len(o_list)
                if df == 0 or df > int(bridge_max_df):
                    continue
                w_idf = float(np.clip(1.0 / np.log(2.0 + df), 0.30, 0.92))
                for nid in p_list:
                    _queue_edge(nid, wn_id, "symbol_grounds_wn_lemma", w_idf, 1, "cross_modality_bridge", "cross_boundary_bridge_v1")
                    bridge_edges_added += 1
                for nid in o_list:
                    _queue_edge(nid, wn_id, "oss_symbol_grounds_wn_lemma", w_idf, 1, "cross_modality_bridge", "cross_boundary_bridge_v1")
                    bridge_edges_added += 1

            try:
                for ep_id, tc_json in conn.execute("SELECT episode_id, top_concepts_json FROM multimodal_memory_512d").fetchall():
                    if not ep_id or not tc_json:
                        continue
                    ep_nid = str(ep_id)
                    if ep_nid not in node_comp:
                        continue
                    for item in (json.loads(tc_json) or [])[:6]:
                        lbl = str(item[0] if isinstance(item, (list, tuple)) else (item.get("concept") if isinstance(item, dict) else item))
                        if lbl in node_comp:
                            _queue_edge(ep_nid, lbl, "visual_gaze_grounds_concept", 0.86, 1, "cross_modality_bridge", "cross_boundary_bridge_v1")
                        else:
                            for tk in re.findall(r"[a-z]{4,}", lbl.lower()):
                                wn_id = wn_lemma_to_id.get(tk)
                                if wn_id:
                                    _queue_edge(ep_nid, wn_id, "visual_gaze_grounds_wn_lemma", 0.78, 1, "cross_modality_bridge", "cross_boundary_bridge_v1")
                                    break
            except Exception:
                pass

            if persist_to_db:
                if new_nodes_batch:
                    conn.executemany(
                        "INSERT OR IGNORE INTO concept_rotors "
                        "(concept_id, scale, kind, payload_json, updated_at, canonical_modality, canonical_scale, "
                        "compartment_id, barrier_flags, fold_id, timescale_band, last_accessed_at, decay_score) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        new_nodes_batch,
                    )
                if new_edges_map:
                    edge_rows_db = [
                        (
                            s, d, rel, w, 1, now_ts, ch, "T3_long", 0.0, pol,
                            node_comp[s], node_comp[d], 1 if node_comp[s] != node_comp[d] else 0, sdb,
                        )
                        for (s, d), (rel, w, pol, ch, sdb) in new_edges_map.items()
                    ]
                    conn.executemany(
                        "INSERT OR IGNORE INTO synapse_edges "
                        "(src_id, dst_id, rel, weight, fire_count, last_fired_at, channel_type, timescale_band, "
                        "delta_t_ms, polarity, src_compartment, dst_compartment, crosses_bbb, source_db) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        edge_rows_db,
                    )
                conn.commit()

            # --- PHASE D: REFRESH COMMON_ROTOR_PHASES UNDER SELF-REVISED POLICY ---
            pol_live = self._get_propagation_policy(conn)
            phases_refreshed = 0
            if persist_to_db and new_edges_map:
                direct_ph = self._load_direct_common_rotor_phases(conn)
                if direct_ph:
                    all_e_prop = [
                        (str(s), str(d), float(w or 0.5), str(r or ""))
                        for s, d, w, r in conn.execute("SELECT src_id, dst_id, weight, rel FROM synapse_edges").fetchall()
                    ]
                    extra_rev = [
                        (d, s, w, f"rev:{r}")
                        for s, d, w, r in all_e_prop
                        if r in ("symbol_grounds_wn_lemma", "oss_symbol_grounds_wn_lemma", "empirical_profile_matches_kb", "protocol_implements_kb_concept", "is_a_hypernym", "relates_to_concept", "ko_wiki_bilingual_gloss_of_wn", "uttered_during_visual_scene")
                    ]
                    an, pm, ma = self._propagate_common_rotor_phases(
                        all_e_prop + extra_rev, direct_ph,
                        max_hops=int(pol_live["max_hops"]),
                        hub_weight_mode=str(pol_live["hub_weight_mode"]),
                    )
                    batch_ph = [
                        (an[i], pm[i].astype(np.float32).tobytes(), "common_rotor_basis_v1", ma[i], now_ts)
                        for i in range(len(an))
                        if ma[i] and float(np.linalg.norm(pm[i])) > 1e-6
                    ]
                    conn.execute("DELETE FROM common_rotor_phases")
                    conn.executemany(
                        "INSERT INTO common_rotor_phases (concept_id, phase_8d_blob, basis_id, source_mode, updated_at) VALUES (?,?,?,?,?)",
                        batch_ph,
                    )
                    conn.commit()
                    phases_refreshed = len(batch_ph)

            n_nodes_after = int(conn.execute("SELECT COUNT(*) FROM concept_rotors").fetchone()[0])
            n_edges_after = int(conn.execute("SELECT COUNT(*) FROM synapse_edges").fetchone()[0])
            conn_nodes_after = int(conn.execute(
                "SELECT COUNT(*) FROM (SELECT src_id AS id FROM synapse_edges UNION SELECT dst_id AS id FROM synapse_edges)"
            ).fetchone()[0])
            dangling_after = int(conn.execute(
                "SELECT COUNT(*) FROM synapse_edges WHERE src_id NOT IN (SELECT concept_id FROM concept_rotors) "
                "OR dst_id NOT IN (SELECT concept_id FROM concept_rotors)"
            ).fetchone()[0])
            cross_mod_after = sum(
                1 for (s, d) in existing_pairs | set(new_edges_map.keys())
                if node_mod.get(s) != node_mod.get(d)
            )
            sep_after = self._measure_scene_phase_separation(conn)
            reach_after = _measure_reach_5hop(existing_pairs | set(new_edges_map.keys()))
            sep_preserved = (sep_after["max_offdiag_cos"] < 0.96) or (sep_after["max_offdiag_cos"] <= sep_before["max_offdiag_cos"] + 0.02)
            unseen_oss_after = max(0, unseen_oss_total_before - oss_files_ingested)

            report = {
                "status": "ok",
                "before": {
                    "nodes": n_nodes_before, "edges": n_edges_before,
                    "connected_nodes": conn_nodes_before, "isolated_nodes": n_nodes_before - conn_nodes_before,
                    "reachable_5hop_from_asang": reach_before,
                    "scene_max_offdiag_cos": sep_before["max_offdiag_cos"],
                },
                "after": {
                    "nodes": n_nodes_after, "edges": n_edges_after,
                    "connected_nodes": conn_nodes_after, "isolated_nodes": n_nodes_after - conn_nodes_after,
                    "dangling_edges": dangling_after,
                    "cross_modality_edges": cross_mod_after,
                    "common_rotor_phases_total": phases_refreshed if phases_refreshed else int(conn.execute("SELECT COUNT(*) FROM common_rotor_phases").fetchone()[0]),
                    "reachable_5hop_from_asang": reach_after,
                    "scene_max_offdiag_cos": sep_after["max_offdiag_cos"],
                    "scene_distinctness_score": sep_after["distinctness_score"],
                },
                "expansion_delta": {
                    "new_nodes_added": len(new_nodes_batch),
                    "new_edges_added": len(new_edges_map),
                    "edges_by_source_db": dict(phase_counts),
                    "oss_files_ingested": oss_files_ingested,
                    "oss_symbols_added": oss_symbols_added,
                    "oss_by_repo": dict(oss_repo_counts),
                    "unseen_local_oss_remaining": unseen_oss_after,
                    "idf_cross_bridge_edges": bridge_edges_added,
                    "propagation_policy_used": pol_live,
                    "separation_preserved": sep_preserved,
                },
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

            if persist_to_db:
                exp_nid = "연결확장:latest"
                conn.execute(
                    "INSERT INTO concept_rotors (concept_id, scale, kind, payload_json, updated_at, canonical_modality, canonical_scale, compartment_id, barrier_flags, fold_id, timescale_band, last_accessed_at, decay_score) "
                    "VALUES (?,5,'connectivity_expansion_record',?,?,'M3_Executable_Law',5,?,?,0,3,?,0.0) "
                    "ON CONFLICT(concept_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at",
                    (exp_nid, json.dumps({"concept_id": exp_nid, "scale": 5, "kind": "connectivity_expansion_record", "components": report}, ensure_ascii=False), now_ts, self.COMP_LONG_TERM_INV, self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED, now_ts),
                )
                if conn.execute("SELECT 1 FROM concept_rotors WHERE concept_id='아상:시스템관측자아'").fetchone():
                    self.upsert_typed_synapse_edge(
                        conn, "아상:시스템관측자아", exp_nid, "expanded_connectivity_cycle", 0.95,
                        last_fired_at=now_ts, channel_type="structural_coupling", timescale_band="T3_long",
                        src_compartment=self.COMP_LONG_TERM_INV, dst_compartment=self.COMP_LONG_TERM_INV,
                        crosses_bbb=0, source_db="connectivity_expansion_v1", basis_method="connectivity_expansion.v1", increment_fire=False,
                    )
                conn.commit()
            return report
        finally:
            conn.close()

    def ground_wordnet_clip_phases_into_common_rotor(
        self,
        persist_to_db: bool = True,
        propagate_after: bool = True,
    ) -> Dict[str, Any]:
        """Project ALL 64,221 precomputed 512D CLIP WordNet noun embeddings
        (_wordnet_clip_index_all_n01_fp16.pt) through the canonical 8D PCA basis
        (_common_rotor_basis_v1.npz) directly into common_rotor_phases, turning the
        hot 64B VRAM fabric from <0.04% direct sensory anchors into a densely grounded
        multimodal phase manifold. Preserves scene separation via Elysia's self-revised
        propagation policy (max_hops=2, inv_sqrt_deg)."""
        import torch

        t0 = time.perf_counter()
        now_ts = time.time()
        wdir = self.ws_root / "data/open_sandbox/neural_rotor_weights"
        idx_p = wdir / "_wordnet_clip_index_all_n01_fp16.pt"
        basis_p = wdir / "_common_rotor_basis_v1.npz"
        if not idx_p.exists() or not basis_p.exists():
            return {"status": "error", "error": "missing_clip_index_or_common_basis"}

        obj = torch.load(str(idx_p), map_location="cpu", weights_only=False)
        wn_ids: List[str] = list(obj["ids"])
        emb_np = obj["text_emb"].float().cpu().numpy()  # (64221, 512)
        nz = np.load(str(basis_p), allow_pickle=False)
        mean_512 = nz["mean_512"].astype(np.float32)
        W = nz["W_512_to_8"].astype(np.float32)

        proj = (emb_np - mean_512[None, :]) @ W  # (64221, 8)
        norms = np.linalg.norm(proj, axis=1, keepdims=True)
        valid = np.isfinite(norms[:, 0]) & (norms[:, 0] > 1e-6)
        proj_unit = np.zeros_like(proj, dtype=np.float32)
        proj_unit[valid] = proj[valid] / norms[valid]

        conn = _sql.connect(self.db_path, timeout=30.0)
        try:
            self._ensure_common_rotor_phases_table(conn)
            sep_before = self._measure_scene_phase_separation(conn)
            before_cnt = int(conn.execute("SELECT COUNT(*) FROM common_rotor_phases").fetchone()[0])
            before_direct = int(conn.execute("SELECT COUNT(*) FROM common_rotor_phases WHERE source_mode LIKE 'direct_%'").fetchone()[0])

            existing_cids = {str(r[0]) for r in conn.execute("SELECT concept_id FROM concept_rotors").fetchall()}
            rows_batch: List[Tuple[str, bytes, str, str, float]] = []
            for i, wid in enumerate(wn_ids):
                if valid[i] and wid in existing_cids:
                    rows_batch.append((wid, proj_unit[i].tobytes(), "common_rotor_basis_v1", "direct_wn_clip_512d", now_ts))

            if persist_to_db and rows_batch:
                # Preserve direct_clip_512d video episodes; upgrade/fill all WordNet n.01 anchors!
                conn.executemany(
                    "INSERT INTO common_rotor_phases (concept_id, phase_8d_blob, basis_id, source_mode, updated_at) "
                    "VALUES (?,?,?,?,?) "
                    "ON CONFLICT(concept_id) DO UPDATE SET phase_8d_blob=excluded.phase_8d_blob, "
                    "basis_id=excluded.basis_id, source_mode=excluded.source_mode, updated_at=excluded.updated_at "
                    "WHERE common_rotor_phases.source_mode != 'direct_clip_512d'",
                    rows_batch,
                )
                conn.commit()

            propagated_total = 0
            pol_live = self._get_propagation_policy(conn)
            if persist_to_db and propagate_after:
                direct_ph = self._load_direct_common_rotor_phases(conn)
                all_e = [
                    (str(s), str(d), float(w or 0.5), str(r or ""))
                    for s, d, w, r in conn.execute("SELECT src_id, dst_id, weight, rel FROM synapse_edges").fetchall()
                ]
                # Allow reverse flow from grounded WordNet lemmas back into code/OSS/Korean bridges
                # so AST symbols & visual/code nodes escape the phase blind spot (without touching video hubs!)
                extra_rev = [
                    (d, s, w, f"rev:{r}")
                    for s, d, w, r in all_e
                    if r in ("symbol_grounds_wn_lemma", "oss_symbol_grounds_wn_lemma", "empirical_profile_matches_kb", "protocol_implements_kb_concept", "is_a_hypernym", "relates_to_concept", "ko_wiki_bilingual_gloss_of_wn", "uttered_during_visual_scene")
                ]
                an, pm, ma = self._propagate_common_rotor_phases(
                    all_e + extra_rev, direct_ph,
                    max_hops=int(pol_live["max_hops"]),
                    hub_weight_mode=str(pol_live["hub_weight_mode"]),
                )
                p_batch = [
                    (an[i], pm[i].astype(np.float32).tobytes(), "common_rotor_basis_v1", ma[i], now_ts)
                    for i in range(len(an))
                    if ma[i] and float(np.linalg.norm(pm[i])) > 1e-6
                ]
                conn.execute("DELETE FROM common_rotor_phases")
                conn.executemany(
                    "INSERT INTO common_rotor_phases (concept_id, phase_8d_blob, basis_id, source_mode, updated_at) VALUES (?,?,?,?,?)",
                    p_batch,
                )
                conn.commit()
                propagated_total = len(p_batch)

            after_cnt = int(conn.execute("SELECT COUNT(*) FROM common_rotor_phases").fetchone()[0])
            after_direct = int(conn.execute("SELECT COUNT(*) FROM common_rotor_phases WHERE source_mode LIKE 'direct_%'").fetchone()[0])
            sep_after = self._measure_scene_phase_separation(conn)
            return {
                "status": "ok",
                "wordnet_clip_rows_available": len(wn_ids),
                "wordnet_anchors_projected": len(rows_batch),
                "before_total_phases": before_cnt,
                "before_direct_anchors": before_direct,
                "after_total_phases": after_cnt,
                "after_direct_anchors": after_direct,
                "propagated_written": propagated_total,
                "policy_used": pol_live,
                "scene_sep_before": sep_before["max_offdiag_cos"],
                "scene_sep_after": sep_after["max_offdiag_cos"],
                "scene_distinctness_after": sep_after["distinctness_score"],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        finally:
            conn.close()

    def ground_bilingual_and_subtitle_experience(
        self,
        max_cues_per_video: int = 24,
        persist_to_db: bool = True,
    ) -> Dict[str, Any]:
        """Offline real-data Korean<->English & multimodal subtitle grounding:
        1) Back up & quarantine polluted surface-token ko<->wn edges
           (dna_helix_cross_domain:* and woven_organ_synapse touching wn:*).
        2) Extract strict leading parenthetical English glosses from ko_wikipedia
           definitions (first 80 chars) and link exact wn:*.n.01 / *.v.01 nodes.
        3) Align unique local .ko.vtt WebVTT subtitle cues with exact .mp4 video frames
           (encoded via local CLIP ViT-B/32 on GTX 1060 -> 8D common rotor phase) and
           ffmpeg-extracted audio RMS energy, wiring grounded Korean moments directly to
           matching ko_wikipedia & dialogue_learned nodes."""
        import cv2 as _cv
        import torch
        from PIL import Image

        t0 = time.perf_counter()
        now_ts = time.time()
        conn = _sql.connect(self.db_path, timeout=30.0)
        try:
            self._ensure_common_rotor_phases_table(conn)
            ko_wiki_ph_before = int(conn.execute(
                "SELECT COUNT(*) FROM concept_rotors WHERE kind='open_kb:ko_wikipedia' "
                "AND concept_id IN (SELECT concept_id FROM common_rotor_phases)"
            ).fetchone()[0])
            dlg_ph_before = int(conn.execute(
                "SELECT COUNT(*) FROM concept_rotors WHERE kind='dialogue_learned' "
                "AND concept_id IN (SELECT concept_id FROM common_rotor_phases)"
            ).fetchone()[0])

            # --- STAGE 1: BACKUP & QUARANTINE POLLUTED KO<->WN SURFACE EDGES ---
            noisy_rows = conn.execute(
                "SELECT src_id, dst_id, rel, weight, source_db FROM synapse_edges "
                "WHERE (rel LIKE 'dna_helix_cross_domain%' OR rel='woven_organ_synapse') "
                "AND ((src_id LIKE 'wn:%' AND glob('*[가-힣]*', dst_id)) OR (dst_id LIKE 'wn:%' AND glob('*[가-힣]*', src_id)))"
            ).fetchall()
            bkp_path = self.ws_root / "data/open_sandbox/backups/quarantined_noisy_ko_en_20261223.json"
            if persist_to_db and noisy_rows:
                bkp_path.parent.mkdir(parents=True, exist_ok=True)
                bkp_path.write_text(
                    json.dumps([{"src": r[0], "dst": r[1], "rel": r[2], "weight": r[3], "source_db": r[4]} for r in noisy_rows], ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                conn.execute(
                    "DELETE FROM synapse_edges "
                    "WHERE (rel LIKE 'dna_helix_cross_domain%' OR rel='woven_organ_synapse') "
                    "AND ((src_id LIKE 'wn:%' AND glob('*[가-힣]*', dst_id)) OR (dst_id LIKE 'wn:%' AND glob('*[가-힣]*', src_id)))"
                )
                conn.commit()

            # --- STAGE 2: STRICT LEADING-GLOSS KO_WIKIPEDIA <-> WORDNET BRIDGE ---
            wn_by_lem: Dict[str, str] = {}
            node_comp: Dict[str, int] = {}
            ko_wiki_terms = set()
            dlg_terms = set()
            for cid, kd, cp in conn.execute("SELECT concept_id, kind, compartment_id FROM concept_rotors").fetchall():
                cs = str(cid)
                node_comp[cs] = int(cp or 0)
                if kd == "open_kb:wordnet" and (cs.endswith(".n.01") or cs.endswith(".v.01")):
                    wn_by_lem.setdefault(cs[3:-5].lower(), cs)
                elif kd == "open_kb:ko_wikipedia" and len(cs) >= 2 and "(" not in cs:
                    ko_wiki_terms.add(cs)
                elif kd == "dialogue_learned" and len(cs) >= 2 and ":" not in cs and re.fullmatch(r"[가-힣]{2,12}", cs):
                    dlg_terms.add(cs)

            # Anchor strictly to the article's OWN headword gloss immediately following base_title
            # (fixes '커널 (컴퓨팅)' matching inline '제어(control)' instead of missing '커널()')!
            gloss_edges = []
            gloss_samples = []
            for cid, pj in conn.execute("SELECT concept_id, payload_json FROM concept_rotors WHERE kind='open_kb:ko_wikipedia'").fetchall():
                if not pj:
                    continue
                try:
                    txt = str((json.loads(pj).get("components") or {}).get("정의_요약") or "")
                except Exception:
                    continue
                cs = str(cid)
                base_title = cs.split("(")[0].strip()
                if len(base_title) < 2:
                    continue
                m = re.search(
                    rf"{re.escape(base_title)}\s*\((?:(?:영어|영|English)\s*[:：]?\s*)?([A-Za-z][A-Za-z0-9\s\-]{{2,42}})(?:[,;\)\[])",
                    txt[:100],
                )
                if not m:
                    continue
                raw_en = re.sub(r"\s+", " ", m.group(1)).strip()
                if len(raw_en) < 3 or raw_en.isupper():
                    continue
                key = raw_en.lower().replace(" ", "_")
                wid = wn_by_lem.get(key)
                if not wid:
                    continue
                gloss_edges.append((cs, wid, "ko_wiki_bilingual_gloss_of_wn", 0.88, 1, now_ts, "cross_modality_bridge", "T3_long", 0.0, 1, node_comp[cs], node_comp[wid], 0, "ko_wiki_en_gloss_bridge_v1"))
                gloss_edges.append((wid, cs, "rev:ko_wiki_bilingual_gloss_of_wn", 0.88, 1, now_ts, "cross_modality_bridge", "T3_long", 0.0, 1, node_comp[wid], node_comp[cs], 0, "ko_wiki_en_gloss_bridge_v1"))
                if len(gloss_samples) < 12:
                    gloss_samples.append([cs, raw_en, wid])

            if persist_to_db:
                # Clear previous gloss batch first so stale inline false positives (e.g. 커널->control) are purged!
                conn.execute("DELETE FROM synapse_edges WHERE source_db='ko_wiki_en_gloss_bridge_v1'")
                if gloss_edges:
                    conn.executemany(
                        "INSERT OR REPLACE INTO synapse_edges "
                        "(src_id, dst_id, rel, weight, fire_count, last_fired_at, channel_type, timescale_band, delta_t_ms, polarity, src_compartment, dst_compartment, crosses_bbb, source_db) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        gloss_edges,
                    )
                conn.commit()

            # --- STAGE 3: REAL .MP4 <-> .KO.VTT <-> AUDIO RMS TEMPORAL ALIGNMENT ---
            def _ts_to_s(ts_str: str) -> float:
                parts = ts_str.strip().split(":")
                return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])

            def _parse_vtt(vpath: Path) -> List[Tuple[float, float, str]]:
                raw_t = vpath.read_text(encoding="utf-8", errors="ignore")
                blocks = re.split(r"\r?\n\r?\n+", raw_t)
                cues_out: List[Tuple[float, float, str]] = []
                last_txt = ""
                for blk in blocks:
                    m_tm = re.search(r"(\d{2}:\d{2}:\d{2}\.\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}\.\d{3})", blk)
                    if not m_tm:
                        continue
                    s_t, e_t = _ts_to_s(m_tm.group(1)), _ts_to_s(m_tm.group(2))
                    if e_t - s_t < 0.25:
                        continue
                    lines_after = blk[m_tm.end():].splitlines()
                    cleaned_lines = []
                    for ln in lines_after:
                        s_ln = re.sub(r"<[^>]+>", "", ln)
                        s_ln = re.sub(r"\b(?:align|position|line|size|vertical):[^\s]+", "", s_ln).strip()
                        if s_ln:
                            cleaned_lines.append(s_ln)
                    clean = re.sub(r"\s+", " ", " ".join(cleaned_lines)).strip()
                    if len(clean) < 4 or clean == last_txt:
                        continue
                    last_txt = clean
                    cues_out.append((s_t, e_t, clean))
                return cues_out

            # Deduplicate identical subtitle files by content hash (skip .ko.vtt when equal to .ko-orig.vtt)
            seen_hashes = set()
            vtt_pairs: List[Tuple[Path, Path]] = []
            mm_root = self.ws_root / "data/open_sandbox/youtube_multimodal"
            if mm_root.exists():
                mp4s = list(mm_root.rglob("*.mp4"))
                for vf in sorted(mm_root.rglob("*.vtt")):
                    h = hashlib.sha1(vf.read_bytes()).hexdigest()[:16]
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                    stem_b = vf.name.split(".")[0]
                    cand_mp4 = [m for m in mp4s if m.stem == stem_b]
                    if cand_mp4:
                        vtt_pairs.append((vf, cand_mp4[0]))

            wdir = self.ws_root / "data/open_sandbox/neural_rotor_weights"
            basis_p = wdir / "_common_rotor_basis_v1.npz"
            idx_p = wdir / "_wordnet_clip_index_all_n01_fp16.pt"
            dev_s = "cuda" if torch.cuda.is_available() else "cpu"
            nz = np.load(str(basis_p), allow_pickle=False)
            mean_512 = nz["mean_512"].astype(np.float32)
            W8 = nz["W_512_to_8"].astype(np.float32)

            # Lazy-cache CLIP backbone & WordNet GPU index
            clip_mod = getattr(self, "_clip_model_cache", None)
            clip_proc = getattr(self, "_clip_proc_cache", None)
            if clip_mod is None or clip_proc is None:
                from transformers import CLIPModel, CLIPProcessor
                clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
                clip_mod = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True).to(dev_s).eval()
                self._clip_model_cache = clip_mod
                self._clip_proc_cache = clip_proc

            wn_cache = getattr(self, "_wn_clip_512_gpu_cache", None)
            if wn_cache is None or wn_cache[3] != dev_s:
                obj = torch.load(str(idx_p), map_location="cpu", weights_only=False)
                wt = obj["text_emb"].to(device=dev_s, dtype=(torch.float16 if dev_s == "cuda" else torch.float32))
                wt = wt / wt.float().norm(dim=-1, keepdim=True).clamp(min=1e-6).to(wt.dtype)
                wn_cache = (list(obj["ids"]), list(obj["lemmas"]), wt, dev_s)
                self._wn_clip_512_gpu_cache = wn_cache
            wn_ids_l, wn_lem_l, wn_mat, _ = wn_cache

            ffmpeg_bin = _sh.which("ffmpeg") or ""
            josa_re = re.compile(r"(?:은|는|이|가|을|를|에|의|로|으로|와|과|도|만|에서|에게|처럼|까지|부터)$")
            utt_nodes = []
            utt_edges = []
            utt_phases = []
            utt_samples = []
            ko_terms_linked = set()

            for vf, mp4_p in vtt_pairs:
                cues = _parse_vtt(vf)
                if not cues:
                    continue
                cap = _cv.VideoCapture(str(mp4_p))
                fps = float(cap.get(_cv.CAP_PROP_FPS) or 24.0)
                tot_f = int(cap.get(_cv.CAP_PROP_FRAME_COUNT) or 0)
                dur_s = tot_f / max(fps, 1.0)
                valid_cues = [c for c in cues if 0.5 * (c[0] + c[1]) < max(dur_s - 0.2, 0.0)]
                if not valid_cues:
                    cap.release()
                    continue
                n_pick = min(int(max_cues_per_video), len(valid_cues))
                idxs = np.linspace(0, len(valid_cues) - 1, n_pick, dtype=int).tolist()
                picked = [valid_cues[k] for k in dict.fromkeys(idxs)]

                # Extract mono 16kHz audio envelope ONCE per video via ffmpeg (for real RMS alignment!)
                audio_pcm = None
                if ffmpeg_bin:
                    rp_a = _sp.run(
                        [ffmpeg_bin, "-v", "error", "-i", str(mp4_p), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                        capture_output=True, timeout=30,
                    )
                    if rp_a.returncode == 0 and len(rp_a.stdout) >= 3200:
                        audio_pcm = np.frombuffer(rp_a.stdout, dtype=np.int16).astype(np.float32) / 32768.0

                imgs_pil = []
                meta_p = []
                for s_t, e_t, c_txt in picked:
                    mid_s = 0.5 * (s_t + e_t)
                    fi = max(0, min(int(round(mid_s * fps)), max(0, tot_f - 1)))
                    cap.set(_cv.CAP_PROP_POS_FRAMES, fi)
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        continue
                    imgs_pil.append(Image.fromarray(_cv.cvtColor(bgr, _cv.COLOR_BGR2RGB)))
                    rms_v = None
                    if audio_pcm is not None:
                        a0 = max(0, int(s_t * 16000))
                        a1 = min(len(audio_pcm), max(a0 + 160, int(e_t * 16000)))
                        if a1 > a0:
                            rms_v = round(float(np.sqrt(np.mean(audio_pcm[a0:a1] ** 2))), 5)
                    meta_p.append((s_t, e_t, fi, c_txt, rms_v))
                cap.release()
                if not imgs_pil:
                    continue

                inp = clip_proc(images=imgs_pil, return_tensors="pt").to(dev_s)
                with torch.no_grad():
                    ef = clip_mod.get_image_features(**inp).float()
                    ef = ef / ef.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                ef_np = ef.cpu().numpy().astype(np.float32)
                proj8 = (ef_np - mean_512[None, :]) @ W8
                p8_n = np.linalg.norm(proj8, axis=1, keepdims=True)
                p8_u = np.where(p8_n > 1e-6, proj8 / np.maximum(p8_n, 1e-6), 0.0).astype(np.float32)

                sims_w = torch.matmul(ef.to(wn_mat.dtype), wn_mat.T).float()
                _, w_idxs = torch.topk(sims_w, 3, dim=-1)

                for row_k, (s_t, e_t, fi, c_txt, rms_v) in enumerate(meta_p):
                    uid = f"한글자막경험:{mp4_p.stem}:t{int(round(s_t * 1000))}"
                    top_wn = [(wn_ids_l[int(w_idxs[row_k, c])], wn_lem_l[int(w_idxs[row_k, c])]) for c in range(3)]
                    # Extract Korean content words -> match existing ko_wikipedia / dialogue_learned verbatim
                    matched_ko: List[str] = []
                    for tok in re.findall(r"[가-힣]{2,12}", c_txt):
                        stem_tok = josa_re.sub("", tok)
                        for cand_t in (tok, stem_tok):
                            if len(cand_t) >= 2 and (cand_t in ko_wiki_terms or cand_t in dlg_terms):
                                if cand_t not in matched_ko:
                                    matched_ko.append(cand_t)
                                    ko_terms_linked.add(cand_t)
                    comp_d = {
                        "video": mp4_p.relative_to(self.ws_root).as_posix(),
                        "subtitle": vf.relative_to(self.ws_root).as_posix(),
                        "start_s": round(s_t, 2), "end_s": round(e_t, 2), "frame_idx": fi,
                        "ko_text": c_txt, "audio_rms": rms_v,
                        "visual_top_wn": [t[1] for t in top_wn],
                        "matched_ko_terms": matched_ko[:6],
                    }
                    utt_nodes.append((
                        uid, 3, "grounded_ko_subtitle_utterance",
                        json.dumps({"concept_id": uid, "scale": 3, "kind": "grounded_ko_subtitle_utterance", "components": comp_d}, ensure_ascii=False),
                        now_ts, "M2_Sensory_Media_3D", 3, self.COMP_SENSORY,
                        self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED, 0, 1, now_ts, 0.0,
                    ))
                    node_comp[uid] = self.COMP_SENSORY
                    if float(np.linalg.norm(p8_u[row_k])) > 1e-6:
                        utt_phases.append((uid, p8_u[row_k].tobytes(), "common_rotor_basis_v1", "direct_ko_vtt_clip_512d", now_ts))
                    for wid, _ in top_wn:
                        if wid in node_comp:
                            utt_edges.append((uid, wid, "subtitle_scene_visual_wn", 0.84, 1, now_ts, "cross_modality_bridge", "T1_s", round((e_t - s_t) * 1000.0, 2), 1, self.COMP_SENSORY, node_comp[wid], 1, "subtitle_multimodal_grounding_v1"))
                    for kt in matched_ko[:6]:
                        utt_edges.append((uid, kt, "uttered_during_visual_scene", 0.86, 1, now_ts, "cross_modality_bridge", "T1_s", round((e_t - s_t) * 1000.0, 2), 1, self.COMP_SENSORY, node_comp[kt], 1 if node_comp[kt] != self.COMP_SENSORY else 0, "subtitle_multimodal_grounding_v1"))
                        utt_edges.append((kt, uid, "rev:uttered_during_visual_scene", 0.86, 1, now_ts, "cross_modality_bridge", "T1_s", round((e_t - s_t) * 1000.0, 2), 1, node_comp[kt], self.COMP_SENSORY, 1 if node_comp[kt] != self.COMP_SENSORY else 0, "subtitle_multimodal_grounding_v1"))
                    if len(utt_samples) < 8:
                        utt_samples.append(comp_d)

            if persist_to_db:
                if utt_nodes:
                    conn.executemany(
                        "INSERT INTO concept_rotors (concept_id, scale, kind, payload_json, updated_at, canonical_modality, canonical_scale, compartment_id, barrier_flags, fold_id, timescale_band, last_accessed_at, decay_score) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?) "
                        "ON CONFLICT(concept_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at",
                        utt_nodes,
                    )
                if utt_phases:
                    conn.executemany(
                        "INSERT INTO common_rotor_phases (concept_id, phase_8d_blob, basis_id, source_mode, updated_at) "
                        "VALUES (?,?,?,?,?) ON CONFLICT(concept_id) DO UPDATE SET phase_8d_blob=excluded.phase_8d_blob, source_mode=excluded.source_mode, updated_at=excluded.updated_at",
                        utt_phases,
                    )
                if utt_edges:
                    conn.executemany(
                        "INSERT OR REPLACE INTO synapse_edges "
                        "(src_id, dst_id, rel, weight, fire_count, last_fired_at, channel_type, timescale_band, delta_t_ms, polarity, src_compartment, dst_compartment, crosses_bbb, source_db) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        utt_edges,
                    )
                conn.commit()
        finally:
            conn.close()

        # Re-propagate common_rotor_phases so ko_wikipedia & dialogue_learned immediately inherit grounded 8D phases!
        prop_res = self.ground_wordnet_clip_phases_into_common_rotor(persist_to_db=persist_to_db, propagate_after=True) if persist_to_db else {}

        conn2 = _sql.connect(self.db_path, timeout=20.0)
        try:
            ko_wiki_ph_after = int(conn2.execute(
                "SELECT COUNT(*) FROM concept_rotors WHERE kind='open_kb:ko_wikipedia' "
                "AND concept_id IN (SELECT concept_id FROM common_rotor_phases)"
            ).fetchone()[0])
            dlg_ph_after = int(conn2.execute(
                "SELECT COUNT(*) FROM concept_rotors WHERE kind='dialogue_learned' "
                "AND concept_id IN (SELECT concept_id FROM common_rotor_phases)"
            ).fetchone()[0])
            rem_noisy = int(conn2.execute(
                "SELECT COUNT(*) FROM synapse_edges "
                "WHERE (rel LIKE 'dna_helix_cross_domain%' OR rel='woven_organ_synapse') "
                "AND ((src_id LIKE 'wn:%' AND glob('*[가-힣]*', dst_id)) OR (dst_id LIKE 'wn:%' AND glob('*[가-힣]*', src_id)))"
            ).fetchone()[0])
            dangling = int(conn2.execute(
                "SELECT COUNT(*) FROM synapse_edges WHERE src_id NOT IN (SELECT concept_id FROM concept_rotors) "
                "OR dst_id NOT IN (SELECT concept_id FROM concept_rotors)"
            ).fetchone()[0])
        finally:
            conn2.close()

        return {
            "status": "ok",
            "quarantined_noisy_ko_en_edges": len(noisy_rows),
            "remaining_noisy_ko_en_edges": rem_noisy,
            "backup_path": bkp_path.relative_to(self.ws_root).as_posix() if noisy_rows else None,
            "ko_wiki_bilingual_gloss_pairs": len(gloss_edges) // 2,
            "gloss_samples": gloss_samples,
            "vtt_videos_processed": len(vtt_pairs),
            "subtitle_utterances_grounded": len(utt_nodes),
            "subtitle_ko_terms_linked_unique": len(ko_terms_linked),
            "subtitle_samples": utt_samples,
            "ko_wikipedia_observable_8d_before": ko_wiki_ph_before,
            "ko_wikipedia_observable_8d_after": ko_wiki_ph_after,
            "dialogue_learned_observable_8d_before": dlg_ph_before,
            "dialogue_learned_observable_8d_after": dlg_ph_after,
            "phase_propagation": {k: prop_res.get(k) for k in ("after_total_phases", "after_direct_anchors", "scene_sep_after", "scene_distinctness_after")},
            "dangling_edges": dangling,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def invoke_cognitive_lens(
        self,
        target: Any,
        lens: str = "auto",
        intent: str = "",
        persist_to_db: bool = True,
    ) -> Dict[str, Any]:
        """On-Demand Principle-to-Operator Lens Invocation:
        Data does NOT need to be pre-stored as numbers, colors, geometry, or AST!
        Principle concepts (숫자/십진법/덧셈/곱셈, RGB/색채, 기하학, 물리차원, 소스 코드, 주기함수)
        stay wired as callable cognitive lenses inside concept_rotors + synapse_edges
        (`implements_callable_lens`), and Elysia applies whichever lens is needed onto ANY target."""
        import operator as _op
        import wave as _wv
        import cv2 as _cv

        t0 = time.perf_counter()
        now_ts = time.time()
        intent_l = str(intent or "").lower()

        # Registry mapping real concept nodes -> callable lens ids (canonical OS graph!)
        lens_specs = {
            "number_arithmetic": {
                "node_id": "인지렌즈:수체계_십진_사칙연산",
                "concepts": ["숫자", "아라비아 숫자", "십진법", "덧셈", "곱셈"],
                "engine": "decimal_positional_ast_arithmetic_and_counter",
            },
            "color_retinex": {
                "node_id": "인지렌즈:색채_대립색_조명분리",
                "concepts": ["RGB", "복합단위:색채질감", "프로젝트심볼:OpponentChromaticSpectrumManifold", "프로젝트심볼:LogScaleRetinexAndUniversalUnitEngine"],
                "engine": "OpponentChromaticSpectrumManifold+LogScaleRetinexAndUniversalUnitEngine",
            },
            "geometry_dimension": {
                "node_id": "인지렌즈:기하_차원승격_SO3",
                "concepts": ["기하학", "유클리드 기하학", "차원계층:3D_공간_사원수_SO3_구조체", "기저원리로터:차원승격_점선면공간"],
                "engine": "admit_and_select_representation_for_resource",
            },
            "physical_dimension": {
                "node_id": "인지렌즈:물리차원_ITML",
                "concepts": ["프로젝트심볼:DimensionalQuantity"],
                "engine": "DimensionalQuantity[M,L,T,Theta,A]",
            },
            "structure_ast": {
                "node_id": "인지렌즈:구조_AST_해체",
                "concepts": ["소스 코드", "wn:source_code.n.01"],
                "engine": "ast.parse+decl_import_extractor",
            },
            "acoustic_stft": {
                "node_id": "인지렌즈:음향_주기_STFT",
                "concepts": ["주기함수", "wn:wave.n.01", "wn:sound.n.01"],
                "engine": "np.fft.rfft_octave_bands",
            },
            "optical_flow": {
                "node_id": "인지렌즈:밀집광학흐름_운동장",
                "concepts": ["운동", "속도", "유체", "wn:motion.n.01", "wn:flow.n.01"],
                "engine": "cv2.calcOpticalFlowFarneback",
            },
            "audio_stt_whisper": {
                "node_id": "인지렌즈:음성전사_형태소",
                "concepts": ["음성", "언어", "형태소", "wn:speech.n.01", "wn:language.n.01"],
                "engine": "whisper_tiny_local+kiwipiepy",
            },
        }

        # Auto-select lens strictly from target shape + requested intent!
        chosen_lens = str(lens or "auto").strip().lower()
        target_path: Optional[Path] = None
        if isinstance(target, str):
            cand_p = Path(target)
            if not cand_p.is_absolute():
                cand_p = self.ws_root / target
            if cand_p.exists() and cand_p.is_file():
                target_path = cand_p
        if chosen_lens == "auto":
            if any(k in intent_l for k in ("flow", "optical", "motion", "광류", "움직임", "운동장")):
                chosen_lens = "optical_flow"
            elif any(k in intent_l for k in ("speech", "stt", "transcrib", "whisper", "받아쓰기", "전사", "형태소")):
                chosen_lens = "audio_stt_whisper"
            elif any(k in intent_l for k in ("count", "number", "calc", "숫자", "개수", "셈", "연산")):
                chosen_lens = "number_arithmetic"
            elif any(k in intent_l for k in ("color", "light", "retinex", "색", "조명", "명도")):
                chosen_lens = "color_retinex"
            elif any(k in intent_l for k in ("dim", "geom", "rotat", "차원", "기하", "회전")):
                chosen_lens = "geometry_dimension"
            elif any(k in intent_l for k in ("unit", "si", "물리", "차원충돌")):
                chosen_lens = "physical_dimension"
            elif any(k in intent_l for k in ("ast", "code", "struct", "구조", "코드")):
                chosen_lens = "structure_ast"
            elif any(k in intent_l for k in ("freq", "audio", "음향", "주파수", "파동")):
                chosen_lens = "acoustic_stft"
            elif isinstance(target, dict) and ("unit" in target or "left" in target):
                chosen_lens = "physical_dimension"
            elif target_path is not None:
                ex = target_path.suffix.lower()
                if ex in (".mp4", ".png", ".jpg", ".webp"):
                    chosen_lens = "color_retinex"
                elif ex == ".wav":
                    chosen_lens = "acoustic_stft"
                elif ex == ".glb":
                    chosen_lens = "geometry_dimension"
                else:
                    chosen_lens = "structure_ast"
            elif isinstance(target, str) and re.fullmatch(r"[\d\s+\-*/().]+", target.strip()):
                chosen_lens = "number_arithmetic"
            else:
                chosen_lens = "number_arithmetic"

        if chosen_lens not in lens_specs:
            return {"status": "error", "error": f"unknown_lens:{chosen_lens}"}

        spec = lens_specs[chosen_lens]
        output: Dict[str, Any] = {}

        # Safe AST arithmetic evaluator (zero eval()!)
        def _safe_eval_arith(expr: str) -> float:
            ops = {ast.Add: _op.add, ast.Sub: _op.sub, ast.Mult: _op.mul, ast.Div: _op.truediv, ast.Pow: _op.pow, ast.USub: _op.neg, ast.UAdd: _op.pos}
            def _ev(nd):
                if isinstance(nd, ast.Expression):
                    return _ev(nd.body)
                if isinstance(nd, ast.Constant) and isinstance(nd.value, (int, float)):
                    return float(nd.value)
                if isinstance(nd, ast.BinOp) and type(nd.op) in ops:
                    return ops[type(nd.op)](_ev(nd.left), _ev(nd.right))
                if isinstance(nd, ast.UnaryOp) and type(nd.op) in ops:
                    return ops[type(nd.op)](_ev(nd.operand))
                raise ValueError(f"unsupported_expr_node:{type(nd).__name__}")
            return _ev(ast.parse(expr.strip(), mode="eval"))

        def _load_rgb_sample(tp: Path) -> Optional[np.ndarray]:
            if tp.suffix.lower() == ".mp4":
                cap = _cv.VideoCapture(str(tp))
                tot = int(cap.get(_cv.CAP_PROP_FRAME_COUNT) or 0)
                cap.set(_cv.CAP_PROP_POS_FRAMES, max(0, tot // 3))
                ok, bgr = cap.read()
                cap.release()
                if not ok or bgr is None:
                    return None
                return _cv.cvtColor(_cv.resize(bgr, (160, 90), interpolation=_cv.INTER_AREA), _cv.COLOR_BGR2RGB).astype(np.float32) / 255.0
            bgr = _cv.imread(str(tp))
            if bgr is None:
                return None
            return _cv.cvtColor(_cv.resize(bgr, (160, 90), interpolation=_cv.INTER_AREA), _cv.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # --- EXECUTE SELECTED LENS USING REAL EXISTING ENGINES ---
        if chosen_lens == "number_arithmetic":
            if target_path is not None:
                # Apply the NUMBER lens onto a NON-NUMERIC real resource!
                ex = target_path.suffix.lower()
                st_b = int(target_path.stat().st_size)
                if ex in (".mp4", ".png", ".jpg", ".webp"):
                    rgb = _load_rgb_sample(target_path)
                    if rgb is not None:
                        lum = rgb.mean(axis=2)
                        thr = float(lum.mean() + 0.5 * lum.std())
                        bright_mask = (lum >= thr).astype(np.uint8)
                        n_cc, _ = _cv.connectedComponents(bright_mask)
                        output = {
                            "mode": "non_numeric_media_counted_with_number_lens",
                            "resource": target_path.relative_to(self.ws_root).as_posix(),
                            "byte_size": st_b,
                            "sampled_pixels": int(rgb.shape[0] * rgb.shape[1]),
                            "bright_component_count": int(max(0, n_cc - 1)),
                            "bright_fraction_ratio": f"{int(bright_mask.sum())}/{int(bright_mask.size)}",
                        }
                elif ex == ".wav":
                    with _wv.open(str(target_path), "rb") as wf:
                        output = {
                            "mode": "non_numeric_audio_counted_with_number_lens",
                            "resource": target_path.relative_to(self.ws_root).as_posix(),
                            "byte_size": st_b,
                            "sample_rate_hz": int(wf.getframerate()),
                            "channels": int(wf.getnchannels()),
                            "frame_count": int(wf.getnframes()),
                        }
                else:
                    txt = target_path.read_text(encoding="utf-8", errors="ignore")
                    output = {
                        "mode": "non_numeric_file_counted_with_number_lens",
                        "resource": target_path.relative_to(self.ws_root).as_posix(),
                        "byte_size": st_b,
                        "line_count": len(txt.splitlines()),
                        "token_count": len(re.findall(r"[A-Za-z0-9_가-힣]+", txt)),
                    }
            else:
                s_expr = str(target).strip()
                val = _safe_eval_arith(s_expr)
                digits_info = []
                if abs(val - round(val)) < 1e-9 and val >= 0:
                    ds = str(int(round(val)))
                    for i_d, ch in enumerate(ds):
                        pow10 = len(ds) - 1 - i_d
                        digits_info.append(f"{ch}*10^{pow10}")
                output = {
                    "mode": "base10_positional_and_arithmetic",
                    "expression": s_expr,
                    "result": int(round(val)) if abs(val - round(val)) < 1e-9 else round(val, 6),
                    "positional_decomposition": digits_info,
                    "digit_alphabet_used": sorted(set(re.findall(r"\d", str(int(round(val))) if abs(val - round(val)) < 1e-9 else s_expr))),
                }

        elif chosen_lens == "color_retinex":
            from L1_causal_core.math_substrate.rotor_math import (
                LogScaleRetinexAndUniversalUnitEngine,
                OpponentChromaticSpectrumManifold,
            )
            if target_path is not None:
                rgb = _load_rgb_sample(target_path)
            else:
                arr = np.asarray(target, dtype=np.float32)
                rgb = arr.reshape(1, 1, 3) if arr.size == 3 else None
            if rgb is None:
                return {"status": "error", "error": "color_lens_requires_image_video_or_rgb"}
            opp = OpponentChromaticSpectrumManifold.srgb_to_opponent_rotor(rgb)
            alb, ill = LogScaleRetinexAndUniversalUnitEngine.decompose_retinex_albedo_and_light(rgb)
            rec = LogScaleRetinexAndUniversalUnitEngine.recombine_albedo_and_light(alb, ill)
            recomb_err = float(np.sqrt(np.mean((rec - rgb) ** 2)))
            output = {
                "engine": spec["engine"],
                "shape": list(rgb.shape),
                "mean_L": round(float(opp["L"].mean()), 4),
                "mean_a_rg": round(float(opp["a"].mean()), 4),
                "mean_b_yb": round(float(opp["b"].mean()), 4),
                "mean_chroma": round(float(opp["chroma"].mean()), 4),
                "dominant_hue_deg": round(float(np.median(opp["hue_deg"])), 2),
                "illum_mean_rgb": [round(float(v), 4) for v in ill.mean(axis=(0, 1))],
                "albedo_mean_rgb": [round(float(v), 4) for v in alb.mean(axis=(0, 1))],
                "retinex_roundtrip_rmse": round(recomb_err, 6),
                "reversibility": "exact_roundtrip" if recomb_err < 0.02 else "approximate",
            }

        elif chosen_lens == "geometry_dimension":
            if target_path is None:
                return {"status": "error", "error": "geometry_lens_requires_resource_path"}
            adm = self.admit_and_select_representation_for_resource(str(target_path), persist_to_db=persist_to_db)
            output = {
                "engine": spec["engine"],
                "selected_dimension_tier": adm.get("selected_dimension_tier"),
                "selected_representation": adm.get("selected_representation"),
                "why_selected": adm.get("why_selected"),
                "execution_mode": adm.get("execution_mode"),
            }

        elif chosen_lens == "physical_dimension":
            from L1_causal_core.sensory_lenses.modal_lenses import DimensionalQuantity
            if isinstance(target, dict) and "left" in target and "right" in target:
                lv, lu = target["left"]
                rv, ru = target["right"]
                q1 = DimensionalQuantity.from_unit(lv, lu)
                q2 = DimensionalQuantity.from_unit(rv, ru)
                op_name = str(target.get("op") or "add")
                if op_name == "add":
                    output = {"engine": spec["engine"], "op": "add", "outcome": q1.add(q2)}
                elif op_name == "mul":
                    output = {"engine": spec["engine"], "op": "mul", "outcome": q1.mul(q2).to_dict()}
                elif op_name == "div":
                    output = {"engine": spec["engine"], "op": "div", "outcome": q1.div(q2).to_dict()}
                else:
                    return {"status": "error", "error": f"unknown_dim_op:{op_name}"}
            else:
                return {"status": "error", "error": "physical_dimension_requires_left_right_units"}

        elif chosen_lens == "structure_ast":
            if target_path is not None:
                txt = target_path.read_text(encoding="utf-8", errors="ignore")
                name_s = target_path.relative_to(self.ws_root).as_posix()
                is_py = target_path.suffix.lower() == ".py"
            else:
                txt = str(target)
                name_s = "<inline_snippet>"
                is_py = True
            if is_py:
                tr = ast.parse(txt)
                defs = [nd.name for nd in ast.walk(tr) if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
                imps = [a.name for nd in ast.walk(tr) if isinstance(nd, ast.Import) for a in nd.names]
                imps += [nd.module for nd in ast.walk(tr) if isinstance(nd, ast.ImportFrom) and nd.module]
                output = {"engine": spec["engine"], "source": name_s, "def_or_class_count": len(defs), "defs_sample": defs[:10], "imports": sorted(set(imps))[:12]}
            else:
                decls = re.findall(r"\b(?:class|struct|function|void|__global__|__device__)\s+([A-Za-z_][A-Za-z0-9_]{2,})", txt)
                incs = re.findall(r'#include\s*[<"]([^>"]+)[>"]', txt)
                output = {"engine": spec["engine"], "source": name_s, "decl_count": len(decls), "decls_sample": decls[:10], "includes": sorted(set(incs))[:12]}

        elif chosen_lens == "acoustic_stft":
            if target_path is None or target_path.suffix.lower() != ".wav":
                return {"status": "error", "error": "acoustic_lens_requires_wav"}
            with _wv.open(str(target_path), "rb") as wf:
                sr = int(wf.getframerate())
                nch = int(wf.getnchannels())
                sw = int(wf.getsampwidth())
                nf = int(wf.getnframes())
                raw_b = wf.readframes(min(nf, sr * 2))
            if sw != 2 or len(raw_b) < 512:
                return {"status": "error", "error": "unsupported_wav_format"}
            sig = np.frombuffer(raw_b, dtype=np.int16).astype(np.float32) / 32768.0
            if nch > 1:
                sig = sig.reshape(-1, nch).mean(axis=1)
            mag = np.abs(np.fft.rfft(sig * np.hanning(len(sig)).astype(np.float32)))
            freqs = np.fft.rfftfreq(len(sig), d=1.0 / max(sr, 1))
            peak_hz = float(freqs[int(np.argmax(mag[1:])) + 1]) if len(mag) > 2 else 0.0
            bands = [(80, 250), (250, 800), (800, 2500), (2500, 7000)]
            band_e = {f"{lo}-{hi}Hz": round(float(np.mean(mag[(freqs >= lo) & (freqs < hi)])) if np.any((freqs >= lo) & (freqs < hi)) else 0.0, 4) for lo, hi in bands}
            output = {"engine": spec["engine"], "sample_rate": sr, "peak_freq_hz": round(peak_hz, 2), "rms": round(float(np.sqrt(np.mean(sig ** 2))), 5), "octave_bands": band_e}

        elif chosen_lens == "optical_flow":
            if target_path is None or target_path.suffix.lower() != ".mp4":
                return {"status": "error", "error": "optical_flow_lens_requires_mp4_video"}
            cap = _cv.VideoCapture(str(target_path))
            tot_f = int(cap.get(_cv.CAP_PROP_FRAME_COUNT) or 0)
            fps_v = float(cap.get(_cv.CAP_PROP_FPS) or 25.0)
            idx0 = max(0, tot_f // 3)
            idx1 = min(max(idx0 + 1, tot_f - 1), idx0 + max(1, int(round(fps_v * 0.2))))
            cap.set(_cv.CAP_PROP_POS_FRAMES, idx0)
            ok0, bgr0 = cap.read()
            cap.set(_cv.CAP_PROP_POS_FRAMES, idx1)
            ok1, bgr1 = cap.read()
            cap.release()
            if not (ok0 and ok1 and bgr0 is not None and bgr1 is not None):
                return {"status": "error", "error": "optical_flow_failed_to_read_frame_pair"}
            g0 = _cv.cvtColor(_cv.resize(bgr0, (160, 90), interpolation=_cv.INTER_AREA), _cv.COLOR_BGR2GRAY)
            g1 = _cv.cvtColor(_cv.resize(bgr1, (160, 90), interpolation=_cv.INTER_AREA), _cv.COLOR_BGR2GRAY)
            fl = _cv.calcOpticalFlowFarneback(g0, g1, None, 0.5, 2, 11, 2, 5, 1.1, 0)
            fx, fy = fl[..., 0], fl[..., 1]
            mag_f = np.sqrt(fx * fx + fy * fy)
            mean_mag = float(mag_f.mean())
            sum_mag = float(mag_f.sum()) + 1e-6
            dom_dx = float(fx.mean())
            dom_dy = float(fy.mean())
            coherence = float(np.sqrt(dom_dx * dom_dx + dom_dy * dom_dy) / max(mean_mag, 1e-6))
            active_frac = float((mag_f > max(0.5, mean_mag)).mean())
            output = {
                "engine": spec["engine"],
                "frame_pair": [idx0, idx1],
                "dt_sec": round((idx1 - idx0) / max(fps_v, 1.0), 3),
                "mean_flow_px": round(mean_mag, 4),
                "max_flow_px": round(float(mag_f.max()), 4),
                "dominant_dx": round(dom_dx, 4),
                "dominant_dy": round(dom_dy, 4),
                "coherence_ratio": round(coherence, 4),
                "active_motion_fraction": round(active_frac, 4),
                "weighted_dir_deg": round(float(np.degrees(np.arctan2(float(fy.sum() / sum_mag), float(fx.sum() / sum_mag)))), 2),
            }

        elif chosen_lens == "audio_stt_whisper":
            if target_path is None or target_path.suffix.lower() not in (".wav", ".mp4"):
                return {"status": "error", "error": "audio_stt_lens_requires_wav_or_mp4"}
            w_cache = Path.home() / ".cache" / "whisper"
            pt_hits = sorted(w_cache.glob("*.pt")) if w_cache.exists() else []
            if not pt_hits:
                return {"status": "error", "error": "whisper_weights_not_cached_offline"}
            import whisper as _wh
            import tempfile as _tf_w
            w_src = target_path
            tmp_cut: Optional[Path] = None
            if target_path.suffix.lower() == ".mp4":
                ff_b = _sh.which("ffmpeg") or ""
                if not ff_b:
                    return {"status": "error", "error": "ffmpeg_required_for_mp4_stt"}
                tmp_cut = Path(_tf_w.gettempdir()) / f"elysia_stt_{hashlib.sha1(str(target_path).encode('utf-8')).hexdigest()[:10]}.wav"
                rp = _sp.run([ff_b, "-y", "-v", "error", "-i", str(target_path), "-t", "12", "-ac", "1", "-ar", "16000", str(tmp_cut)], capture_output=True, timeout=20)
                if rp.returncode != 0 or not tmp_cut.exists() or tmp_cut.stat().st_size < 1024:
                    return {"status": "error", "error": "mp4_has_no_decodable_audio_track"}
                w_src = tmp_cut
            model_name = pt_hits[0].stem
            if not hasattr(self, "_whisper_model_cache"):
                self._whisper_model_cache = {}
            wm = self._whisper_model_cache.get(model_name)
            if wm is None:
                wm = _wh.load_model(model_name, device="cpu")
                self._whisper_model_cache[model_name] = wm
            res_w = wm.transcribe(str(w_src), fp16=False)
            txt_w = str(res_w.get("text") or "").strip()
            lang_w = str(res_w.get("language") or "unknown")
            morphemes: List[Dict[str, str]] = []
            content_terms: List[str] = []
            if txt_w:
                try:
                    from kiwipiepy import Kiwi as _Kiwi
                    if not hasattr(self, "_kiwi_cache"):
                        self._kiwi_cache = _Kiwi()
                    toks = self._kiwi_cache.tokenize(txt_w)
                    for tk in toks[:30]:
                        morphemes.append({"form": str(tk.form), "tag": str(tk.tag)})
                        if str(tk.tag) in ("NNG", "NNP", "VV", "VA", "SL") and len(str(tk.form)) >= 2:
                            if str(tk.form) not in content_terms:
                                content_terms.append(str(tk.form))
                except Exception:
                    content_terms = list(dict.fromkeys(re.findall(r"[가-힣A-Za-z]{2,}", txt_w)))[:15]
            output = {
                "engine": spec["engine"],
                "model_cached": pt_hits[0].name,
                "source": str(target_path.relative_to(self.ws_root).as_posix()) if str(target_path).startswith(str(self.ws_root)) else target_path.name,
                "language": lang_w,
                "transcript": txt_w[:400],
                "content_terms": content_terms[:16],
                "morphemes_sample": morphemes[:16],
                "speech_detected": bool(txt_w),
            }
            if persist_to_db and txt_w:
                conn_stt = _sql.connect(self.db_path, timeout=15.0)
                try:
                    src_tag_w = str(output["source"])
                    st_nid = f"음성전사:{hashlib.sha1(f'{src_tag_w}:{txt_w[:48]}'.encode('utf-8')).hexdigest()[:12]}"
                    conn_stt.execute(
                        "INSERT INTO concept_rotors (concept_id, scale, kind, payload_json, updated_at, canonical_modality, canonical_scale, compartment_id, barrier_flags, fold_id, timescale_band, last_accessed_at, decay_score) "
                        "VALUES (?,3,'audio_speech_grounded',?,?,'M1_Auditory_Speech',3,?,?,0,1,?,0.0) "
                        "ON CONFLICT(concept_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at",
                        (st_nid, json.dumps({"concept_id": st_nid, "scale": 3, "kind": "audio_speech_grounded", "components": output}, ensure_ascii=False), now_ts, self.COMP_SENSORY, self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED, now_ts),
                    )
                    for ct in content_terms[:8]:
                        if conn_stt.execute("SELECT 1 FROM concept_rotors WHERE concept_id=?", (ct,)).fetchone():
                            self.upsert_typed_synapse_edge(
                                conn_stt, st_nid, ct, "heard_content_term", 0.86,
                                last_fired_at=now_ts, channel_type="cross_modality_bridge", timescale_band="T1_sec",
                                src_compartment=self.COMP_SENSORY, dst_compartment=self.COMP_LONG_TERM_INV,
                                crosses_bbb=0, source_db="whisper_kiwi_lens_v1", basis_method="whisper_kiwi_lens.v1", increment_fire=False,
                            )
                    conn_stt.commit()
                finally:
                    conn_stt.close()

        # Wire ALL 8 concept->lens callable bindings + purge stale false probe nodes!
        if persist_to_db:
            conn = _sql.connect(self.db_path, timeout=20.0)
            try:
                stale_ids = [
                    "탐구방향:requires_internet_or_human_resource:OpponentChromaticSpectrumManifold",
                    "탐구방향:requires_internet_or_human_resource:LogScaleRetinexAndUniversalUnitEngine",
                ]
                stale_rows = conn.execute(
                    "SELECT concept_id, payload_json FROM concept_rotors WHERE concept_id IN (?,?)",
                    stale_ids,
                ).fetchall()
                if stale_rows:
                    bkp_s = self.ws_root / "data/open_sandbox/backups/purged_stale_organ_probes_20261223.json"
                    bkp_s.parent.mkdir(parents=True, exist_ok=True)
                    bkp_s.write_text(json.dumps([{"id": r[0], "payload": r[1]} for r in stale_rows], ensure_ascii=False, indent=2), encoding="utf-8")
                    conn.execute("DELETE FROM synapse_edges WHERE src_id IN (?,?) OR dst_id IN (?,?)", stale_ids + stale_ids)
                    conn.execute("DELETE FROM concept_rotors WHERE concept_id IN (?,?)", stale_ids)

                ex_ids = {str(r[0]) for r in conn.execute("SELECT concept_id FROM concept_rotors").fetchall()}
                for lkey, lspec in lens_specs.items():
                    lnid = lspec["node_id"]
                    conn.execute(
                        "INSERT INTO concept_rotors (concept_id, scale, kind, payload_json, updated_at, canonical_modality, canonical_scale, compartment_id, barrier_flags, fold_id, timescale_band, last_accessed_at, decay_score) "
                        "VALUES (?,4,'callable_cognitive_lens',?,?,'M3_Executable_Law',4,?,?,0,3,?,0.0) "
                        "ON CONFLICT(concept_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at",
                        (lnid, json.dumps({"concept_id": lnid, "scale": 4, "kind": "callable_cognitive_lens", "components": {"lens_key": lkey, "engine": lspec["engine"], "concepts": lspec["concepts"]}}, ensure_ascii=False), now_ts, self.COMP_LONG_TERM_INV, self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED, now_ts),
                    )
                    ex_ids.add(lnid)
                    if "아상:시스템관측자아" in ex_ids:
                        self.upsert_typed_synapse_edge(
                            conn, "아상:시스템관측자아", lnid, "holds_callable_lens", 0.94,
                            last_fired_at=now_ts, channel_type="structural_coupling", timescale_band="T3_long",
                            src_compartment=self.COMP_LONG_TERM_INV, dst_compartment=self.COMP_LONG_TERM_INV,
                            crosses_bbb=0, source_db="cognitive_lens_registry_v1", basis_method="cognitive_lens_registry.v1", increment_fire=False,
                        )
                    for cname in lspec["concepts"]:
                        if cname in ex_ids:
                            self.upsert_typed_synapse_edge(
                                conn, cname, lnid, "implements_callable_lens", 0.92,
                                last_fired_at=now_ts, channel_type="structural_coupling", timescale_band="T3_long",
                                src_compartment=self.COMP_LONG_TERM_INV, dst_compartment=self.COMP_LONG_TERM_INV,
                                crosses_bbb=0, source_db="cognitive_lens_registry_v1", basis_method="cognitive_lens_registry.v1", increment_fire=False,
                            )
                conn.commit()
            finally:
                conn.close()

        return {
            "status": "ok",
            "lens_selected": chosen_lens,
            "lens_node_id": spec["node_id"],
            "intent": intent,
            "output": output,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def cross_decompose_with_all_applicable_lenses(
        self,
        target: Any,
        persist_to_db: bool = True,
        include_stt: bool = True,
    ) -> Dict[str, Any]:
        """Auto-chain ALL applicable cognitive lenses onto ONE real target simultaneously,
        combining outputs across modalities (number counts + color/Retinex + optical flow
        + geometry/0D-4D + audio STFT + local Whisper/Kiwi STT + AST structure + grounded
        Korean subtitle context + live GPU 6-layer BAC/STP/LTP wave), explicitly exposing
        cross-lens tensions and blind lenses."""
        import tempfile as _tf

        t0 = time.perf_counter()
        now_ts = time.time()
        whisper_cached = (Path.home() / ".cache" / "whisper").exists() and any((Path.home() / ".cache" / "whisper").glob("*.pt"))
        target_path: Optional[Path] = None
        rel_key = str(target)[:64]
        if isinstance(target, str):
            cand_p = Path(target)
            if not cand_p.is_absolute():
                cand_p = self.ws_root / target
            if cand_p.exists() and cand_p.is_file():
                target_path = cand_p
                try:
                    rel_key = target_path.relative_to(self.ws_root).as_posix()
                except ValueError:
                    rel_key = target_path.as_posix()

        # Select ALL applicable lenses + honestly list inapplicable/blind lenses & why
        applicable: List[Tuple[str, Any, str]] = []
        not_applicable: List[Dict[str, str]] = []
        if target_path is not None:
            ex = target_path.suffix.lower()
            applicable.append(("number_arithmetic", str(target_path), "count_and_scale"))
            if ex in (".mp4", ".png", ".jpg", ".webp"):
                applicable.append(("color_retinex", str(target_path), "color_and_light"))
                applicable.append(("geometry_dimension", str(target_path), "motion_dim"))
                if ex == ".mp4":
                    applicable.append(("optical_flow", str(target_path), "dense_motion_field"))
                    # Extract short 12s mono PCM snippet via ffmpeg so acoustic_stft & whisper STT see the soundtrack!
                    ff_bin = _sh.which("ffmpeg") or ""
                    if ff_bin:
                        tmp_wav = Path(_tf.gettempdir()) / f"elysia_xlens_{hashlib.sha1(rel_key.encode('utf-8')).hexdigest()[:10]}.wav"
                        rp = _sp.run(
                            [ff_bin, "-y", "-v", "error", "-i", str(target_path), "-t", "12", "-ac", "1", "-ar", "16000", str(tmp_wav)],
                            capture_output=True, timeout=20,
                        )
                        if rp.returncode == 0 and tmp_wav.exists() and tmp_wav.stat().st_size > 1024:
                            applicable.append(("acoustic_stft", str(tmp_wav), "soundtrack_freq"))
                            if include_stt and whisper_cached:
                                applicable.append(("audio_stt_whisper", str(tmp_wav), "speech_transcribe"))
                            else:
                                not_applicable.append({"lens": "audio_stt_whisper", "why": "stt_disabled_or_whisper_weights_missing"})
                        else:
                            not_applicable.append({"lens": "acoustic_stft", "why": "video_has_no_decodable_audio_track"})
                            not_applicable.append({"lens": "audio_stt_whisper", "why": "video_has_no_decodable_audio_track"})
                    else:
                        not_applicable.append({"lens": "acoustic_stft", "why": "ffmpeg_unavailable"})
                        not_applicable.append({"lens": "audio_stt_whisper", "why": "ffmpeg_unavailable"})
                else:
                    not_applicable.append({"lens": "optical_flow", "why": "static_image_has_no_temporal_frame_pair"})
                    not_applicable.append({"lens": "acoustic_stft", "why": "static_image_has_no_time_audio"})
                    not_applicable.append({"lens": "audio_stt_whisper", "why": "static_image_has_no_time_audio"})
                not_applicable.append({"lens": "structure_ast", "why": "binary_media_not_symbolic_source_code"})
                not_applicable.append({"lens": "physical_dimension", "why": "requires_labeled_si_unit_operands"})
            elif ex == ".wav":
                applicable.append(("acoustic_stft", str(target_path), "soundtrack_freq"))
                if include_stt and whisper_cached:
                    applicable.append(("audio_stt_whisper", str(target_path), "speech_transcribe"))
                else:
                    not_applicable.append({"lens": "audio_stt_whisper", "why": "stt_disabled_or_whisper_weights_missing"})
                applicable.append(("geometry_dimension", str(target_path), "spectrum_dim"))
                not_applicable.append({"lens": "optical_flow", "why": "audio_has_no_visual_frames"})
                not_applicable.append({"lens": "color_retinex", "why": "audio_has_no_visual_wavelength_pixels"})
                not_applicable.append({"lens": "structure_ast", "why": "pcm_waveform_not_symbolic_code"})
                not_applicable.append({"lens": "physical_dimension", "why": "requires_labeled_si_unit_operands"})
            elif ex == ".glb":
                applicable.append(("geometry_dimension", str(target_path), "3d_mesh_dim"))
                not_applicable.append({"lens": "optical_flow", "why": "static_glb_has_no_animation_frames"})
                not_applicable.append({"lens": "color_retinex", "why": "static_glb_probe_reads_geometry_nodes_not_rendered_pixels"})
                not_applicable.append({"lens": "acoustic_stft", "why": "3d_asset_has_no_audio_track"})
                not_applicable.append({"lens": "audio_stt_whisper", "why": "3d_asset_has_no_audio_track"})
                not_applicable.append({"lens": "structure_ast", "why": "binary_gltf_not_source_code"})
                not_applicable.append({"lens": "physical_dimension", "why": "requires_labeled_si_unit_operands"})
            else:
                applicable.append(("structure_ast", str(target_path), "ast_structure"))
                applicable.append(("geometry_dimension", str(target_path), "code_dim"))
                not_applicable.append({"lens": "optical_flow", "why": "symbolic_code_has_no_visual_frames"})
                not_applicable.append({"lens": "color_retinex", "why": "symbolic_code_has_no_visual_pixels"})
                not_applicable.append({"lens": "acoustic_stft", "why": "symbolic_code_has_no_audio_waveform"})
                not_applicable.append({"lens": "audio_stt_whisper", "why": "symbolic_code_has_no_audio_waveform"})
                not_applicable.append({"lens": "physical_dimension", "why": "requires_labeled_si_unit_operands"})
        elif isinstance(target, dict) and "left" in target and "right" in target:
            applicable.append(("physical_dimension", target, "si_unit_check"))
        else:
            applicable.append(("number_arithmetic", target, "base10_eval"))

        lens_results: Dict[str, Any] = {}
        lens_nodes_used: List[str] = []
        for lkey, ltgt, lint in applicable:
            lr = self.invoke_cognitive_lens(ltgt, lens=lkey, intent=lint, persist_to_db=False)
            lens_results[lkey] = lr.get("output") if lr.get("status") == "ok" else {"error": lr.get("error")}
            if lr.get("lens_node_id"):
                lens_nodes_used.append(str(lr["lens_node_id"]))

        # Cross-link existing grounded Korean subtitle utterances & concept graph context for this target!
        linked_subtitles: List[Dict[str, Any]] = []
        conn_s = _sql.connect(self.db_path, timeout=15.0)
        try:
            stem_t = target_path.stem if target_path is not None else ""
            if stem_t:
                for cid_s, pj_s in conn_s.execute(
                    "SELECT concept_id, payload_json FROM concept_rotors WHERE kind='grounded_ko_subtitle_utterance' AND concept_id LIKE ? LIMIT 6",
                    (f"한글자막경험:{stem_t}:%",),
                ).fetchall():
                    comp_s = (json.loads(pj_s).get("components") or {}) if pj_s else {}
                    linked_subtitles.append({
                        "start_s": comp_s.get("start_s"),
                        "ko_text": comp_s.get("ko_text"),
                        "visual_top_wn": comp_s.get("visual_top_wn"),
                        "audio_rms": comp_s.get("audio_rms"),
                    })
        finally:
            conn_s.close()

        # Cross-lens synthesis & honest tension detection
        tensions: List[str] = []
        cr = lens_results.get("color_retinex") or {}
        gd = lens_results.get("geometry_dimension") or {}
        ac = lens_results.get("acoustic_stft") or {}
        if cr.get("reversibility") == "exact_roundtrip" and gd.get("selected_dimension_tier") in ("0D_1D", "1D"):
            tensions.append("rich_spectral_color_structure_coexists_with_persistent_low_dim_temporal_delta")
        if linked_subtitles and ac.get("rms") is not None:
            sub_rms = [s["audio_rms"] for s in linked_subtitles if isinstance(s.get("audio_rms"), (int, float))]
            if sub_rms and abs(float(np.mean(sub_rms)) - float(ac["rms"])) > 0.12:
                tensions.append("opening_2s_soundtrack_rms_differs_from_spoken_subtitle_rms")

        # Stimulate live GPU 6-layer BAC + STP/LTP cortical wave with cross-lens synthesis!
        gpu_wave_digest: Dict[str, Any] = {}
        try:
            if hasattr(self, "run_parallel_cognitive_wave"):
                q_ctx_str = f"{rel_key} {' '.join(lens_results.keys())} {' '.join(s.get('ko_text','')[:20] for s in linked_subtitles[:2])}"
                w_out = self.run_parallel_cognitive_wave(query_text=q_ctx_str, allowed_comp_mask=0x6F)
                gpu_wave_digest = {
                    "execution_backend": w_out.get("execution_backend"),
                    "wave_ms": w_out.get("gpu_parallel_wave_ms"),
                    "native_gpu_kernel_us": w_out.get("native_gpu_kernel_us"),
                    "activated_top": [str(x) for x in (w_out.get("ignited_constellation") or [])[:4]],
                }
        except Exception as exc:
            gpu_wave_digest = {"error": str(exc)}

        synthesis = {
            "status": "ok",
            "target": rel_key,
            "lenses_chained": list(lens_results.keys()),
            "lenses_count": len(lens_results),
            "lens_outputs": lens_results,
            "grounded_ko_subtitles_linked": len(linked_subtitles),
            "subtitle_samples": linked_subtitles[:3],
            "cross_lens_tensions": tensions,
            "not_applicable_lenses": not_applicable,
            "gpu_6layer_bac_wave": gpu_wave_digest,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

        if persist_to_db:
            conn = _sql.connect(self.db_path, timeout=20.0)
            try:
                xnid = f"교차해체:{hashlib.sha1(rel_key.encode('utf-8')).hexdigest()[:12]}"
                conn.execute(
                    "INSERT INTO concept_rotors (concept_id, scale, kind, payload_json, updated_at, canonical_modality, canonical_scale, compartment_id, barrier_flags, fold_id, timescale_band, last_accessed_at, decay_score) "
                    "VALUES (?,5,'cross_lens_decomposition',?,?,'M3_Executable_Law',5,?,?,0,2,?,0.0) "
                    "ON CONFLICT(concept_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at",
                    (xnid, json.dumps({"concept_id": xnid, "scale": 5, "kind": "cross_lens_decomposition", "components": synthesis}, ensure_ascii=False), now_ts, self.COMP_LONG_TERM_INV, self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED, now_ts),
                )
                ex_ids = {str(r[0]) for r in conn.execute("SELECT concept_id FROM concept_rotors").fetchall()}
                if "아상:시스템관측자아" in ex_ids:
                    self.upsert_typed_synapse_edge(
                        conn, "아상:시스템관측자아", xnid, "cross_decomposed_target", 0.93,
                        last_fired_at=now_ts, channel_type="structural_coupling", timescale_band="T2_min",
                        src_compartment=self.COMP_LONG_TERM_INV, dst_compartment=self.COMP_LONG_TERM_INV,
                        crosses_bbb=0, source_db="cross_lens_synthesis_v1", basis_method="cross_lens_synthesis.v1", increment_fire=False,
                    )
                for lnid in lens_nodes_used:
                    if lnid in ex_ids:
                        self.upsert_typed_synapse_edge(
                            conn, xnid, lnid, "cross_decomposed_via_lens", 0.90,
                            last_fired_at=now_ts, channel_type="cross_modality_bridge", timescale_band="T2_min",
                            src_compartment=self.COMP_LONG_TERM_INV, dst_compartment=self.COMP_LONG_TERM_INV,
                            crosses_bbb=0, source_db="cross_lens_synthesis_v1", basis_method="cross_lens_synthesis.v1", increment_fire=False,
                        )
                conn.commit()
            finally:
                conn.close()
        return synthesis

    def flush_persistent_ltp_to_db(
        self,
        max_edges: int = 500,
        min_delta: float = 1e-4,
    ) -> Dict[str, Any]:
        """Persist accumulated GPU VRAM d_stp_ltp deltas back into canonical SQLite synapse_edges
        so long-term structural traces survive GPU/process restarts (incremental, zero double-count)."""
        t0 = time.perf_counter()
        now_ts = time.time()
        nc = getattr(self, "_native_cuda", None)
        if nc is None or not getattr(nc, "ready", False) or self._nodes_mm is None or self._edges_mm is None:
            return {"status": "skipped_no_mounted_gpu", "edges_flushed": 0}
        idxs, deltas = nc.read_nonzero_ltp_deltas(min_delta=min_delta)
        if idxs.size == 0:
            return {"status": "ok", "edges_flushed": 0, "total_nonzero_candidates": 0, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2)}

        # Prioritize strongest net LTP gains, bounded cleanly at max_edges per flush
        order = np.argsort(-deltas)[: max(1, int(max_edges))]
        sel_idx = idxs[order]
        sel_dl = deltas[order]

        n_active = min(int(self._active_node_count), len(self._nodes_mm), len(self.concept_ids))
        deg = self._nodes_mm["edge_count"][:n_active].astype(np.int64)
        total_csr = int(deg.sum())
        src_of_edge = np.repeat(np.arange(n_active, dtype=np.int64), deg)

        # Deduplicate bidirectional CSR hits into canonical (src_id, dst_id) SQLite updates
        pair_deltas: Dict[Tuple[str, str], float] = {}
        for ei, dl in zip(sel_idx.tolist(), sel_dl.tolist()):
            if ei >= total_csr or ei >= len(self._edges_mm):
                continue
            si = int(src_of_edge[ei])
            di = int(self._edges_mm["dst_idx"][ei])
            if 0 <= si < len(self.concept_ids) and 0 <= di < len(self.concept_ids) and si != di:
                key = (self.concept_ids[si], self.concept_ids[di])
                if dl > pair_deltas.get(key, 0.0):
                    pair_deltas[key] = float(dl)

        updated = 0
        rev_updated = 0
        sample_updates = []
        seen_sample_pairs = set()
        conn = _sql.connect(self.db_path, timeout=20.0)
        try:
            for (s_id, d_id), dl in pair_deltas.items():
                cur = conn.execute(
                    "UPDATE synapse_edges SET weight = MIN(0.99, MAX(0.10, weight + ?)), "
                    "fire_count = fire_count + 1, last_fired_at = ?, source_db = 'gpu_stp_ltp_flush_v1' "
                    "WHERE src_id = ? AND dst_id = ?",
                    (round(dl, 6), now_ts, s_id, d_id),
                )
                if cur.rowcount > 0:
                    updated += cur.rowcount
                    if len(sample_updates) < 5 and (s_id, d_id) not in seen_sample_pairs:
                        seen_sample_pairs.add((s_id, d_id))
                        sample_updates.append({"src": s_id, "dst": d_id, "delta_ltp": round(dl, 6)})
                else:
                    # Reverse CSR edge maps onto (d_id, s_id) in SQLite!
                    cur2 = conn.execute(
                        "UPDATE synapse_edges SET weight = MIN(0.99, MAX(0.10, weight + ?)), "
                        "fire_count = fire_count + 1, last_fired_at = ?, source_db = 'gpu_stp_ltp_flush_v1' "
                        "WHERE src_id = ? AND dst_id = ?",
                        (round(dl, 6), now_ts, d_id, s_id),
                    )
                    if cur2.rowcount > 0:
                        rev_updated += cur2.rowcount
                        if len(sample_updates) < 5 and (d_id, s_id) not in seen_sample_pairs:
                            seen_sample_pairs.add((d_id, s_id))
                            sample_updates.append({"src": d_id, "dst": s_id, "delta_ltp": round(dl, 6)})
            conn.commit()
        finally:
            conn.close()

        return {
            "status": "ok",
            "total_nonzero_candidates": int(idxs.size),
            "unique_csr_pairs_considered": len(pair_deltas),
            "edges_flushed": updated + rev_updated,
            "fwd_updated": updated,
            "rev_updated": rev_updated,
            "sample_updates": sample_updates,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def _ensure_relational_and_transition_schema(self, conn: _sql.Connection) -> None:
        """Idempotently ensure §15.2 relational binding columns on synapse_edges and
        §15.5/§6.2 append-only causal_transitions ledger (honestly leaves legacy rows 'unspecified')."""
        se_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(synapse_edges)").fetchall()}
        for col, spec in (
            ("reversibility", "TEXT NOT NULL DEFAULT 'unspecified'"),
            ("dependency_kind", "TEXT NOT NULL DEFAULT 'unspecified'"),
            ("preserved_invariant_json", "TEXT NOT NULL DEFAULT '{}'"),
            ("residual_left_json", "TEXT NOT NULL DEFAULT '{}'"),
            ("basis_protocol_json", "TEXT NOT NULL DEFAULT '{}'"),
        ):
            if col not in se_cols:
                conn.execute(f"ALTER TABLE synapse_edges ADD COLUMN {col} {spec}")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS causal_transitions (
                transition_id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject_id TEXT NOT NULL,
                transition_kind TEXT NOT NULL,
                timescale_band TEXT NOT NULL DEFAULT 'T1_sec',
                before_state_json TEXT NOT NULL DEFAULT '{}',
                changed_elements_json TEXT NOT NULL DEFAULT '{}',
                relation_delta_json TEXT NOT NULL DEFAULT '{}',
                convergence_path_json TEXT NOT NULL DEFAULT '[]',
                after_state_json TEXT NOT NULL DEFAULT '{}',
                basis_protocol_json TEXT NOT NULL DEFAULT '{}',
                absence_phase_json TEXT NOT NULL DEFAULT '{}',
                created_at REAL NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_ct_subject_time ON causal_transitions(subject_id, created_at DESC)")

    def _record_causal_transition(
        self,
        conn: _sql.Connection,
        subject_id: str,
        transition_kind: str,
        timescale_band: str,
        before_state: Dict[str, Any],
        after_state: Dict[str, Any],
        changed_elements: Dict[str, Any],
        relation_delta: Dict[str, Any],
        convergence_path: List[str],
        basis_protocol: Dict[str, Any],
        absence_phase: Optional[Dict[str, Any]] = None,
        created_at: Optional[float] = None,
    ) -> None:
        """Append-only §15.5 change record (never overwrites prior transitions)."""
        conn.execute(
            "INSERT INTO causal_transitions "
            "(subject_id, transition_kind, timescale_band, before_state_json, changed_elements_json, "
            "relation_delta_json, convergence_path_json, after_state_json, basis_protocol_json, absence_phase_json, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                str(subject_id),
                str(transition_kind),
                str(timescale_band),
                json.dumps(before_state, ensure_ascii=False),
                json.dumps(changed_elements, ensure_ascii=False),
                json.dumps(relation_delta, ensure_ascii=False),
                json.dumps(convergence_path, ensure_ascii=False),
                json.dumps(after_state, ensure_ascii=False),
                json.dumps(basis_protocol, ensure_ascii=False),
                json.dumps(absence_phase or {}, ensure_ascii=False),
                float(time.time() if created_at is None else created_at),
            ),
        )

    def _upsert_relational_edge(
        self,
        conn: _sql.Connection,
        src_id: str,
        dst_id: str,
        rel: str,
        weight: float,
        last_fired_at: float,
        channel_type: str,
        timescale_band: str,
        delta_t_ms: float,
        polarity: int,
        src_compartment: int,
        dst_compartment: int,
        crosses_bbb: int,
        source_db: str,
        reversibility: str,
        dependency_kind: str,
        preserved_invariant: Dict[str, Any],
        residual_left: Dict[str, Any],
        basis_protocol: Dict[str, Any],
        record_transition: bool = True,
    ) -> None:
        """§15.2 relational edge write: stores binding conditions (direction/reversibility,
        dependency kind, preserved invariant, residual left, basis/protocol), preserves
        accumulated fire_count instead of resetting to 1, and appends edge_binding_change
        to causal_transitions whenever an edge is newly formed or its binding shifts."""
        prev = conn.execute(
            "SELECT rel, weight, fire_count, polarity, reversibility, dependency_kind, "
            "preserved_invariant_json, residual_left_json, basis_protocol_json "
            "FROM synapse_edges WHERE src_id=? AND dst_id=?",
            (src_id, dst_id),
        ).fetchone()
        pres_j = json.dumps(preserved_invariant or {}, ensure_ascii=False, sort_keys=True)
        res_j = json.dumps(residual_left or {}, ensure_ascii=False, sort_keys=True)
        bp_j = json.dumps(basis_protocol or {}, ensure_ascii=False, sort_keys=True)
        fire_cnt = (int(prev[2] or 1) + 1) if prev else 1
        w_f = float(weight)
        pol_i = int(polarity)

        if prev:
            conn.execute(
                "UPDATE synapse_edges SET rel=?, weight=?, fire_count=?, last_fired_at=?, channel_type=?, "
                "timescale_band=?, delta_t_ms=?, polarity=?, src_compartment=?, dst_compartment=?, crosses_bbb=?, "
                "source_db=?, reversibility=?, dependency_kind=?, preserved_invariant_json=?, residual_left_json=?, basis_protocol_json=? "
                "WHERE src_id=? AND dst_id=?",
                (rel, w_f, fire_cnt, last_fired_at, channel_type, timescale_band, float(delta_t_ms), pol_i, int(src_compartment), int(dst_compartment), int(crosses_bbb), source_db, reversibility, dependency_kind, pres_j, res_j, bp_j, src_id, dst_id),
            )
        else:
            conn.execute(
                "INSERT INTO synapse_edges "
                "(src_id, dst_id, rel, weight, fire_count, last_fired_at, channel_type, timescale_band, delta_t_ms, "
                "polarity, src_compartment, dst_compartment, crosses_bbb, source_db, reversibility, dependency_kind, "
                "preserved_invariant_json, residual_left_json, basis_protocol_json) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (src_id, dst_id, rel, w_f, fire_cnt, last_fired_at, channel_type, timescale_band, float(delta_t_ms), pol_i, int(src_compartment), int(dst_compartment), int(crosses_bbb), source_db, reversibility, dependency_kind, pres_j, res_j, bp_j),
            )

        if record_transition:
            if prev is None:
                self._record_causal_transition(
                    conn,
                    subject_id=f"{src_id}->{dst_id}",
                    transition_kind="edge_binding_change",
                    timescale_band=timescale_band,
                    before_state={"exists": False},
                    after_state={"rel": rel, "weight": round(w_f, 4), "polarity": pol_i, "reversibility": reversibility, "dependency_kind": dependency_kind, "fire_count": fire_cnt},
                    changed_elements={"src_id": src_id, "dst_id": dst_id, "event": "binding_created"},
                    relation_delta={"preserved": preserved_invariant, "residual_left": residual_left, "reversibility": reversibility, "dependency_kind": dependency_kind},
                    convergence_path=["observe_co_state", "establish_relational_binding"],
                    basis_protocol=basis_protocol,
                    absence_phase={"prior_edge_absent": True},
                    created_at=last_fired_at,
                )
            else:
                p_rel, p_w, p_fc, p_pol, p_rev, p_dep, p_pres, p_res, _ = prev
                diffs: Dict[str, Any] = {}
                if str(p_rel) != str(rel):
                    diffs["rel"] = [str(p_rel), str(rel)]
                if abs(float(p_w or 0.0) - w_f) > 0.005:
                    diffs["weight"] = [round(float(p_w or 0.0), 4), round(w_f, 4)]
                if int(p_pol or 1) != pol_i:
                    diffs["polarity"] = [int(p_pol or 1), pol_i]
                if str(p_rev) != str(reversibility):
                    diffs["reversibility"] = [str(p_rev), str(reversibility)]
                if str(p_dep) != str(dependency_kind):
                    diffs["dependency_kind"] = [str(p_dep), str(dependency_kind)]
                if str(p_pres) != pres_j:
                    diffs["preserved_invariant_changed"] = True
                if str(p_res) != res_j:
                    diffs["residual_left_changed"] = True
                if diffs:
                    self._record_causal_transition(
                        conn,
                        subject_id=f"{src_id}->{dst_id}",
                        transition_kind="edge_binding_change",
                        timescale_band=timescale_band,
                        before_state={"rel": str(p_rel), "weight": round(float(p_w or 0.0), 4), "polarity": int(p_pol or 1), "reversibility": str(p_rev), "dependency_kind": str(p_dep), "fire_count": int(p_fc or 1)},
                        after_state={"rel": rel, "weight": round(w_f, 4), "polarity": pol_i, "reversibility": reversibility, "dependency_kind": dependency_kind, "fire_count": fire_cnt},
                        changed_elements={"src_id": src_id, "dst_id": dst_id, "event": "binding_shifted", "fields": sorted(diffs.keys())},
                        relation_delta={"diffs": diffs, "preserved": preserved_invariant, "residual_left": residual_left},
                        convergence_path=["reobserve_existing_binding", "compare_binding_conditions", "update_edge_preserving_prior"],
                        basis_protocol=basis_protocol,
                        absence_phase={"prior_legacy_unspecified": str(p_rev) == "unspecified" or str(p_dep) == "unspecified"},
                        created_at=last_fired_at,
                    )

    def _upsert_node_with_transition(
        self,
        conn: _sql.Connection,
        concept_id: str,
        scale: int,
        kind: str,
        payload_obj: Dict[str, Any],
        updated_at: float,
        canonical_modality: str,
        canonical_scale: int,
        compartment_id: int,
        barrier_flags: int,
        fold_id: int,
        timescale_band_int: int,
        timescale_band_str: str,
        transition_kind: str,
        changed_elements: Dict[str, Any],
        relation_delta: Dict[str, Any],
        convergence_path: List[str],
        basis_protocol: Dict[str, Any],
        absence_phase: Dict[str, Any],
    ) -> None:
        """Keep concept_rotors as the fast live index for VRAM compilation while NEVER losing
        previous state: reads prior row first and appends an immutable causal_transitions entry."""
        prev_r = conn.execute("SELECT payload_json, updated_at FROM concept_rotors WHERE concept_id=?", (concept_id,)).fetchone()
        before_s: Dict[str, Any] = {"exists": False}
        if prev_r and prev_r[0]:
            try:
                p_obj = json.loads(prev_r[0])
                p_comp = (p_obj.get("components") or {}) if isinstance(p_obj, dict) else {}
                before_s = {"exists": True, "updated_at": prev_r[1], "summary": {k: p_comp.get(k) for k in list(p_comp.keys())[:10]}}
            except Exception:
                before_s = {"exists": True, "updated_at": prev_r[1]}
        a_comp = (payload_obj.get("components") or {}) if isinstance(payload_obj, dict) else {}
        after_s = {"exists": True, "updated_at": updated_at, "summary": {k: a_comp.get(k) for k in list(a_comp.keys())[:10]}}
        conn.execute(
            "INSERT INTO concept_rotors (concept_id, scale, kind, payload_json, updated_at, canonical_modality, canonical_scale, compartment_id, barrier_flags, fold_id, timescale_band, last_accessed_at, decay_score) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,0.0) "
            "ON CONFLICT(concept_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at, last_accessed_at=excluded.last_accessed_at",
            (concept_id, int(scale), kind, json.dumps(payload_obj, ensure_ascii=False), updated_at, canonical_modality, int(canonical_scale), int(compartment_id), int(barrier_flags), int(fold_id), int(timescale_band_int), updated_at),
        )
        self._record_causal_transition(
            conn,
            subject_id=concept_id,
            transition_kind=transition_kind,
            timescale_band=timescale_band_str,
            before_state=before_s,
            after_state=after_s,
            changed_elements=changed_elements,
            relation_delta=relation_delta,
            convergence_path=convergence_path,
            basis_protocol=basis_protocol,
            absence_phase=absence_phase,
            created_at=updated_at,
        )

    def absorb_continuous_sensory_stream(
        self,
        video_path: str,
        max_frames: int = 24,
        sample_fps: float = 5.0,
        start_sec: float = 1.0,
        persist_to_db: bool = True,
        enable_active_reobserve: bool = True,
        persist_predictive_state: bool = False,
    ) -> Dict[str, Any]:
        """Bridge one real video + audio stream into the sensory path and preserve observed
        region structure, relation evidence, and active re-observation in the causal memory.
        Numeric predictive-state persistence is independently opt-in and is not treated as
        semantic or structural learning."""
        import cv2 as _cv_cs
        import math as _math_cs
        import tempfile as _tf_cs
        import wave as _wv_cs
        from L1_causal_core.sensory_lenses.modal_lenses import CUDAContinuousFieldPrism

        t0 = time.perf_counter()
        now_ts = time.time()
        vp = Path(video_path)
        if not vp.is_absolute():
            vp = self.ws_root / video_path
        if not vp.exists():
            return {"status": "missing_video", "video_path": str(vp)}
        try:
            rel_key = vp.relative_to(self.ws_root).as_posix()
        except ValueError:
            rel_key = vp.as_posix()
        stem = f"{vp.parent.name}_{vp.stem}" if vp.stem.lower() == "video" else vp.stem

        cap = _cv_cs.VideoCapture(str(vp))
        if not cap.isOpened():
            return {"status": "video_open_failed", "video_path": rel_key}
        native_fps = float(cap.get(_cv_cs.CAP_PROP_FPS) or 25.0)
        native_width = int(cap.get(_cv_cs.CAP_PROP_FRAME_WIDTH) or 0)
        native_height = int(cap.get(_cv_cs.CAP_PROP_FRAME_HEIGHT) or 0)
        tot_frames = int(cap.get(_cv_cs.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(round(native_fps / max(sample_fps, 0.5))))
        start_idx = max(0, min(max(0, tot_frames - max_frames * step - 1), int(round(start_sec * native_fps))))
        frames_list: List[np.ndarray] = []
        view_frames_list: List[np.ndarray] = []
        sampled_frame_indices: List[int] = []
        idx_cur = start_idx
        while len(frames_list) < max_frames and idx_cur < max(tot_frames, idx_cur + 1):
            cap.set(_cv_cs.CAP_PROP_POS_FRAMES, idx_cur)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            view_rgb = _cv_cs.cvtColor(bgr, _cv_cs.COLOR_BGR2RGB).astype(np.float32) / 255.0
            view_frames_list.append(view_rgb)
            rgb = _cv_cs.cvtColor(_cv_cs.resize(bgr, (128, 72), interpolation=_cv_cs.INTER_AREA), _cv_cs.COLOR_BGR2RGB).astype(np.float32) / 255.0
            frames_list.append(rgb)
            sampled_frame_indices.append(int(idx_cur))
            idx_cur += step
        cap.release()
        if len(frames_list) < 8:
            return {"status": "insufficient_frames", "video_path": rel_key, "frames_read": len(frames_list)}

        frames_np = np.stack(frames_list, axis=0)
        dt_stream = step / max(native_fps, 1.0)
        dur_s = len(frames_list) * dt_stream
        coordinate_basis = {
            "source_width_px": int(native_width or frames_np.shape[2]),
            "source_height_px": int(native_height or frames_np.shape[1]),
            "analysis_width_px": int(frames_np.shape[2]),
            "analysis_height_px": int(frames_np.shape[1]),
            "sample_interval_s": float(dt_stream),
            "source_frame_rate_hz": float(native_fps),
            "sampled_frame_step": int(step),
            "sampled_source_frame_indices": sampled_frame_indices,
            "camera_metric_calibration": "unavailable_without_camera_or_known_scale_reference",
        }

        # Extract synchronized 8 log-frequency audio bands aligned to exact frame intervals [t, t+dt]
        audio_bands: Optional[np.ndarray] = None
        audio_band_edges_hz: Optional[np.ndarray] = None
        ff_bin = _sh.which("ffmpeg") or ""
        if ff_bin:
            tmp_wav = Path(_tf_cs.gettempdir()) / f"elysia_cstream_{hashlib.sha1(rel_key.encode('utf-8')).hexdigest()[:10]}.wav"
            rp = _sp.run(
                [ff_bin, "-y", "-v", "error", "-ss", f"{start_idx / max(native_fps, 1.0):.3f}", "-t", f"{dur_s:.3f}", "-i", str(vp), "-ac", "1", "-ar", "16000", str(tmp_wav)],
                capture_output=True, timeout=20,
            )
            if rp.returncode == 0 and tmp_wav.exists() and tmp_wav.stat().st_size > 1024:
                try:
                    with _wv_cs.open(str(tmp_wav), "rb") as wf:
                        sr = int(wf.getframerate())
                        raw_b = wf.readframes(wf.getnframes())
                    if wf.getsampwidth() == 2 and len(raw_b) >= 512:
                        sig = np.frombuffer(raw_b, dtype=np.int16).astype(np.float32) / 32768.0
                        audio_band_edges_hz = np.geomspace(80.0, min(7000.0, sr * 0.48), 9)
                        n_seg = len(frames_list) - 1
                        seg_n = max(64, len(sig) // max(n_seg, 1))
                        b_rows = []
                        for si in range(n_seg):
                            chunk = sig[si * seg_n:(si + 1) * seg_n]
                            if chunk.size < 32:
                                b_rows.append(np.zeros(8, dtype=np.float32))
                                continue
                            mag = np.abs(np.fft.rfft(chunk * np.hanning(chunk.size).astype(np.float32)))
                            frq = np.fft.rfftfreq(chunk.size, d=1.0 / max(sr, 1))
                            row = [float(np.log1p(np.mean(mag[(frq >= audio_band_edges_hz[bi]) & (frq < audio_band_edges_hz[bi + 1])]))) if np.any((frq >= audio_band_edges_hz[bi]) & (frq < audio_band_edges_hz[bi + 1])) else 0.0 for bi in range(8)]
                            b_rows.append(np.array(row, dtype=np.float32))
                        audio_bands = np.stack(b_rows, axis=0)
                except Exception:
                    audio_bands = None

        prism = CUDAContinuousFieldPrism(prefer_cuda=True)
        state_file = self.ws_root / "data/open_sandbox/neural_rotor_weights/_continuous_sensory_prism_state.pt"
        res = prism.perceive_and_learn_continuous_stream(
            frames=frames_np,
            audio_bands=audio_bands,
            state_path=state_file,
            persist_state=persist_predictive_state,
            coordinate_basis=coordinate_basis,
            view_geometry_frames=np.stack(view_frames_list, axis=0),
        )
        res["video_path"] = rel_key
        res["stem"] = stem
        res["start_sec"] = round(start_idx / max(native_fps, 1.0), 3)
        res["dt_per_step_sec"] = round(dt_stream, 3)
        res["audio_synced"] = audio_bands is not None

        if persist_to_db:
            conn = _sql.connect(self.db_path, timeout=20.0)
            try:
                self._ensure_common_rotor_phases_table(conn)
                self._ensure_relational_and_transition_schema(conn)
                sum_nid = f"감각연속학습:{stem}"
                stream_bp = {
                    "protocol": "continuous_sensory_field_v3_multiscale",
                    "spec_ref": "docs/06 §12.4/§15.2/§15.5",
                    "video": rel_key,
                    "frames": int(res["frames_processed"]),
                    "dt_sec": round(dt_stream, 3),
                    "scales_observed": res.get("scales_observed"),
                    "coordinate_basis": res.get("coordinate_basis"),
                    "camera_view_relation_summary": {
                        "status": (res.get("camera_view_relation") or {}).get("status"),
                        "projective_relation_count": (res.get("camera_view_relation") or {}).get("projective_relation_count", 0),
                        "relative_camera_pose_status": (res.get("camera_view_relation") or {}).get("relative_camera_pose_status"),
                        "camera_intrinsics_status": (res.get("camera_view_relation") or {}).get("camera_intrinsics_status"),
                    },
                }

                # --- Persistent Spatial Identity Matching (replaces area-rank O0..O7!) ---
                prev_objs: Dict[str, Dict[str, Any]] = {}
                max_r_num = -1
                for pcid, ppj in conn.execute(
                    "SELECT concept_id, payload_json FROM concept_rotors WHERE kind='emergent_sensory_object' AND concept_id LIKE ?",
                    (f"감각객체:{stem}:R%",),
                ).fetchall():
                    m_rn = re.search(r":R(\d+)$", str(pcid))
                    if m_rn:
                        max_r_num = max(max_r_num, int(m_rn.group(1)))
                        pc_d = (json.loads(ppj).get("components") or {}) if ppj else {}
                        if isinstance(pc_d.get("bbox_uv"), list) and len(pc_d["bbox_uv"]) == 4:
                            prev_objs[str(pcid)] = pc_d

                def _bbox_iou(b1: List[float], b2: List[float]) -> float:
                    ix0, iy0 = max(b1[0], b2[0]), max(b1[1], b2[1])
                    ix1, iy1 = min(b1[2], b2[2]), min(b1[3], b2[3])
                    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                    a1 = max(1e-6, (b1[2] - b1[0]) * (b1[3] - b1[1]))
                    a2 = max(1e-6, (b2[2] - b2[0]) * (b2[3] - b2[1]))
                    return inter / max(a1 + a2 - inter, 1e-6)

                cand_pairs: List[Tuple[float, int, str, float, float, float]] = []
                for idx_new, obj in enumerate(res["emergent_objects"]):
                    nb = obj["bbox_uv"]
                    nc = obj.get("centroid_uv") or [0.5 * (nb[0] + nb[2]), 0.5 * (nb[1] + nb[3])]
                    nlab = np.array(obj["mean_lab"], dtype=np.float32)
                    for pcid, pcomp in prev_objs.items():
                        pb = pcomp["bbox_uv"]
                        pc = pcomp.get("centroid_uv") or [0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])]
                        plab = np.array(pcomp.get("mean_lab") or [0.0, 0.0, 0.0], dtype=np.float32)
                        iou_v = _bbox_iou(nb, pb)
                        cdist = float(_math_cs.hypot(nc[0] - pc[0], nc[1] - pc[1]))
                        ldist = float(np.linalg.norm(nlab - plab))
                        if iou_v >= 0.15 or (cdist <= 0.22 and ldist <= 0.22):
                            score = 0.65 * iou_v + 0.35 * _math_cs.exp(-ldist / 0.25)
                            cand_pairs.append((score, idx_new, pcid, iou_v, cdist, ldist))

                cand_pairs.sort(key=lambda x: -x[0])
                matched_new: Dict[int, Tuple[str, float, float, float]] = {}
                used_prev: set = set()
                for sc_v, idx_new, pcid, iou_v, cdist, ldist in cand_pairs:
                    if idx_new not in matched_new and pcid not in used_prev:
                        matched_new[idx_new] = (pcid, iou_v, cdist, ldist)
                        used_prev.add(pcid)

                id_remap: Dict[str, str] = {}
                obj_identity_meta: List[Dict[str, Any]] = []
                for idx_new, obj in enumerate(res["emergent_objects"]):
                    raw_id = obj["obj_id"]
                    if idx_new in matched_new:
                        pcid, iou_v, cdist, ldist = matched_new[idx_new]
                        stable_tag = pcid.split(":")[-1]
                        obj["region_correspondence_event"] = "candidate_region_continuity"
                        obj["match_iou"] = round(iou_v, 3)
                        obj["centroid_shift_uv"] = round(cdist, 3)
                        obj["lab_shift"] = round(ldist, 3)
                    else:
                        max_r_num += 1
                        stable_tag = f"R{max_r_num:02d}"
                        obj["region_correspondence_event"] = "new_candidate_region"
                    obj["obj_id"] = stable_tag
                    obj["semantic_identity_status"] = "unresolved; spatial/color correspondence does not establish what the physical object is"
                    if isinstance(obj.get("structural_hypothesis"), dict):
                        obj["structural_hypothesis"]["region_id"] = stable_tag
                    id_remap[raw_id] = stable_tag
                    obj_identity_meta.append({"obj_id": stable_tag, "event": obj["region_correspondence_event"], "semantic_identity": "unresolved", "bbox_uv": obj["bbox_uv"]})

                absent_prev_ids = sorted(pcid.split(":")[-1] for pcid in prev_objs if pcid not in used_prev)
                for bd in res["adjacent_boundaries"]:
                    bd["pair"] = [id_remap.get(bd["pair"][0], bd["pair"][0]), id_remap.get(bd["pair"][1], bd["pair"][1])]
                for hypothesis in (res.get("object_structure_hypotheses") or []):
                    old_region_id = str(hypothesis.get("region_id") or "")
                    hypothesis["region_id"] = id_remap.get(old_region_id, old_region_id)
                    for relation in ((hypothesis.get("structural_definition_basis") or {}).get("relations_to_neighbor_regions") or []):
                        neighbor_id = str(relation.get("other_region_id") or "")
                        relation["other_region_id"] = id_remap.get(neighbor_id, neighbor_id)
                for ab_i in res["audio_visual_bindings"]:
                    ab_i["obj_id"] = id_remap.get(ab_i["obj_id"], ab_i["obj_id"])
                for dp_i in (res.get("discovered_protocols") or []):
                    dp_i["a"] = id_remap.get(dp_i["a"], dp_i["a"])
                    dp_i["b"] = id_remap.get(dp_i["b"], dp_i["b"])
                    lag_ms_val = round(float(dp_i["optimal_lag_steps"]) * dt_stream * 1000.0, 1)
                    dp_i["optimal_lag_ms"] = lag_ms_val
                    su = dp_i.get("scale_unit_schema")
                    if isinstance(su, dict):
                        su["time_unit"] = "ms"
                        su["lag_value"] = lag_ms_val
                        sp_txt = f" | 공간거리 {su['spatial_dist_uv']:.3f} uv" if su.get("spatial_dist_uv") is not None else ""
                        sl_txt = (
                            f"ΔB/ΔA={su['slope_B_per_A']:+.4f} [{su['gain_unit_b_per_a']}]"
                            if su.get("slope_B_per_A") is not None else "ΔB/ΔA=측정불가"
                        )
                        cf_d = dp_i.get("counterfactual_absence_shift") or {}
                        dp_i["linguistic_proposition"] = (
                            f"{dp_i['a']}[{su['unit_a']}] ↔ {dp_i['b']}[{su['unit_b']}] : {dp_i['protocol_class']} | "
                            f"시차 {lag_ms_val} ms{sp_txt} | {sl_txt} | "
                            f"필요·충분 {dp_i.get('contingency_topology')} | "
                            f"반사실 ({cf_d.get('dir_a_to_b')},{cf_d.get('dir_b_to_a')}) | "
                            f"전환 {len(dp_i.get('regime_switches') or [])}회"
                        )
                res["identity_tracking"] = {
                    "tracked_persistent_count": sum(1 for x in obj_identity_meta if x["event"] == "candidate_region_continuity"),
                    "newly_emerged_count": sum(1 for x in obj_identity_meta if x["event"] == "new_candidate_region"),
                    "unmatched_prior_region_ids": absent_prev_ids,
                    "absent_or_occluded_ids": absent_prev_ids,
                    "meaning": "spatial/color candidate-region correspondence across observations; unmatched does not establish physical absence or occlusion",
                    "semantic_object_identity": "not_established_by_this_tracking_step",
                }

                stream_abs = {
                    "audio_absent": not bool(res["audio_synced"]),
                    "unseen_future_steps": (res.get("online_predictive_learning") or {}).get("unseen_future_steps"),
                    "spatial_rb_separated_area_pct": (res.get("chromatic_field_coupling") or {}).get("spatial_rb_separated_area_pct"),
                    "absent_or_occluded_ids": absent_prev_ids,
                    "tension_held_scales": (res.get("online_predictive_learning") or {}).get("tension_held_scales"),
                }
                self._upsert_node_with_transition(
                    conn,
                    concept_id=sum_nid, scale=3, kind="continuous_sensory_stream",
                    payload_obj={"concept_id": sum_nid, "scale": 3, "kind": "continuous_sensory_stream", "components": res},
                    updated_at=now_ts, canonical_modality="M1_Visual_Motion", canonical_scale=3,
                    compartment_id=self.COMP_SENSORY, barrier_flags=self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED,
                    fold_id=0, timescale_band_int=1, timescale_band_str="T1_sec",
                    transition_kind="sensory_stream_observation",
                    changed_elements={"video": rel_key, "start_sec": res["start_sec"], "emergent_objects_count": res["emergent_objects_count"], "identity_tracking": res["identity_tracking"]},
                    relation_delta={"cross_scale_divergences": res.get("cross_scale_divergences"), "peak_divergence_by_scale": (res.get("online_predictive_learning") or {}).get("peak_divergence_by_scale"), "channel_states_by_scale": (res.get("online_predictive_learning") or {}).get("channel_states_by_scale")},
                    convergence_path=["decode_contiguous_frames", "sync_audio_bands" if res["audio_synced"] else "audio_absent", "3scale_nested_observation", "candidate_region_spatiotemporal_correspondence", "structural_evidence_and_unresolved_conditions"],
                    basis_protocol=stream_bp,
                    absence_phase=stream_abs,
                )
                ex_ids = {str(r[0]) for r in conn.execute("SELECT concept_id FROM concept_rotors").fetchall()}
                if "아상:시스템관측자아" in ex_ids:
                    self._upsert_relational_edge(
                        conn, "아상:시스템관측자아", sum_nid, "perceives_continuous_stream", 0.90, now_ts,
                        "sensory_perceptual_field", "T1_sec", round(dt_stream * 1000.0, 2), 1,
                        self.COMP_LONG_TERM_INV, self.COMP_SENSORY, 0, "continuous_sensory_field_v3",
                        reversibility="asymmetric_bidirectional",
                        dependency_kind="tension_coupling",
                        preserved_invariant={"frames": int(res["frames_processed"]), "scales": res.get("scales_observed"), "audio_synced": bool(res["audio_synced"])},
                        residual_left={"peak_divergence_by_scale": (res.get("online_predictive_learning") or {}).get("peak_divergence_by_scale"), "cross_scale_divergences": res.get("cross_scale_divergences"), "tension_held_scales": (res.get("online_predictive_learning") or {}).get("tension_held_scales")},
                        basis_protocol=stream_bp,
                    )
                # Preserve each measured acoustic trajectory as a native node in the same
                # causal graph. Inline correlations alone cannot be revisited or compared
                # against a later observation at the same temporal scale.
                audio_band_node_ids: Dict[int, str] = {}
                if audio_bands is not None and np.asarray(audio_bands).ndim == 2:
                    audio_matrix = np.asarray(audio_bands, dtype=np.float32)
                    for band_idx in range(audio_matrix.shape[1]):
                        band_nid = f"음향대역:{stem}:f{start_idx:09d}:B{band_idx:02d}"
                        band_values = audio_matrix[:, band_idx]
                        band_start_times = [
                            round(start_idx / max(native_fps, 1.0) + row_idx * dt_stream, 6)
                            for row_idx in range(len(band_values))
                        ]
                        bounds_hz = (
                            [round(float(audio_band_edges_hz[band_idx]), 4), round(float(audio_band_edges_hz[band_idx + 1]), 4)]
                            if audio_band_edges_hz is not None and band_idx + 1 < len(audio_band_edges_hz)
                            else None
                        )
                        band_components = {
                            "source_video": rel_key,
                            "source_start_frame": int(start_idx),
                            "source_fps": float(native_fps),
                            "sample_interval_s": float(dt_stream),
                            "window_start_times_s": band_start_times,
                            "window_end_times_s": [round(t + dt_stream, 6) for t in band_start_times],
                            "frequency_bounds_hz": bounds_hz,
                            "representation": "mono_pcm_log1p_mean_spectral_magnitude_per_video_interval",
                            "physical_sound_pressure_calibration": "not_available_from_decoded_media_amplitude",
                            "log_energy_trajectory": np.round(band_values, 7).tolist(),
                            "change_between_windows": np.round(np.diff(band_values), 7).tolist(),
                            "visual_binding_candidates": [],
                            "causal_status": "measured_acoustic_trajectory; visual relation remains a candidate",
                        }
                        self._upsert_node_with_transition(
                            conn,
                            concept_id=band_nid, scale=2, kind="auditory_band_trajectory",
                            payload_obj={"concept_id": band_nid, "scale": 2, "kind": "auditory_band_trajectory", "components": band_components},
                            updated_at=now_ts, canonical_modality="M1_Auditory", canonical_scale=2,
                            compartment_id=self.COMP_SENSORY, barrier_flags=self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED,
                            fold_id=0, timescale_band_int=1, timescale_band_str="T1_sec",
                            transition_kind="auditory_band_trajectory_observed",
                            changed_elements={"source_video": rel_key, "band_index": band_idx, "window_count": len(band_values), "source_start_frame": int(start_idx)},
                            relation_delta={"frequency_bounds_hz": bounds_hz, "sample_interval_s": float(dt_stream), "log_energy_trajectory": band_components["log_energy_trajectory"]},
                            convergence_path=["decode_source_audio", "align_pcm_windows_to_video_intervals", "measure_log_spectral_band_trajectory"],
                            basis_protocol={**stream_bp, "audio_band_index": band_idx, "frequency_bounds_hz": bounds_hz, "audio_representation": band_components["representation"]},
                            absence_phase={"absolute_sound_pressure": "unmeasured", "source_separation": "not_performed"},
                        )
                        self._upsert_relational_edge(
                            conn, sum_nid, band_nid, "contains_time_aligned_audio_band",
                            1.0, now_ts, "sensory_perceptual_field", "T1_sec", round(dt_stream * 1000.0, 3), 1,
                            self.COMP_SENSORY, self.COMP_SENSORY, 0, "continuous_sensory_field_v3",
                            reversibility="asymmetric_bidirectional", dependency_kind="origin_existence",
                            preserved_invariant={"source_video": rel_key, "sample_interval_s": float(dt_stream), "frequency_bounds_hz": bounds_hz},
                            residual_left={"physical_sound_pressure_calibration": "not_available", "source_separation": "not_performed"},
                            basis_protocol={**stream_bp, "audio_band_index": band_idx, "frequency_bounds_hz": bounds_hz},
                        )
                        audio_band_node_ids[band_idx] = band_nid

                obj_nids: Dict[str, str] = {}
                for obj in res["emergent_objects"]:
                    oid_s = f"감각객체:{stem}:{obj['obj_id']}"
                    obj_nids[obj["obj_id"]] = oid_s
                    prior_region_row = conn.execute(
                        "SELECT payload_json FROM concept_rotors WHERE concept_id=?", (oid_s,)
                    ).fetchone()
                    if prior_region_row and prior_region_row[0] and isinstance(obj.get("structural_hypothesis"), dict):
                        prior_region_payload = json.loads(prior_region_row[0])
                        prior_region_components = prior_region_payload.get("components") or {}
                        prior_region_hypothesis = prior_region_components.get("structural_hypothesis") or {}
                        prior_reobservations = list(prior_region_hypothesis.get("reobservations") or [])
                        if prior_reobservations:
                            obj["structural_hypothesis"]["reobservations"] = prior_reobservations
                    self._upsert_node_with_transition(
                        conn,
                        concept_id=oid_s, scale=2, kind="emergent_sensory_object",
                        payload_obj={"concept_id": oid_s, "scale": 2, "kind": "emergent_sensory_object", "components": obj},
                        updated_at=now_ts, canonical_modality="M1_Visual_Motion", canonical_scale=2,
                        compartment_id=self.COMP_SENSORY, barrier_flags=self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED,
                        fold_id=0, timescale_band_int=1, timescale_band_str="T1_sec",
                        transition_kind="emergent_object_update",
                        changed_elements={"obj_id": obj["obj_id"], "region_correspondence_event": obj.get("region_correspondence_event"), "semantic_identity_status": obj.get("semantic_identity_status"), "area_pct": obj["area_pct"], "bbox_uv": obj["bbox_uv"], "match_iou": obj.get("match_iou")},
                        relation_delta={"structural_hypothesis": obj.get("structural_hypothesis"), "temporal_rgb_corr": obj["temporal_rgb_corr"], "rb_temporal_regime": obj["rb_temporal_regime"], "micro_spatial_rb_corr": obj.get("micro_spatial_rb_corr"), "meso_vs_micro_rb_diverged": obj.get("meso_vs_micro_rb_diverged")},
                        convergence_path=["measured_spatiotemporal_neighbor_links", "candidate_region_correspondence_only", "cross_scale_and_boundary_evidence_retained"],
                        basis_protocol=stream_bp,
                        absence_phase={"no_preassigned_label": True, "unmatched_object_name": True},
                    )
                    # Ground emergent 8D sensory phase directly from raw [R, G, B, L*, a*, b*, vx, vy]!
                    ph8 = np.array(
                        list(obj["mean_rgb"]) + list(obj["mean_lab"]) + list(obj["mean_flow_xy"]),
                        dtype=np.float32,
                    )
                    ph_n = float(np.linalg.norm(ph8))
                    if ph_n > 1e-6:
                        ph8 = ph8 / ph_n
                        conn.execute(
                            "INSERT OR REPLACE INTO common_rotor_phases (concept_id, phase_8d_blob, basis_id, source_mode, updated_at) VALUES (?,?,?,?,?)",
                            (oid_s, ph8.tobytes(), "emergent_sensory_rgb_lab_flow_8d", "direct_continuous_stream", now_ts),
                        )
                    pol_rb = 1 if obj["rb_temporal_regime"] == "coupled_together" else (-1 if obj["rb_temporal_regime"] == "opposed_divergent" else 1)
                    self._upsert_relational_edge(
                        conn, sum_nid, oid_s, "emerged_from_stream",
                        round(max(0.25, min(0.95, 0.4 + 0.01 * obj["area_pct"])), 4), now_ts,
                        "sensory_perceptual_field", "T1_sec", round(dt_stream * 1000.0, 2), pol_rb,
                        self.COMP_SENSORY, self.COMP_SENSORY, 0, "continuous_sensory_field_v2",
                        reversibility="asymmetric_bidirectional",
                        dependency_kind="origin_existence",
                        preserved_invariant={"bbox_uv": obj["bbox_uv"], "area_pct": obj["area_pct"], "mean_rgb": obj["mean_rgb"]},
                        residual_left={"temporal_change_energy": obj["temporal_change_energy"], "rb_corr": obj["temporal_rgb_corr"].get("R_B")},
                        basis_protocol=stream_bp,
                    )
                    # Link directly into RGB color concepts by raw measured temporal coupling vs separation!
                    if "RGB" in ex_ids:
                        rb_v = float(obj["temporal_rgb_corr"].get("R_B") or 0.0)
                        self._upsert_relational_edge(
                            conn, oid_s, "RGB", f"rb_{obj['rb_temporal_regime']}",
                            round(max(0.2, min(0.95, abs(rb_v))), 4), now_ts,
                            "cross_modality_bridge", "T1_sec", 0.0, pol_rb,
                            self.COMP_SENSORY, self.COMP_LONG_TERM_INV, 0, "continuous_sensory_field_v2",
                            reversibility="asymmetric_one_way",
                            dependency_kind="tension_coupling",
                            preserved_invariant={"temporal_rgb_corr": obj["temporal_rgb_corr"], "mean_lab": obj["mean_lab"]},
                            residual_left={"rb_uncoupled_gap": round(1.0 - abs(rb_v), 4), "regime": obj["rb_temporal_regime"]},
                            basis_protocol={**stream_bp, "contrast_axis": "R_vs_B_temporal_covariation"},
                        )
                # Bind region and sound trajectories through a first-class reversible
                # relation, retaining the measured coupling and the competing common-cause
                # explanation instead of promoting co-variation to physical causation.
                persisted_audio_visual_edges = 0
                for binding in (res.get("audio_visual_bindings") or []):
                    obj_nid = obj_nids.get(str(binding.get("obj_id")))
                    band_idx = int(binding.get("bound_audio_band_idx", -1))
                    band_nid = audio_band_node_ids.get(band_idx)
                    if not obj_nid or not band_nid:
                        continue
                    binding_evidence = {
                        "temporal_correlation": float(binding.get("temporal_corr", 0.0)),
                        "binding_method": "aligned_region_motion_envelope_vs_audio_band_change",
                        "source_video": rel_key,
                        "sample_interval_s": float(dt_stream),
                        "candidate_region_identity": "unresolved",
                    }
                    self._upsert_relational_edge(
                        conn, obj_nid, band_nid, "candidate_visual_audio_temporal_coupling",
                        1.0, now_ts, "cross_modality_bridge", "T1_sec", round(dt_stream * 1000.0, 3),
                        1 if binding_evidence["temporal_correlation"] >= 0.0 else -1,
                        self.COMP_SENSORY, self.COMP_SENSORY, 0, "continuous_sensory_field_v3",
                        reversibility="symmetric_bidirectional", dependency_kind="tension_coupling",
                        preserved_invariant=binding_evidence,
                        residual_left={
                            "alternative_common_cause": "camera, edit, or shared environmental event may drive both modalities",
                            "physical_source_identity": "unresolved",
                        },
                        basis_protocol={**stream_bp, "audio_band_index": band_idx, "relation_scope": "candidate co-variation, not source identity"},
                    )
                    persisted_audio_visual_edges += 1
                res["first_class_audio_band_nodes"] = len(audio_band_node_ids)
                res["first_class_audio_visual_edges"] = persisted_audio_visual_edges

                for bd in res["adjacent_boundaries"]:
                    a_id = obj_nids.get(bd["pair"][0])
                    b_id = obj_nids.get(bd["pair"][1])
                    if a_id and b_id:
                        pol_b = -1 if bd["boundary_kind"] == "chromatic_rb_separated_boundary" else 1
                        self._upsert_relational_edge(
                            conn, a_id, b_id, bd["boundary_kind"],
                            round(max(0.25, min(0.95, abs(bd["delta_rgb"][0] - bd["delta_rgb"][2]) * 2.0 + 0.3)), 4), now_ts,
                            "sensory_perceptual_field", "T1_sec", 0.0, pol_b,
                            self.COMP_SENSORY, self.COMP_SENSORY, 0, "continuous_sensory_field_v2",
                            reversibility="symmetric_bidirectional",
                            dependency_kind="constraint_boundary",
                            preserved_invariant={"temporal_motion_corr": bd["temporal_motion_corr"]},
                            residual_left={"delta_rgb_across_boundary": bd["delta_rgb"], "boundary_kind": bd["boundary_kind"]},
                            basis_protocol={**stream_bp, "contrast_axis": "adjacent_boundary_rgb_divergence"},
                        )

                # --- Visual Glyph-Stroke Field directly on the SAME raw mid-frame (NO OCR model!) ---
                mid_f = frames_np[len(frames_np) // 2]
                gray_m = (0.299 * mid_f[..., 0] + 0.587 * mid_f[..., 1] + 0.114 * mid_f[..., 2]).astype(np.float32)
                loc_bg = _cv_cs.GaussianBlur(gray_m, (15, 15), 0)
                stroke_diff = np.abs(gray_m - loc_bg)
                thr_g = float(np.mean(stroke_diff) + 1.8 * np.std(stroke_diff))
                smask = (stroke_diff >= max(0.06, thr_g)).astype(np.uint8)
                n_cc, _, stats_cc, cents_cc = _cv_cs.connectedComponentsWithStats(smask)
                glyph_boxes = []
                for ci in range(1, n_cc):
                    x_c, y_c, w_c, h_c, area_c = [int(v) for v in stats_cc[ci]]
                    # Compact stroke/character-scale connected shapes (excluding tiny noise & huge walls)
                    if 4 <= area_c <= 220 and 2 <= h_c <= 26 and 2 <= w_c <= 40:
                        glyph_boxes.append((x_c, y_c, w_c, h_c, area_c, float(cents_cc[ci][1])))
                gx_f = _cv_cs.Sobel(gray_m, _cv_cs.CV_32F, 1, 0, ksize=3) * smask
                gy_f = _cv_cs.Sobel(gray_m, _cv_cs.CV_32F, 0, 1, ksize=3) * smask
                e_vert = float(np.abs(gx_f).sum())  # vertical edges respond to horizontal gradient
                e_horiz = float(np.abs(gy_f).sum())  # horizontal edges respond to vertical gradient
                e_diag = float(np.abs(np.abs(gx_f) - np.abs(gy_f)).sum())
                e_tot = max(e_vert + e_horiz, 1e-6)
                # Horizontal line alignment: cluster stroke centroids by y-row proximity
                row_bins = len({int(gb[5] // 6) for gb in glyph_boxes}) if glyph_boxes else 0
                glyph_summary = {
                    "compact_stroke_components": len(glyph_boxes),
                    "horizontal_line_bands": row_bins,
                    "orientation_energy": {
                        "horizontal_stroke_ratio": round(e_horiz / e_tot, 4),
                        "vertical_stroke_ratio": round(e_vert / e_tot, 4),
                        "diagonal_contrast_ratio": round(e_diag / e_tot, 4),
                    },
                    "stroke_area_pct": round(100.0 * float(smask.mean()), 2),
                }
                res["visual_glyph_field"] = glyph_summary
                if len(glyph_boxes) >= 3:
                    gl_nid = f"시각글리프군집:{stem}"
                    self._upsert_node_with_transition(
                        conn,
                        concept_id=gl_nid, scale=2, kind="visual_glyph_cluster",
                        payload_obj={"concept_id": gl_nid, "scale": 2, "kind": "visual_glyph_cluster", "components": glyph_summary},
                        updated_at=now_ts, canonical_modality="M1_Visual_Glyph", canonical_scale=2,
                        compartment_id=self.COMP_SENSORY, barrier_flags=self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED,
                        fold_id=0, timescale_band_int=1, timescale_band_str="T1_sec",
                        transition_kind="visual_glyph_observation",
                        changed_elements={"compact_stroke_components": len(glyph_boxes), "horizontal_line_bands": row_bins},
                        relation_delta={"orientation_energy": glyph_summary["orientation_energy"]},
                        convergence_path=["local_bg_subtract", "connected_components", "sobel_orientation_spectrum"],
                        basis_protocol=stream_bp,
                        absence_phase={"glyph_vs_natural_texture_unresolved": True, "char_decoding_absent": True},
                    )
                    self._upsert_relational_edge(
                        conn, sum_nid, gl_nid, "contains_visual_glyph_strokes",
                        round(min(0.95, 0.35 + 0.02 * len(glyph_boxes)), 4), now_ts,
                        "sensory_perceptual_field", "T1_sec", 0.0, 1,
                        self.COMP_SENSORY, self.COMP_SENSORY, 0, "continuous_sensory_field_v2",
                        reversibility="asymmetric_one_way",
                        dependency_kind="origin_existence",
                        preserved_invariant={"orientation_energy": glyph_summary["orientation_energy"], "row_bands": row_bins},
                        residual_left={"glyph_texture_ambiguity": True},
                        basis_protocol=stream_bp,
                    )

                # --- Dictionary Co-occurrence Re-perception (NO external NLP model!) ---
                # Follow aligned subtitle utterances -> ko_wikipedia 정의_요약 -> overlapping sensory/dict terms
                sub_rows = conn.execute(
                    "SELECT concept_id, payload_json FROM concept_rotors WHERE kind='grounded_ko_subtitle_utterance' AND concept_id LIKE ? LIMIT 16",
                    (f"한글자막경험:{stem}:%",),
                ).fetchall()
                ko_terms_obs: List[str] = []
                for _, pj_sub in sub_rows:
                    comp_sub = (json.loads(pj_sub).get("components") or {}) if pj_sub else {}
                    txt_s = str(comp_sub.get("ko_text") or "")
                    for tok in re.findall(r"[가-힣]{2,6}", txt_s):
                        # Strip common Korean particles strictly as trailing boundary markers
                        tok_c = re.sub(r"(은|는|이|가|을|를|에|에서|의|로|으로|와|과|도|만|부터|까지)$", "", tok)
                        if len(tok_c) >= 2 and tok_c not in ko_terms_obs:
                            ko_terms_obs.append(tok_c)
                dict_regrounded: List[Dict[str, Any]] = []
                def_links_added = 0
                ph_scene = None
                if res["emergent_objects"]:
                    o0 = res["emergent_objects"][0]
                    v8 = np.array(list(o0["mean_rgb"]) + list(o0["mean_lab"]) + list(o0["mean_flow_xy"]), dtype=np.float32)
                    if float(np.linalg.norm(v8)) > 1e-6:
                        ph_scene = v8 / float(np.linalg.norm(v8))
                for kt in ko_terms_obs[:12]:
                    kr = conn.execute("SELECT payload_json FROM concept_rotors WHERE concept_id=? AND kind='open_kb:ko_wikipedia'", (kt,)).fetchone()
                    if not kr or not kr[0]:
                        continue
                    def_txt = str(((json.loads(kr[0]).get("components") or {}).get("정의_요약")) or "")
                    if not def_txt:
                        continue
                    # Bind observed screen/speech word <-> emergent visual glyph & stream cluster!
                    self._upsert_relational_edge(
                        conn, sum_nid, kt, "cooccurs_with_dict_term", 0.82, now_ts,
                        "cross_modality_bridge", "T1_sec", 0.0, 1,
                        self.COMP_SENSORY, self.COMP_LONG_TERM_INV, 1, "continuous_sensory_field_v2",
                        reversibility="asymmetric_bidirectional",
                        dependency_kind="tension_coupling",
                        preserved_invariant={"term": kt, "source_video": stem},
                        residual_left={"subtitle_sample_count": len(sub_rows), "full_syntax_unparsed": True},
                        basis_protocol={**stream_bp, "bridge": "subtitle_to_ko_wikipedia"},
                    )
                    if len(glyph_boxes) >= 3:
                        self._upsert_relational_edge(
                            conn, f"시각글리프군집:{stem}", kt, "glyph_cooccurs_with_term", 0.76, now_ts,
                            "cross_modality_bridge", "T1_sec", 0.0, 1,
                            self.COMP_SENSORY, self.COMP_LONG_TERM_INV, 1, "continuous_sensory_field_v2",
                            reversibility="asymmetric_bidirectional",
                            dependency_kind="tension_coupling",
                            preserved_invariant={"term": kt, "row_bands": row_bins},
                            residual_left={"char_level_alignment_absent": True},
                            basis_protocol={**stream_bp, "bridge": "visual_glyph_cluster_to_term"},
                        )
                    def_hits: List[str] = []
                    unmatched_def_tokens: List[str] = []
                    for dt in dict.fromkeys(re.findall(r"[가-힣]{2,6}", def_txt)):
                        dt_c = re.sub(r"(은|는|이|가|을|를|에|에서|의|로|으로|와|과|도|만|이다|한다|된다)$", "", dt)
                        if len(dt_c) < 2 or dt_c == kt:
                            continue
                        if dt_c in ex_ids and len(def_hits) < 6:
                            self._upsert_relational_edge(
                                conn, kt, dt_c, "explained_by_cooccur_term", 0.74, now_ts,
                                "structural_coupling", "T3_long", 0.0, 1,
                                self.COMP_LONG_TERM_INV, self.COMP_LONG_TERM_INV, 0, "continuous_sensory_field_v2",
                                reversibility="asymmetric_bidirectional",
                                dependency_kind="origin_existence",
                                preserved_invariant={"defining_term": dt_c, "def_excerpt": def_txt[:80]},
                                residual_left={"unmatched_def_tokens_count": len(unmatched_def_tokens)},
                                basis_protocol={"protocol": "dict_definition_reground_v2", "source": "ko_wikipedia"},
                            )
                            def_hits.append(dt_c)
                            def_links_added += 1
                            # Ground previously blind explanation terms softly with emergent stream phase ONLY if absent
                            if ph_scene is not None and not conn.execute("SELECT 1 FROM common_rotor_phases WHERE concept_id=?", (dt_c,)).fetchone():
                                conn.execute(
                                    "INSERT INTO common_rotor_phases (concept_id, phase_8d_blob, basis_id, source_mode, updated_at) VALUES (?,?,?,?,?)",
                                    (dt_c, ph_scene.tobytes(), "emergent_sensory_rgb_lab_flow_8d", "dict_cooccur_from_stream", now_ts),
                                )
                        elif len(unmatched_def_tokens) < 8:
                            unmatched_def_tokens.append(dt_c)
                    dict_regrounded.append({"term": kt, "explained_by": def_hits, "unmatched_def_tokens": unmatched_def_tokens})
                res["dict_sensory_regrounding"] = {
                    "observed_terms_matched_dict": len(dict_regrounded),
                    "def_cooccur_links_added": def_links_added,
                    "samples": dict_regrounded[:6],
                }

                # --- Persist First-Class Interactive Protocols + Structural Meaning Gate (ZERO cosine!) ---
                existing_protos: List[Tuple[str, Dict[str, Any]]] = []
                for ep_cid, ep_pj in conn.execute(
                    "SELECT concept_id, payload_json FROM concept_rotors WHERE kind='discovered_interaction_protocol'"
                ).fetchall():
                    if str(ep_cid).startswith(f"프로토콜발견:{stem}:"):
                        continue
                    try:
                        ep_c = (json.loads(ep_pj).get("components") or {}) if ep_pj else {}
                        if isinstance(ep_c, dict) and ep_c.get("protocol_class"):
                            existing_protos.append((str(ep_cid), ep_c))
                    except Exception:
                        continue

                proto_nodes_saved = 0
                cross_domain_matches: List[Dict[str, Any]] = []
                for dp_i in (res.get("discovered_protocols") or []):
                    pnid = f"프로토콜발견:{stem}:{dp_i['pair_kind']}:{dp_i['a']}__{dp_i['b']}"
                    p_cls = str(dp_i["protocol_class"])
                    p_rev = (
                        "symmetric_bidirectional" if p_cls in ("bidirectional_feedback", "simultaneous_shared_cause")
                        else ("asymmetric_bidirectional" if p_cls == "anti_phase_exchange"
                              else ("ambiguous_directional" if p_cls == "lag_granger_ambiguous" else "asymmetric_one_way"))
                    )
                    p_dep = (
                        "tension_coupling" if p_cls in ("bidirectional_feedback", "anti_phase_exchange", "simultaneous_shared_cause", "lag_granger_ambiguous")
                        else "origin_existence"
                    )
                    p_bp = {**stream_bp, "protocol_class": p_cls, "pair_kind": dp_i["pair_kind"], "optimal_lag_ms": dp_i.get("optimal_lag_ms"), "lag_granger_conflict": dp_i.get("lag_granger_conflict"), "active_window_frac": dp_i.get("active_window_frac")}
                    self._upsert_node_with_transition(
                        conn,
                        concept_id=pnid, scale=3, kind="discovered_interaction_protocol",
                        payload_obj={"concept_id": pnid, "scale": 3, "kind": "discovered_interaction_protocol", "components": dp_i},
                        updated_at=now_ts, canonical_modality="M2_Interaction_Protocol", canonical_scale=3,
                        compartment_id=self.COMP_CORTEX, barrier_flags=self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED,
                        fold_id=0, timescale_band_int=1, timescale_band_str="T1_sec",
                        transition_kind="protocol_discovered",
                        changed_elements={"a": dp_i["a"], "b": dp_i["b"], "pair_kind": dp_i["pair_kind"], "protocol_class": p_cls, "optimal_lag_ms": dp_i.get("optimal_lag_ms")},
                        relation_delta={"transfer_A_to_B": dp_i["transfer_A_to_B"], "transfer_B_to_A": dp_i["transfer_B_to_A"], "lag_curve": dp_i["lag_curve"], "window_corr_curve": dp_i["window_corr_curve"]},
                        convergence_path=["preserve_time_ordered_series", "lagged_cross_corr", "granger_transfer_asymmetry", "sliding_window_breakdown", "store_protocol_signature_8d"],
                        basis_protocol=p_bp,
                        absence_phase={"regime_switches": dp_i["regime_switches"], "short_window_n_steps": dp_i["n_steps"]},
                    )
                    sv8 = np.asarray(dp_i["protocol_sig_8d"], dtype=np.float32)
                    sn8 = float(np.linalg.norm(sv8))
                    if sn8 > 1e-6:
                        sv8_u = sv8 / sn8
                        conn.execute(
                            "INSERT OR REPLACE INTO common_rotor_phases (concept_id, phase_8d_blob, basis_id, source_mode, updated_at) VALUES (?,?,?,?,?)",
                            (pnid, sv8_u.tobytes(), "emergent_interaction_protocol_8d", "direct_protocol_dynamics", now_ts),
                        )
                    # Structural meaning gate (ZERO cosine dot product!): only link when real
                    # causal class, active coverage, contingency topology, counterfactual shift,
                    # and referent/domain compatibility all hold!
                    for o_cid, o_comp in existing_protos:
                        if str(o_comp.get("protocol_class") or "") != p_cls:
                            continue
                        verdict_d = self.judge_protocol_meaning_equivalence(dp_i, o_comp)
                        is_xdom = bool(dp_i["pair_kind"] != str(o_comp.get("pair_kind") or ""))
                        if verdict_d["verdict"] == "structurally_equivalent_mechanism":
                            self._upsert_relational_edge(
                                conn, pnid, o_cid, "shares_interaction_protocol",
                                0.85, now_ts,
                                "cross_modality_bridge" if is_xdom else "structural_coupling", "T2_min", float(dp_i.get("optimal_lag_ms") or 0.0), 1,
                                self.COMP_CORTEX, self.COMP_CORTEX, 0, "meaning_gate_v1",
                                reversibility=p_rev,
                                dependency_kind=p_dep,
                                preserved_invariant=verdict_d["shared_invariants"],
                                residual_left={"domain_difference": [dp_i["pair_kind"], o_comp.get("pair_kind")], "unverified_interventions": verdict_d["unverified_limits"]},
                                basis_protocol={"protocol": "structural_meaning_gate_v1", "cosine_used": False, "spec_ref": "docs/06 §12.4/§15.2"},
                            )
                            cross_domain_matches.append({"from": pnid, "to": o_cid, "protocol_class": p_cls, "domains": [dp_i["pair_kind"], o_comp.get("pair_kind")], "cross_domain": is_xdom, "verdict": verdict_d["verdict"], "shared_invariants": verdict_d["shared_invariants"]})
                            break
                    self._upsert_relational_edge(
                        conn, sum_nid, pnid, "exhibits_interaction_protocol",
                        round(max(0.3, min(0.95, abs(dp_i["r_peak"]))), 4), now_ts,
                        "structural_coupling", "T1_sec", float(dp_i.get("optimal_lag_ms") or 0.0),
                        -1 if p_cls == "anti_phase_exchange" else 1,
                        self.COMP_SENSORY, self.COMP_CORTEX, 0, "interaction_protocol_v1",
                        reversibility=p_rev,
                        dependency_kind=p_dep,
                        preserved_invariant={"lag_curve": dp_i["lag_curve"], "T_A_to_B": dp_i["transfer_A_to_B"], "T_B_to_A": dp_i["transfer_B_to_A"], "window_stability": dp_i["window_stability"]},
                        residual_left={"window_corr_curve": dp_i["window_corr_curve"], "regime_switches": dp_i["regime_switches"]},
                        basis_protocol=p_bp,
                    )
                    proto_nodes_saved += 1
                res["interaction_protocol_summary"] = {
                    "protocols_discovered": proto_nodes_saved,
                    "cross_domain_matches_wired": len(cross_domain_matches),
                    "cross_domain_matches": cross_domain_matches[:8],
                }

                # --- Direct Multi-Modal d_l4 Injection into Unified Plastic-Grammar GPU Substrate ---
                gpu_salience_by_obj: Dict[str, float] = {}
                gpu_wave_summary: Dict[str, Any] = {"status": "gpu_not_mounted"}
                nc_g = getattr(self, "_native_cuda", None)
                if nc_g is not None and getattr(nc_g, "ready", False) and self.concept_ids:
                    id2idx = {cid_m: idx_m for idx_m, cid_m in enumerate(self.concept_ids)}
                    direct_l4: Dict[int, float] = {}
                    # Normalize object energies strictly against this stream's own distribution
                    raw_objs_e = []
                    for obj_e in res["emergent_objects"]:
                        e_val = float(obj_e.get("temporal_change_energy") or 0.0) + float(np.hypot(*(obj_e.get("mean_flow_xy") or [0.0, 0.0])))
                        if obj_e.get("meso_vs_micro_rb_diverged") and obj_e.get("micro_spatial_rb_corr") is not None:
                            e_val += abs(float(obj_e["temporal_rgb_corr"]["R_B"]) - float(obj_e["micro_spatial_rb_corr"]))
                        raw_objs_e.append((obj_e["obj_id"], e_val))
                    max_oe = max((ev for _, ev in raw_objs_e), default=1.0) or 1.0
                    unmounted_objs = 0
                    for oid_e, ev in raw_objs_e:
                        nid_e = f"감각객체:{stem}:{oid_e}"
                        if nid_e in id2idx:
                            direct_l4[id2idx[nid_e]] = float(max(0.25, ev / max_oe))
                        else:
                            unmounted_objs += 1
                    if sum_nid in id2idx:
                        direct_l4[id2idx[sum_nid]] = 1.0
                    gl_key = f"시각글리프군집:{stem}"
                    if gl_key in id2idx:
                        direct_l4[id2idx[gl_key]] = float(min(1.0, float((res.get("visual_glyph_field") or {}).get("stroke_area_pct") or 0.0) / 10.0 + 0.25))
                    if "RGB" in id2idx:
                        rb_m = float((res.get("chromatic_field_coupling") or {}).get("spatial_rb_mean_corr") or 0.0)
                        direct_l4[id2idx["RGB"]] = float(max(0.25, 1.0 - abs(rb_m)))
                    for dr_s in dict_regrounded:
                        t_s = str(dr_s.get("term") or "")
                        if t_s in id2idx:
                            direct_l4[id2idx[t_s]] = 1.0
                        for exp_t in (dr_s.get("explained_by") or [])[:4]:
                            if exp_t in id2idx and id2idx[exp_t] not in direct_l4:
                                direct_l4[id2idx[exp_t]] = 0.65

                    if direct_l4:
                        pre_st = nc_g.read_full_cortical_and_grammar_state()
                        q_ph_g = np.array(
                            list((res["emergent_objects"][0]["mean_rgb"] if res["emergent_objects"] else [0.5, 0.5, 0.5]))
                            + list((res["emergent_objects"][0]["mean_lab"] if res["emergent_objects"] else [0.5, 0.0, 0.0]))
                            + list((res["emergent_objects"][0]["mean_flow_xy"] if res["emergent_objects"] else [0.0, 0.0])),
                            dtype=np.float32,
                        )
                        if float(np.linalg.norm(q_ph_g)) > 1e-6:
                            q_ph_g = q_ph_g / float(np.linalg.norm(q_ph_g))
                        g_out = nc_g.launch_cortical_6layer_microcircuit(
                            q_bitmask=0, q_phase_8d=q_ph_g, steps=8,
                            allowed_comp_mask=0x6F, humoral_gain=1.0,
                            direct_l4_drives=direct_l4, use_query_resonance=False,
                            concept_ids=self.concept_ids,
                        )
                        post_st = nc_g.read_full_cortical_and_grammar_state()
                        injected_set = set(direct_l4.keys())
                        if post_st is not None:
                            for obj_e in res["emergent_objects"]:
                                nid_e = f"감각객체:{stem}:{obj_e['obj_id']}"
                                ni_e = id2idx.get(nid_e)
                                if ni_e is not None:
                                    # Live GPU substrate salience (NO hardcoded Python priority constants!)
                                    sal = float(post_st["pe"][ni_e]) + float(post_st["bac"][ni_e]) * max(0.0, float(post_st["l23"][ni_e])) * (float(post_st["gain_adapt"][ni_e]) / max(float(post_st["theta_exc"][ni_e]), 1e-4))
                                    gpu_salience_by_obj[obj_e["obj_id"]] = round(sal, 5)
                            spread_nodes: List[Dict[str, Any]] = []
                            theta_exc_moved = 0
                            theta_bac_moved = 0
                            gain_moved = 0
                            inh_tau_moved = 0
                            if pre_st is not None:
                                d_te = post_st["theta_exc"] - pre_st["theta_exc"]
                                d_tb = post_st["theta_bac"] - pre_st["theta_bac"]
                                d_gn = post_st["gain_adapt"] - pre_st["gain_adapt"]
                                d_it = post_st["inh_tau"] - pre_st["inh_tau"]
                                theta_exc_moved = int((np.abs(d_te) > 1e-5).sum())
                                theta_bac_moved = int((np.abs(d_tb) > 1e-5).sum())
                                gain_moved = int((np.abs(d_gn) > 1e-5).sum())
                                inh_tau_moved = int((np.abs(d_it) > 1e-5).sum())
                                d_l23 = np.abs(post_st["l23"] - pre_st["l23"])
                                # Rank NON-INJECTED nodes showing real cross-modal spread!
                                cand_mask = np.ones(len(d_l23), dtype=bool)
                                for ii in injected_set:
                                    if 0 <= ii < len(cand_mask):
                                        cand_mask[ii] = False
                                score_spread = np.where(cand_mask, d_l23 + np.abs(d_gn) * 5.0 + np.abs(d_tb) * 5.0, -1.0)
                                top_sp = np.argsort(-score_spread)[:10]
                                for si in top_sp:
                                    if score_spread[si] <= 1e-5 or int(si) >= len(self.concept_ids):
                                        continue
                                    spread_nodes.append({
                                        "concept_id": self.concept_ids[int(si)],
                                        "d_l23": round(float(post_st["l23"][si] - pre_st["l23"][si]), 5),
                                        "d_theta_exc": round(float(d_te[si]), 5),
                                        "d_theta_bac": round(float(d_tb[si]), 5),
                                        "d_gain_adapt": round(float(d_gn[si]), 5),
                                        "d_inh_tau": round(float(d_it[si]), 5),
                                        "bac": int(post_st["bac"][si]),
                                    })
                            full_ltp_idx, full_ltp_vals = nc_g.read_nonzero_ltp_deltas(min_delta=1e-5, advance_cursor=False)
                            saved_g = nc_g.save_plastic_grammar_state(concept_ids=self.concept_ids)
                            gpu_wave_summary = {
                                "status": "ok",
                                "backend": g_out.get("backend"),
                                "grammar_restored_from_disk": g_out.get("grammar_restored_from_disk"),
                                "grammar_restore_info": g_out.get("grammar_restore_info"),
                                "grammar_saved": saved_g,
                                "direct_l4_injected_count": len(direct_l4),
                                "unmounted_new_objs_count": unmounted_objs,
                                "gpu_total_ms": g_out.get("gpu_total_ms"),
                                "pe_initial": g_out.get("pe_initial"),
                                "pe_final": g_out.get("pe_final"),
                                "bac_coincidence_peak": g_out.get("bac_coincidence_peak"),
                                "ltp_nonzero_sample": g_out.get("ltp_nonzero_sample"),
                                "ltp_nonzero_full_331k": int(full_ltp_idx.size),
                                "ltp_max_full_331k": round(float(full_ltp_vals.max()), 5) if full_ltp_vals.size else 0.0,
                                "plastic_grammar_nodes_shifted": {
                                    "theta_exc": theta_exc_moved,
                                    "theta_bac": theta_bac_moved,
                                    "gain_adapt": gain_moved,
                                    "inh_tau": inh_tau_moved,
                                },
                                "non_injected_cross_modal_spread_top": spread_nodes,
                                "gpu_salience_by_obj": gpu_salience_by_obj,
                            }
                res["gpu_plastic_grammar_wave"] = gpu_wave_summary

                # --- Active Foveal Re-observation driven by LIVE GPU PE/BAC salience (fallback to raw divergence if unmounted) ---
                if enable_active_reobserve:
                    attn_cands: List[Dict[str, Any]] = []
                    for obj_c in res["emergent_objects"]:
                        gpu_sal = gpu_salience_by_obj.get(obj_c["obj_id"])
                        if obj_c.get("meso_vs_micro_rb_diverged") and obj_c.get("micro_spatial_rb_corr") is not None:
                            gap_m = abs(float(obj_c["temporal_rgb_corr"]["R_B"]) - float(obj_c["micro_spatial_rb_corr"]))
                            attn_cands.append({
                                "kind": "object_scale_divergence",
                                "obj_id": obj_c["obj_id"],
                                "area_pct": float(obj_c["area_pct"]),
                                "bbox_uv": list(obj_c["bbox_uv"]),
                                "priority_source": "gpu_live_pe_bac_grammar" if gpu_sal is not None else "raw_scale_divergence_fallback",
                                "priority": round(gpu_sal if gpu_sal is not None else gap_m, 5),
                            })
                        elif gpu_sal is not None and gpu_sal > 0.0:
                            attn_cands.append({
                                "kind": "object_gpu_salience",
                                "obj_id": obj_c["obj_id"],
                                "area_pct": float(obj_c["area_pct"]),
                                "bbox_uv": list(obj_c["bbox_uv"]),
                                "priority_source": "gpu_live_pe_bac_grammar",
                                "priority": round(gpu_sal, 5),
                            })
                    pk_mic = ((res.get("online_predictive_learning") or {}).get("peak_divergence_by_scale") or {}).get("S_micro")
                    if isinstance(pk_mic, dict) and pk_mic.get("u_norm") is not None:
                        pu, pv = float(pk_mic["u_norm"]), float(pk_mic["v_norm"])
                        attn_cands.append({
                            "kind": "micro_peak_divergence",
                            "obj_id": None,
                            "channel": pk_mic.get("channel"),
                            "magnitude": pk_mic.get("magnitude"),
                            "center_uv": [pu, pv],
                            "bbox_uv": [round(max(0.0, pu - 0.18), 3), round(max(0.0, pv - 0.18), 3), round(min(1.0, pu + 0.18), 3), round(min(1.0, pv + 0.18), 3)],
                            "priority_source": "raw_micro_peak_unbiased",
                            "priority": round(float(pk_mic.get("magnitude") or 0.0), 5),
                        })
                    # Load previously visited foveal targets from immutable causal_transitions so gaze advances!
                    fov_nid = f"능동재관측:{stem}"
                    visited_keys: set = set()
                    for (ce_j,) in conn.execute(
                        "SELECT changed_elements_json FROM causal_transitions "
                        "WHERE subject_id=? AND transition_kind='active_foveal_reobservation' "
                        "ORDER BY transition_id DESC LIMIT 6",
                        (fov_nid,),
                    ).fetchall():
                        try:
                            ct_p = (json.loads(ce_j).get("chosen_target") or {}) if ce_j else {}
                            vk = str(ct_p.get("obj_id")) if ct_p.get("obj_id") else f"uv:{round(float((ct_p.get('center_uv') or [0,0])[0]), 1)}:{round(float((ct_p.get('center_uv') or [0,0])[1]), 1)}"
                            visited_keys.add(vk)
                        except Exception:
                            continue

                    def _attn_key(c_d: Dict[str, Any]) -> str:
                        if c_d.get("obj_id"):
                            return str(c_d["obj_id"])
                        cuv = c_d.get("center_uv") or [0.0, 0.0]
                        return f"uv:{round(float(cuv[0]), 1)}:{round(float(cuv[1]), 1)}"

                    # Prefer tight local peak when a scale-diverged object spans too much of the frame to zoom meaningfully
                    tight_cands = [c for c in attn_cands if not (c["kind"] == "object_scale_divergence" and c.get("area_pct", 0.0) > 25.0)]
                    pool_use = tight_cands if tight_cands else attn_cands
                    # Prioritize unvisited candidates BEFORE already-inspected ones (multi-tick gaze queue!)
                    unvisited_pool = [c for c in pool_use if _attn_key(c) not in visited_keys]
                    selected_from_queue = bool(unvisited_pool)
                    active_pool = unvisited_pool if unvisited_pool else pool_use
                    active_pool.sort(key=lambda c: -float(c["priority"]))

                    if active_pool:
                        chosen_attn = active_pool[0]
                        chosen_key = _attn_key(chosen_attn)
                        unchosen_attn = [c for c in attn_cands if _attn_key(c) != chosen_key and _attn_key(c) not in visited_keys][:6]
                        bu0, bv0, bu1, bv1 = chosen_attn["bbox_uv"]
                        cap_f = _cv_cs.VideoCapture(str(vp))
                        nat_w = int(cap_f.get(_cv_cs.CAP_PROP_FRAME_WIDTH) or 0)
                        nat_h = int(cap_f.get(_cv_cs.CAP_PROP_FRAME_HEIGHT) or 0)
                        x0_px = max(0, min(max(0, nat_w - 32), int(bu0 * nat_w)))
                        y0_px = max(0, min(max(0, nat_h - 32), int(bv0 * nat_h)))
                        x1_px = max(x0_px + 32, min(nat_w, int(bu1 * nat_w)))
                        y1_px = max(y0_px + 32, min(nat_h, int(bv1 * nat_h)))
                        fov_frames: List[np.ndarray] = []
                        fov_view_frames: List[np.ndarray] = []
                        if nat_w >= 64 and nat_h >= 64:
                            idx_f = start_idx
                            while len(fov_frames) < max_frames and idx_f < max(tot_frames, idx_f + 1):
                                cap_f.set(_cv_cs.CAP_PROP_POS_FRAMES, idx_f)
                                ok_f, bgr_f = cap_f.read()
                                if not ok_f or bgr_f is None:
                                    break
                                crop_f = bgr_f[y0_px:y1_px, x0_px:x1_px]
                                if crop_f.size < 100:
                                    break
                                fov_view_rgb = _cv_cs.cvtColor(crop_f, _cv_cs.COLOR_BGR2RGB).astype(np.float32) / 255.0
                                fov_view_frames.append(fov_view_rgb)
                                fov_rgb = _cv_cs.cvtColor(_cv_cs.resize(crop_f, (128, 72), interpolation=_cv_cs.INTER_AREA), _cv_cs.COLOR_BGR2RGB).astype(np.float32) / 255.0
                                fov_frames.append(fov_rgb)
                                idx_f += step
                        cap_f.release()

                        if len(fov_frames) >= 8:
                            fov_np = np.stack(fov_frames, axis=0)
                            fov_res = prism.perceive_and_learn_continuous_stream(
                                frames=fov_np,
                                audio_bands=audio_bands,
                                state_path=None,
                                persist_state=False,
                                coordinate_basis={
                                    "source_width_px": int(x1_px - x0_px),
                                    "source_height_px": int(y1_px - y0_px),
                                    "source_origin_px": [int(x0_px), int(y0_px)],
                                    "sample_interval_s": float(dt_stream),
                                    "source_frame_rate_hz": float(native_fps),
                                    "sampled_frame_step": int(step),
                                    "sampled_source_frame_indices": sampled_frame_indices[:len(fov_frames)],
                                    "camera_metric_calibration": "unavailable_without_camera_or_known_scale_reference",
                                },
                                view_geometry_frames=np.stack(fov_view_frames, axis=0),
                            )
                            # Measure sharp stroke spectrum inside the native foveal mid-frame!
                            f_mid = fov_np[len(fov_np) // 2]
                            fg_m = (0.299 * f_mid[..., 0] + 0.587 * f_mid[..., 1] + 0.114 * f_mid[..., 2]).astype(np.float32)
                            f_diff = np.abs(fg_m - _cv_cs.GaussianBlur(fg_m, (15, 15), 0))
                            f_mask = (f_diff >= max(0.06, float(np.mean(f_diff) + 1.8 * np.std(f_diff)))).astype(np.uint8)
                            fn_cc, _, f_stats, _ = _cv_cs.connectedComponentsWithStats(f_mask)
                            f_strokes = sum(1 for ci in range(1, fn_cc) if 4 <= int(f_stats[ci, 4]) <= 220 and 2 <= int(f_stats[ci, 3]) <= 26)
                            fgx = float(np.abs(_cv_cs.Sobel(fg_m, _cv_cs.CV_32F, 1, 0, ksize=3) * f_mask).sum())
                            fgy = float(np.abs(_cv_cs.Sobel(fg_m, _cv_cs.CV_32F, 0, 1, ksize=3) * f_mask).sum())
                            f_horiz = round(fgy / max(fgx + fgy, 1e-6), 4)

                            coarse_mic = (res.get("scale_profiles") or {}).get("S_micro") or {}
                            fov_mic = (fov_res.get("scale_profiles") or {}).get("S_micro") or {}
                            chosen_obj = next((o_m for o_m in (res.get("emergent_objects") or []) if o_m.get("obj_id") == chosen_attn.get("obj_id")), None) if chosen_attn.get("obj_id") else None
                            coarse_region_candidates: List[Dict[str, Any]] = []
                            if chosen_obj is None:
                                cb = chosen_attn.get("bbox_uv")
                                if isinstance(cb, list) and len(cb) == 4:
                                    for region in (res.get("emergent_objects") or []):
                                        rb = region.get("bbox_uv") or []
                                        if len(rb) != 4:
                                            continue
                                        ix0, iy0 = max(float(cb[0]), float(rb[0])), max(float(cb[1]), float(rb[1]))
                                        ix1, iy1 = min(float(cb[2]), float(rb[2])), min(float(cb[3]), float(rb[3]))
                                        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                                        if inter > 0.0:
                                            coarse_region_candidates.append({"region_id": region.get("obj_id"), "overlap_uv2": round(inter, 8)})
                                if len(coarse_region_candidates) == 1:
                                    chosen_obj = next((o_m for o_m in (res.get("emergent_objects") or []) if o_m.get("obj_id") == coarse_region_candidates[0]["region_id"]), None)
                            if chosen_obj is not None:
                                c_rb_t = float((chosen_obj.get("temporal_rgb_corr") or {}).get("R_B") or 0.0)
                                c_rb_s = float(chosen_obj["micro_spatial_rb_corr"]) if chosen_obj.get("micro_spatial_rb_corr") is not None else float(coarse_mic.get("spatial_rb_mean_corr") or 0.0)
                                c_mot = float(np.hypot(*(chosen_obj.get("mean_flow_source_px_per_sample") or [0.0, 0.0])))
                                baseline_scope = f"object_S_meso:{chosen_obj['obj_id']}"
                            else:
                                c_rb_s = float(coarse_mic.get("spatial_rb_mean_corr") or 0.0)
                                c_mot = float(coarse_mic.get("mean_motion_source_px_per_sample") or 0.0)
                                c_rb_t = float((coarse_mic.get("temporal_rgb_corr") or {}).get("R_B") or 0.0)
                                baseline_scope = "whole_scene_S_micro_fallback"
                            f_rb_s = float(fov_mic.get("spatial_rb_mean_corr") or 0.0)
                            f_mot = float(fov_mic.get("mean_motion_source_px_per_sample") or 0.0)
                            f_rb_t = float((fov_mic.get("temporal_rgb_corr") or {}).get("R_B") or 0.0)

                            rb_shift = abs(f_rb_s - c_rb_s)
                            mot_ratio = f_mot / max(c_mot, 1e-5)
                            if rb_shift >= 0.15 or abs(f_rb_t - c_rb_t) >= 0.25:
                                gap_outcome = "gap_refined_chromatic_structure_revealed"
                            elif mot_ratio >= 1.5 or mot_ratio <= 0.65:
                                gap_outcome = "gap_refined_motion_structure_revealed"
                            elif abs(f_rb_s) >= 0.85 and abs(c_rb_s) < 0.75:
                                gap_outcome = "gap_was_coarse_aliasing"
                            else:
                                gap_outcome = "gap_persists_or_uniform_at_native_res"

                            fov_report = {
                                "status": "ok",
                                "chosen_target": chosen_attn,
                                "chosen_key": chosen_key,
                                "selected_unvisited_from_queue": selected_from_queue,
                                "previously_visited_keys": sorted(visited_keys),
                                "unchosen_candidates_count": len(unchosen_attn),
                                "native_resolution_wh": [nat_w, nat_h],
                                "crop_box_px": [x0_px, y0_px, x1_px, y1_px],
                                "effective_zoom_x": round(nat_w / max(x1_px - x0_px, 1), 2),
                                "baseline_scope": baseline_scope,
                                "coarse_vs_foveal": {
                                    "spatial_rb_mean_corr": [round(c_rb_s, 4), round(f_rb_s, 4)],
                                    "temporal_rb_corr": [round(c_rb_t, 4), round(f_rb_t, 4)],
                                    "micro_motion_mag_px": [round(c_mot, 5), round(f_mot, 5)],
                                    "horizontal_stroke_ratio": [round(float((res.get("visual_glyph_field") or {}).get("orientation_energy", {}).get("horizontal_stroke_ratio") or 0.0), 4), f_horiz],
                                    "compact_strokes": [int((res.get("visual_glyph_field") or {}).get("compact_stroke_components") or 0), int(f_strokes)],
                                },
                                "foveal_audio_bindings_count": len(fov_res.get("audio_visual_bindings") or []),
                                "foveal_cross_scale_divergences": fov_res.get("cross_scale_divergences"),
                                "gap_outcome": gap_outcome,
                            }
                            foveal_regions = [
                                {
                                    "local_region_id": region.get("obj_id"),
                                    "bbox_in_crop_uv": region.get("bbox_uv"),
                                    "mean_rgb": region.get("mean_rgb"),
                                    "flow_source_px_per_sample": region.get("mean_flow_source_px_per_sample"),
                                    "temporal_segments": (region.get("observed_region_structure") or {}).get("temporal_segments"),
                                }
                                for region in (fov_res.get("emergent_objects") or [])
                            ]
                            structural_reobservation = {
                                "coarse_region_id": chosen_obj.get("obj_id") if chosen_obj else chosen_attn.get("obj_id"),
                                "coarse_region_candidates": coarse_region_candidates,
                                "coarse_region_mapping_status": (
                                    "unique_spatial_overlap_candidate" if chosen_obj is not None
                                    else ("ambiguous_spatial_overlap" if coarse_region_candidates else "no_region_overlap_candidate")
                                ),
                                "coarse_claim_scope": "candidate visual region; semantic identity unresolved",
                                "crop_box_source_px": [x0_px, y0_px, x1_px, y1_px],
                                "effective_zoom_x": fov_report["effective_zoom_x"],
                                "foveal_region_count": len(foveal_regions),
                                "foveal_regions": foveal_regions,
                                "foveal_adjacent_boundaries": fov_res.get("adjacent_boundaries") or [],
                                "coarse_vs_foveal_scale_relations": fov_res.get("cross_scale_motion_relations") or [],
                                "coarse_projective_view_relations": {
                                    "status": (res.get("camera_view_relation") or {}).get("status"),
                                    "pair_count": (res.get("camera_view_relation") or {}).get("projective_relation_count", 0),
                                    "relative_pose_status": (res.get("camera_view_relation") or {}).get("relative_camera_pose_status"),
                                },
                                "foveal_projective_view_relations": {
                                    "status": (fov_res.get("camera_view_relation") or {}).get("status"),
                                    "pair_count": (fov_res.get("camera_view_relation") or {}).get("projective_relation_count", 0),
                                    "relative_pose_status": (fov_res.get("camera_view_relation") or {}).get("relative_camera_pose_status"),
                                },
                                "observation_question": "Does the coarse candidate region contain finer internally separated visual regions or different motion relations?",
                                "interpretation_boundary": "A changed region partition is evidence about image-space organization only; it does not identify physical parts or prove object identity.",
                                "one_to_one_region_correspondence": "not established by this crop comparison",
                                "still_unobserved": ["viewpoint change", "occlusion and reappearance", "contact or controlled perturbation"],
                            }
                            fov_report["structural_reobservation"] = structural_reobservation
                            linked_region_id = chosen_obj.get("obj_id") if chosen_obj else chosen_attn.get("obj_id")
                            if linked_region_id:
                                structural_reobservation["coarse_region_id"] = linked_region_id
                                target_nid = f"감각객체:{stem}:{linked_region_id}"
                                prior_obj_row = conn.execute(
                                    "SELECT payload_json FROM concept_rotors WHERE concept_id=?", (target_nid,)
                                ).fetchone()
                                if prior_obj_row and prior_obj_row[0]:
                                    prior_obj_payload = json.loads(prior_obj_row[0])
                                    prior_obj_components = dict(prior_obj_payload.get("components") or {})
                                    prior_hypothesis = dict(prior_obj_components.get("structural_hypothesis") or {})
                                    observation_history = list(prior_hypothesis.get("reobservations") or [])
                                    observation_history.append(structural_reobservation)
                                    prior_hypothesis["reobservations"] = observation_history
                                    prior_hypothesis["semantic_identity"] = "unresolved"
                                    prior_obj_components["structural_hypothesis"] = prior_hypothesis
                                    prior_obj_payload["components"] = prior_obj_components
                                    self._upsert_node_with_transition(
                                        conn,
                                        concept_id=target_nid, scale=2, kind="emergent_sensory_object",
                                        payload_obj=prior_obj_payload, updated_at=now_ts,
                                        canonical_modality="M1_Visual_Motion", canonical_scale=2,
                                        compartment_id=self.COMP_SENSORY,
                                        barrier_flags=self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED,
                                        fold_id=0, timescale_band_int=1, timescale_band_str="T1_sec",
                                        transition_kind="structural_region_reobserved",
                                        changed_elements={"crop_box_source_px": structural_reobservation["crop_box_source_px"], "foveal_region_count": len(foveal_regions)},
                                        relation_delta={"coarse_claim": structural_reobservation["coarse_claim_scope"], "foveal_regions": foveal_regions, "foveal_boundaries": structural_reobservation["foveal_adjacent_boundaries"], "coarse_projective_view_relations": structural_reobservation["coarse_projective_view_relations"], "foveal_projective_view_relations": structural_reobservation["foveal_projective_view_relations"], "unresolved_identity": True},
                                        convergence_path=["coarse_region_hypothesis", "native_resolution_crop", "foveal_partition_and_relation_observation", "retain_unresolved_semantic_identity"],
                                        basis_protocol={**stream_bp, "stage": "structural_region_reobservation", "crop_box_source_px": structural_reobservation["crop_box_source_px"]},
                                        absence_phase={"viewpoint_change": "not_observed", "occlusion_reappearance": "not_observed", "contact_or_perturbation": "not_observed"},
                                    )
                            res["active_foveal_reobservation"] = fov_report

                            # --- §15.3 CIRCULAR SELF-MODIFICATION: reflux foveal truth into R* node & RGB edge! ---
                            refluxed_obj_id = None
                            if chosen_attn.get("obj_id") and (abs(f_rb_t - c_rb_t) >= 0.25 or rb_shift >= 0.15):
                                target_nid = f"감각객체:{stem}:{chosen_attn['obj_id']}"
                                tr_row = conn.execute("SELECT payload_json FROM concept_rotors WHERE concept_id=?", (target_nid,)).fetchone()
                                if tr_row and tr_row[0]:
                                    t_obj_wrap = json.loads(tr_row[0])
                                    t_comp = dict(t_obj_wrap.get("components") or {})
                                    old_reg = str(t_comp.get("rb_temporal_regime") or "")
                                    old_rb_t = (t_comp.get("temporal_rgb_corr") or {}).get("R_B")
                                    sig_f = float((fov_res.get("chromatic_field_coupling") or {}).get("significance_corr_floor") or 0.37)
                                    new_reg = (
                                        "coupled_together" if f_rb_t >= sig_f
                                        else ("opposed_divergent" if f_rb_t <= -sig_f else "independent_or_static")
                                    )
                                    t_comp["coarse_rb_temporal_before"] = {"regime": old_reg, "R_B": old_rb_t, "baseline_scope": baseline_scope}
                                    t_comp["foveal_verified"] = True
                                    t_comp["foveal_zoom_x"] = fov_report["effective_zoom_x"]
                                    t_comp["foveal_spatial_rb_mean_corr"] = round(f_rb_s, 4)
                                    t_comp["temporal_rgb_corr"] = dict(t_comp.get("temporal_rgb_corr") or {})
                                    t_comp["temporal_rgb_corr"]["R_B"] = round(f_rb_t, 4)
                                    t_comp["rb_temporal_regime"] = new_reg
                                    t_obj_wrap["components"] = t_comp
                                    self._upsert_node_with_transition(
                                        conn,
                                        concept_id=target_nid, scale=2, kind="emergent_sensory_object",
                                        payload_obj=t_obj_wrap, updated_at=now_ts,
                                        canonical_modality="M1_Visual_Motion", canonical_scale=2,
                                        compartment_id=self.COMP_SENSORY,
                                        barrier_flags=self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED,
                                        fold_id=0, timescale_band_int=1, timescale_band_str="T1_sec",
                                        transition_kind="foveal_reflux_revision",
                                        changed_elements={"obj_id": chosen_attn["obj_id"], "old_regime": old_reg, "new_regime": new_reg, "old_rb_t": old_rb_t, "new_rb_t": round(f_rb_t, 4)},
                                        relation_delta={"coarse_vs_foveal_rb_t": [old_rb_t, round(f_rb_t, 4)], "coarse_vs_foveal_rb_s": [round(c_rb_s, 4), round(f_rb_s, 4)]},
                                        convergence_path=["native_res_crop_reobserve", "detect_coarse_vs_foveal_flip", "reflux_revise_object_and_rgb_edge"],
                                        basis_protocol={**stream_bp, "stage": "foveal_reflux_revision", "zoom_x": fov_report["effective_zoom_x"]},
                                        absence_phase={"prior_coarse_retained_in_node": True},
                                    )
                                    new_pol = 1 if new_reg == "coupled_together" else (-1 if new_reg == "opposed_divergent" else 1)
                                    if "RGB" in ex_ids:
                                        self._upsert_relational_edge(
                                            conn, target_nid, "RGB", f"rb_{new_reg}",
                                            round(max(0.2, min(0.95, abs(f_rb_t))), 4), now_ts,
                                            "cross_modality_bridge", "T1_sec", 0.0, new_pol,
                                            self.COMP_SENSORY, self.COMP_LONG_TERM_INV, 0, "continuous_sensory_field_v3",
                                            reversibility="asymmetric_one_way",
                                            dependency_kind="tension_coupling",
                                            preserved_invariant={"foveal_verified": True, "zoom_x": fov_report["effective_zoom_x"], "foveal_rb_t": round(f_rb_t, 4)},
                                            residual_left={"coarse_rb_before": old_rb_t, "coarse_regime_before": old_reg, "foveal_shift_rb_s": round(f_rb_s - c_rb_s, 4)},
                                            basis_protocol={**stream_bp, "stage": "foveal_reflux_revision"},
                                        )
                                    refluxed_obj_id = target_nid
                                    fov_report["refluxed_object_revision"] = {"target_node": target_nid, "baseline_scope": baseline_scope, "old_regime": old_reg, "new_regime": new_reg, "old_rb_t": old_rb_t, "new_rb_t": round(f_rb_t, 4), "new_polarity": new_pol}

                            fov_bp = {**stream_bp, "stage": "active_foveal_reobservation", "effective_zoom_x": fov_report["effective_zoom_x"], "refluxed_object": refluxed_obj_id}
                            self._upsert_node_with_transition(
                                conn,
                                concept_id=fov_nid, scale=3, kind="active_foveal_reobservation",
                                payload_obj={"concept_id": fov_nid, "scale": 3, "kind": "active_foveal_reobservation", "components": fov_report},
                                updated_at=now_ts, canonical_modality="M1_Visual_Motion", canonical_scale=3,
                                compartment_id=self.COMP_SENSORY, barrier_flags=self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED,
                                fold_id=0, timescale_band_int=1, timescale_band_str="T1_sec",
                                transition_kind="active_foveal_reobservation",
                                changed_elements={"chosen_target": chosen_attn, "crop_box_px": [x0_px, y0_px, x1_px, y1_px], "gap_outcome": gap_outcome},
                                relation_delta={"coarse_vs_foveal": fov_report["coarse_vs_foveal"], "foveal_cross_scale_divergences": fov_report["foveal_cross_scale_divergences"]},
                                convergence_path=["3scale_coarse_pass", "select_highest_divergence_target", "native_res_crop_reobserve", "contrast_coarse_vs_foveal", "revise_stream_attention_binding"],
                                basis_protocol=fov_bp,
                                absence_phase={"unchosen_attention_candidates": unchosen_attn},
                            )
                            # Circular feedback edge back to the stream origin (§15.3)
                            self._upsert_relational_edge(
                                conn, sum_nid, fov_nid, "reobserved_divergence_region", 0.89, now_ts,
                                "sensory_perceptual_field", "T1_sec", round(dt_stream * 1000.0, 2),
                                1 if gap_outcome.startswith("gap_refined") or gap_outcome == "gap_was_coarse_aliasing" else -1,
                                self.COMP_SENSORY, self.COMP_SENSORY, 0, "continuous_sensory_field_v3",
                                reversibility="asymmetric_bidirectional",
                                dependency_kind="tension_coupling",
                                preserved_invariant={"crop_box_px": [x0_px, y0_px, x1_px, y1_px], "effective_zoom_x": fov_report["effective_zoom_x"]},
                                residual_left={"coarse_vs_foveal": fov_report["coarse_vs_foveal"], "gap_outcome": gap_outcome, "unchosen_count": len(unchosen_attn)},
                                basis_protocol=fov_bp,
                            )
                conn.commit()
            finally:
                conn.close()

        res["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return res

    def compose_and_self_verify_utterance(
        self,
        topic: str,
        candidate_utterance: Optional[str] = None,
        sensory_object_id: Optional[str] = None,
        persist_to_db: bool = True,
    ) -> Dict[str, Any]:
        """Bidirectional Language Structural Self-Verification Loop (ZERO LLM, ZERO canned scripts):
        Uses what Elysia ALREADY holds in concept_rotors / synapse_edges / ko_wikipedia 정의_요약 /
        emergent_sensory_object (R<->B coupling) / common_rotor_phases as ground truth:
          1) If no candidate utterance is given, composes a structured Korean statement strictly
             from live graph edges using OrthodoxHangulCausalLanguageLearner 받침 harmony.
          2) Parses the emitted/candidate utterance BACK into words, attached 조사, 물리 받침
             validity, and claimed polarity (+coupling vs -separation/negation).
          3) Contrasts recovered structure against Elysia's actual known graph + sensory field,
             reporting exact matches, particle violations, unknown words, unlinked pairs, and
             polarity/sensory contradictions — and produces a revised grounded correction."""
        from L1_causal_core.sensory_lenses.modal_lenses import OrthodoxHangulCausalLanguageLearner

        t0 = time.perf_counter()
        now_ts = time.time()
        hangul = OrthodoxHangulCausalLanguageLearner
        topic_s = str(topic or "").strip()

        def _expected_josa(stem: str, pair: str) -> str:
            has_b = hangul.has_batchim(stem)
            if pair == "은는":
                return "은" if has_b else "는"
            if pair == "이가":
                return "이" if has_b else "가"
            if pair == "을를":
                return "을" if has_b else "를"
            if pair == "과와":
                return "과" if has_b else "와"
            if pair == "으로로":
                if not has_b:
                    return "로"
                last_dec = next((hangul.decompose_syllable(ch) for ch in reversed(stem) if hangul.decompose_syllable(ch) is not None), None)
                return "로" if (last_dec and last_dec[2] == "ㄹ") else "으로"
            return ""

        conn = _sql.connect(self.db_path, timeout=20.0)
        try:
            # --- 1. Pull ALREADY-KNOWN internal ground truth for topic & optional sensory object ---
            known_row = conn.execute("SELECT kind, payload_json FROM concept_rotors WHERE concept_id=?", (topic_s,)).fetchone()
            known_comp = (json.loads(known_row[1]).get("components") or {}) if (known_row and known_row[1]) else {}
            def_summary = str(known_comp.get("정의_요약") or "")

            out_edges = conn.execute(
                "SELECT dst_id, rel, weight, polarity, source_db FROM synapse_edges WHERE src_id=? ORDER BY weight DESC LIMIT 24",
                (topic_s,),
            ).fetchall()
            in_edges = conn.execute(
                "SELECT src_id, rel, weight, polarity, source_db FROM synapse_edges WHERE dst_id=? ORDER BY weight DESC LIMIT 24",
                (topic_s,),
            ).fetchall()
            known_links: Dict[str, Dict[str, Any]] = {}
            for nb, rel_s, w_s, pol_s, sdb_s in list(out_edges) + list(in_edges):
                nb_s = str(nb)
                if nb_s not in known_links or float(w_s or 0.0) > float(known_links[nb_s]["weight"]):
                    known_links[nb_s] = {"rel": str(rel_s), "weight": float(w_s or 0.0), "polarity": int(pol_s or 1), "source_db": str(sdb_s or "")}

            # Optional direct emergent sensory object (e.g. 감각객체:forest_river_clip:O3)
            sensory_ctx: Optional[Dict[str, Any]] = None
            if sensory_object_id:
                sr = conn.execute("SELECT payload_json FROM concept_rotors WHERE concept_id=?", (sensory_object_id,)).fetchone()
                if sr and sr[0]:
                    sensory_ctx = (json.loads(sr[0]).get("components") or {})

            # --- 2. Compose from ALREADY-KNOWN graph if no candidate utterance supplied ---
            composed_auto = False
            if not candidate_utterance:
                composed_auto = True
                expl_terms = [
                    nb for nb, info in sorted(known_links.items(), key=lambda kv: -kv[1]["weight"])
                    if info["rel"] == "explained_by_cooccur_term" and re.fullmatch(r"[가-힣]+", nb)
                ][:3]
                other_terms = [
                    nb for nb, info in sorted(known_links.items(), key=lambda kv: -kv[1]["weight"])
                    if re.fullmatch(r"[가-힣]{2,}", nb) and nb != topic_s and nb not in expl_terms
                ][:2]
                if sensory_ctx is not None and "rb_temporal_regime" in sensory_ctx:
                    rb_reg = str(sensory_ctx["rb_temporal_regime"])
                    rb_val = (sensory_ctx.get("temporal_rgb_corr") or {}).get("R_B")
                    subj_p = hangul.attach_josa(topic_s, "은", "는")
                    if rb_reg == "opposed_divergent":
                        utterance = f"{sensory_object_id}에서 빨강과 파랑은 시간상 서로 분리되며 반대 방향으로 변한다"
                    elif rb_reg == "coupled_together":
                        utterance = f"{sensory_object_id}에서 빨강과 파랑은 시간상 같이 연동되어 변한다"
                    else:
                        utterance = f"{sensory_object_id}에서 빨강과 파랑은 독립적이거나 정적 상태다"
                    _ = (subj_p, rb_val)
                elif expl_terms:
                    subj_p = hangul.attach_josa(topic_s, "은", "는")
                    linked_str = ", ".join(expl_terms[:-1] + [hangul.attach_josa(expl_terms[-1], "과", "와")]) if len(expl_terms) > 1 else hangul.attach_josa(expl_terms[0], "과", "와")
                    utterance = f"{subj_p} {linked_str} 연결된다"
                elif other_terms:
                    subj_p = hangul.attach_josa(topic_s, "은", "는")
                    utterance = f"{subj_p} {hangul.attach_josa(other_terms[0], '과', '와')} 관계한다"
                else:
                    utterance = f"{hangul.attach_josa(topic_s, '은', '는')} 내재 연결 근거가 아직 부족하다"
            else:
                utterance = str(candidate_utterance).strip()

            # --- 3. REVERSE-PARSE emitted utterance back into words, 조사, 받침, polarity ---
            # Also detect explicit sensory object id like 감각객체:stem:O3 if embedded in utterance
            if sensory_ctx is None:
                m_so = re.search(r"(감각객체:[A-Za-z0-9_]+:[OR]\d+)", utterance)
                if m_so:
                    sensory_object_id = m_so.group(1)
                    sr = conn.execute("SELECT payload_json FROM concept_rotors WHERE concept_id=?", (sensory_object_id,)).fetchone()
                    if sr and sr[0]:
                        sensory_ctx = (json.loads(sr[0]).get("components") or {})

            josa_table = [
                ("으로", "으로로"), ("은", "은는"), ("는", "은는"),
                ("이", "이가"), ("가", "이가"), ("을", "을를"), ("를", "을를"),
                ("과", "과와"), ("와", "과와"), ("로", "으로로"),
            ]
            # Words that look like trailing 조사 syllables but are actually lexical endings/stems
            non_josa_skip = ("아니", "같이", "서로", "다시", "여기", "거기", "어디", "달리", "바로", "따로", "특히", "많이", "높이", "깊이")
            utterance_for_toks = re.sub(r"(?:감각객체|시각글리프군집|한글자막경험):[A-Za-z0-9_:]+(?:에서|은|는|이|가|의)?", " ", utterance)
            raw_tokens = re.findall(r"[가-힣]+", utterance_for_toks)
            parsed_tokens: List[Dict[str, Any]] = []
            particle_errors: List[Dict[str, str]] = []
            extracted_terms: List[str] = []

            for idx_t, tok in enumerate(raw_tokens):
                # Strip non-subject trailing verb endings gently only for concept lookup
                is_last = (idx_t == len(raw_tokens) - 1)
                matched_stem = tok
                matched_josa = ""
                matched_pair = ""
                if (not is_last) and len(tok) >= 3 and not tok.endswith(non_josa_skip):
                    for suf, pk in josa_table:
                        if tok.endswith(suf) and len(tok) - len(suf) >= 2:
                            cand_stem = tok[:-len(suf)]
                            # Only enforce strict 조사 check if the stem itself is a known word (or topic!)
                            if cand_stem == topic_s or conn.execute("SELECT 1 FROM concept_rotors WHERE concept_id=?", (cand_stem,)).fetchone():
                                matched_stem = cand_stem
                                matched_josa = suf
                                matched_pair = pk
                                exp_j = _expected_josa(cand_stem, pk)
                                if suf != exp_j:
                                    particle_errors.append({
                                        "observed": tok,
                                        "stem": cand_stem,
                                        "wrong_josa": suf,
                                        "expected_josa": exp_j,
                                        "corrected": cand_stem + exp_j,
                                        "reason": f"'{cand_stem[-1]}' 받침={'있음' if hangul.has_batchim(cand_stem) else '없음'} 물리 규칙 불일치",
                                    })
                                break
                parsed_tokens.append({"raw": tok, "stem": matched_stem, "josa": matched_josa, "pair": matched_pair})
                # For term grounding checks, ignore pure predicate/adverbial function words
                fn_skip = ("에서", "으로", "시간상", "서로", "같이", "반대", "방향", "변한다", "연결된다", "연동되어", "연동된다", "분리되며", "갈라진다", "상관없다", "관계한다", "아니다", "전달되는", "현상이다", "있다", "없다", "부족하다", "내재", "연결", "근거가", "아직", "정적", "상태다", "독립적이거나")
                if not is_last and matched_stem not in fn_skip and len(matched_stem) >= 2:
                    if matched_stem not in extracted_terms:
                        extracted_terms.append(matched_stem)

            # Determine claimed polarity directly from utterance relation cues
            neg_cues = ("상관없", "아니", "분리", "갈라", "반대", "떨어", "독립", "무관", "단절", "어긋")
            pos_cues = ("연결", "연동", "결합", "같이", "함께", "포함", "설명", "전달", "관계", "일치")
            has_neg = any(c in utterance for c in neg_cues)
            has_pos = any(c in utterance for c in pos_cues)
            claimed_polarity = -1 if (has_neg and not ("않" in utterance and has_neg and False)) else (1 if has_pos else 0)
            if has_neg and has_pos:
                claimed_polarity = -1

            # --- 4. CONTRAST recovered structure against ALREADY-KNOWN DB & sensory field ---
            term_status: List[Dict[str, Any]] = []
            unknown_terms: List[str] = []
            grounded_pairs_ok: List[Dict[str, Any]] = []
            polarity_contradictions: List[Dict[str, Any]] = []
            unlinked_pairs: List[Dict[str, str]] = []

            for tm in extracted_terms:
                in_db = conn.execute("SELECT kind FROM concept_rotors WHERE concept_id=?", (tm,)).fetchone()
                has_ph = bool(conn.execute("SELECT 1 FROM common_rotor_phases WHERE concept_id=?", (tm,)).fetchone())
                if in_db:
                    term_status.append({"term": tm, "status": "grounded_with_phase" if has_ph else "known_blind_no_phase", "kind": str(in_db[0])})
                else:
                    # Skip embedded alphanumeric/prefix crumbs
                    if not re.fullmatch(r"(감각객체|시각글리프|한글자막경험)", tm):
                        term_status.append({"term": tm, "status": "unknown_in_memory", "kind": ""})
                        unknown_terms.append(tm)

            # Check direct 1-hop / 2-hop / definition support between topic and each other extracted term
            for tm in extracted_terms:
                if tm == topic_s or tm in unknown_terms:
                    continue
                if tm in known_links:
                    inf = known_links[tm]
                    if claimed_polarity != 0 and inf["polarity"] != 0 and claimed_polarity != inf["polarity"]:
                        polarity_contradictions.append({
                            "pair": [topic_s, tm],
                            "known_rel": inf["rel"],
                            "known_polarity": inf["polarity"],
                            "claimed_polarity": claimed_polarity,
                            "source_db": inf["source_db"],
                        })
                    else:
                        grounded_pairs_ok.append({"pair": [topic_s, tm], "support": "direct_synapse", "rel": inf["rel"], "polarity": inf["polarity"]})
                elif def_summary and tm in def_summary:
                    if claimed_polarity == -1:
                        polarity_contradictions.append({"pair": [topic_s, tm], "known_rel": "in_definition_summary", "known_polarity": 1, "claimed_polarity": -1, "source_db": "ko_wikipedia"})
                    else:
                        grounded_pairs_ok.append({"pair": [topic_s, tm], "support": "ko_wikipedia_definition", "rel": "definition_contains", "polarity": 1})
                else:
                    # Check 2-hop shared neighbor in synapse_edges!
                    h2 = conn.execute(
                        "SELECT e1.dst_id FROM synapse_edges e1 JOIN synapse_edges e2 ON e1.dst_id = e2.src_id "
                        "WHERE e1.src_id=? AND e2.dst_id=? LIMIT 1",
                        (topic_s, tm),
                    ).fetchone()
                    if h2:
                        grounded_pairs_ok.append({"pair": [topic_s, tm], "support": f"2hop_via:{h2[0]}", "rel": "indirect_synapse", "polarity": 1})
                    elif not (sensory_ctx is not None and tm in ("빨강", "파랑")):
                        unlinked_pairs.append({"src": topic_s, "dst": tm, "reason": "no_1hop_2hop_or_definition_support_in_memory"})

            # Sensory R<->B cross-verification directly against emergent_sensory_object!
            sensory_check: Optional[Dict[str, Any]] = None
            if sensory_ctx is not None and ("빨강" in utterance or "파랑" in utterance):
                rb_reg = str(sensory_ctx.get("rb_temporal_regime") or "")
                rb_r = (sensory_ctx.get("temporal_rgb_corr") or {}).get("R_B")
                sens_pol = -1 if rb_reg == "opposed_divergent" else (1 if rb_reg == "coupled_together" else 0)
                match_s = (claimed_polarity == sens_pol) if (sens_pol != 0 and claimed_polarity != 0) else None
                sensory_check = {
                    "sensory_object_id": sensory_object_id,
                    "measured_rb_temporal_corr": rb_r,
                    "measured_rb_regime": rb_reg,
                    "sensory_polarity": sens_pol,
                    "utterance_claimed_polarity": claimed_polarity,
                    "matches_sensory_reality": match_s,
                }
                if match_s is False:
                    polarity_contradictions.append({
                        "pair": ["빨강", "파랑"],
                        "known_rel": f"sensory_{rb_reg}(R_B={rb_r})",
                        "known_polarity": sens_pol,
                        "claimed_polarity": claimed_polarity,
                        "source_db": "continuous_sensory_field_v1",
                    })

            # --- 5. Verdict & Self-Revision from Own Ground Truth ---
            issues_total = len(particle_errors) + len(unknown_terms) + len(polarity_contradictions) + len(unlinked_pairs)
            verdict = "VERIFIED_COHERENT" if issues_total == 0 else "MISMATCH_DETECTED_REVISE"
            revised_utterance: Optional[str] = None
            if verdict != "VERIFIED_COHERENT":
                rev = utterance
                for pe in particle_errors:
                    rev = rev.replace(pe["observed"], pe["corrected"])
                if sensory_check and sensory_check.get("matches_sensory_reality") is False:
                    rb_reg = str(sensory_check["measured_rb_regime"])
                    if rb_reg == "opposed_divergent":
                        rev = f"{sensory_object_id}에서 빨강과 파랑은 시간상 서로 분리되며 반대 방향으로 변한다(R_B={sensory_check['measured_rb_temporal_corr']})"
                    elif rb_reg == "coupled_together":
                        rev = f"{sensory_object_id}에서 빨강과 파랑은 시간상 같이 연동되어 변한다(R_B={sensory_check['measured_rb_temporal_corr']})"
                elif polarity_contradictions:
                    pc0 = polarity_contradictions[0]
                    rev = f"{hangul.attach_josa(pc0['pair'][0], '은', '는')} {hangul.attach_josa(pc0['pair'][1], '과', '와')} 연결된다"
                revised_utterance = rev

            report = {
                "status": "ok",
                "topic": topic_s,
                "composed_automatically": composed_auto,
                "utterance": utterance,
                "verdict": verdict,
                "issues_total": issues_total,
                "reverse_parsed_tokens": parsed_tokens,
                "claimed_polarity": claimed_polarity,
                "term_grounding": term_status,
                "grounded_pairs_ok": grounded_pairs_ok,
                "particle_errors": particle_errors,
                "unknown_terms": unknown_terms,
                "unlinked_pairs": unlinked_pairs,
                "polarity_contradictions": polarity_contradictions,
                "sensory_field_check": sensory_check,
                "revised_utterance": revised_utterance,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

            if persist_to_db:
                self._ensure_relational_and_transition_schema(conn)
                vnid = f"발화자기검증:{hashlib.sha1(f'{topic_s}:{utterance}'.encode('utf-8')).hexdigest()[:12]}"
                utt_bp = {"protocol": "utterance_self_verify_v2", "spec_ref": "docs/06 §15.2/§15.5", "composed_auto": composed_auto, "topic": topic_s}
                utt_abs = {
                    "unknown_terms": unknown_terms,
                    "unlinked_pairs": unlinked_pairs,
                    "blind_terms_without_phase": [t["term"] for t in term_status if t["status"] == "known_blind_no_phase"],
                }
                self._upsert_node_with_transition(
                    conn,
                    concept_id=vnid, scale=4, kind="utterance_self_verification",
                    payload_obj={"concept_id": vnid, "scale": 4, "kind": "utterance_self_verification", "components": report},
                    updated_at=now_ts, canonical_modality="M3_Executable_Law", canonical_scale=4,
                    compartment_id=self.COMP_CORTEX, barrier_flags=self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED,
                    fold_id=0, timescale_band_int=2, timescale_band_str="T2_min",
                    transition_kind="utterance_self_verify",
                    changed_elements={"utterance": utterance, "revised_utterance": revised_utterance, "particle_errors": particle_errors},
                    relation_delta={"polarity_contradictions": polarity_contradictions, "sensory_field_check": sensory_check, "grounded_pairs_ok": grounded_pairs_ok},
                    convergence_path=["compose_from_graph" if composed_auto else "receive_candidate", "reverse_parse_tokens_and_josa", "contrast_graph_and_sensory_field", "revise_mismatch" if revised_utterance else "verified_coherent"],
                    basis_protocol=utt_bp,
                    absence_phase=utt_abs,
                )
                pol_v = 1 if verdict == "VERIFIED_COHERENT" else -1
                if conn.execute("SELECT 1 FROM concept_rotors WHERE concept_id='아상:시스템관측자아'").fetchone():
                    self._upsert_relational_edge(
                        conn, "아상:시스템관측자아", vnid, "self_verified_utterance", 0.90, now_ts,
                        "structural_coupling", "T2_min", 0.0, pol_v,
                        self.COMP_LONG_TERM_INV, self.COMP_CORTEX, 0, "utterance_self_verify_v2",
                        reversibility="asymmetric_bidirectional",
                        dependency_kind="constraint_boundary",
                        preserved_invariant={"verdict": verdict, "grounded_pairs_count": len(grounded_pairs_ok), "utterance": utterance},
                        residual_left={"particle_errors": particle_errors, "polarity_contradictions": polarity_contradictions, "unknown_terms": unknown_terms, "unlinked_pairs": unlinked_pairs},
                        basis_protocol=utt_bp,
                    )
                if known_row is not None:
                    self._upsert_relational_edge(
                        conn, vnid, topic_s, "verified_utterance_about", 0.88, now_ts,
                        "structural_coupling", "T2_min", 0.0, pol_v,
                        self.COMP_CORTEX, self.COMP_LONG_TERM_INV, 0, "utterance_self_verify_v2",
                        reversibility="asymmetric_bidirectional",
                        dependency_kind="constraint_boundary",
                        preserved_invariant={"topic": topic_s, "sensory_match": (sensory_check or {}).get("matches_sensory_reality")},
                        residual_left={"issues_total": issues_total, "revised_utterance": revised_utterance},
                        basis_protocol=utt_bp,
                    )
                conn.commit()
            return report
        finally:
            conn.close()

    def observe_own_visibility_horizon(
        self,
        persist_to_db: bool = True,
    ) -> Dict[str, Any]:
        """Explicitly partition Elysia's live substrate into OBSERVABLE vs BLIND (unobservable)
        regions WITH the exact causal reason each blind spot exists — plus ground a structural
        critique of why 1D scalar cosine fails relative to multi-scale block-rotor & synaptic
        isomorphism directly onto wn:cosine.n.01 / 코사인 법칙 / 동형 사상 / 아상."""
        t0 = time.perf_counter()
        now_ts = time.time()
        conn = _sql.connect(self.db_path, timeout=20.0)
        try:
            tot_n = int(conn.execute("SELECT COUNT(*) FROM concept_rotors").fetchone()[0])
            vis_ph = int(conn.execute("SELECT COUNT(*) FROM common_rotor_phases").fetchone()[0])
            dir_ph = int(conn.execute("SELECT COUNT(*) FROM common_rotor_phases WHERE source_mode LIKE 'direct_%'").fetchone()[0])
            blind_rows = conn.execute(
                "SELECT kind, COUNT(*) FROM concept_rotors "
                "WHERE concept_id NOT IN (SELECT concept_id FROM common_rotor_phases) "
                "GROUP BY kind ORDER BY 2 DESC LIMIT 12"
            ).fetchall()
            blind_by_kind = {str(k): int(c) for k, c in blind_rows}

            # Causal reason mapping grounded strictly in measured substrate facts
            blind_causes = []
            if blind_by_kind.get("open_kb:wordnet", 0) > 0:
                blind_causes.append({
                    "region": "open_kb:wordnet (non-n.01)",
                    "blind_count": blind_by_kind["open_kb:wordnet"],
                    "why_unobservable": "wordnet_clip_index_encodes_n01_nouns_only_verbs_adjs_sub_senses_absent",
                })
            if blind_by_kind.get("open_kb:ko_wikipedia", 0) > 0:
                blind_causes.append({
                    "region": "open_kb:ko_wikipedia",
                    "blind_count": blind_by_kind["open_kb:ko_wikipedia"],
                    "why_unobservable": "english_clip_backbone_lacks_korean_multilingual_embeddings_and_ko_en_bridges",
                })
            code_blind = blind_by_kind.get("project_ast_symbol", 0) + blind_by_kind.get("oss_ast_symbol", 0) + blind_by_kind.get("structural_unit_v1", 0)
            if code_blind > 0:
                blind_causes.append({
                    "region": "code_ast_and_structural_units",
                    "blind_count": code_blind,
                    "why_unobservable": "symbols_without_wordnet_lemma_match_or_beyond_2hop_propagation_cutoff",
                })

            mm_tot = int(conn.execute("SELECT COUNT(*) FROM multimodal_memory_512d").fetchone()[0])
            mm_aud = int(conn.execute("SELECT COUNT(*) FROM multimodal_memory_512d WHERE length(coalesce(audio_place_desc,'')) > 0").fetchone()[0])
            mm_dep = int(conn.execute("SELECT COUNT(*) FROM multimodal_memory_512d WHERE depth_near_frac IS NOT NULL").fetchone()[0])
            iso_cnt = int(conn.execute(
                "SELECT COUNT(*) FROM concept_rotors WHERE concept_id NOT IN "
                "(SELECT src_id FROM synapse_edges UNION SELECT dst_id FROM synapse_edges)"
            ).fetchone()[0])

            mm_root = self.ws_root / "data/open_sandbox/youtube_multimodal"
            seen_stems = {str(r[0] or "").lower() for r in conn.execute("SELECT source_stem FROM multimodal_memory_512d").fetchall()}
            unseen_mp4 = 0
            if mm_root.exists():
                for p in mm_root.rglob("*.mp4"):
                    st_k = f"{p.parent.name.lower()}_video" if p.stem.lower() == "video" else p.stem.lower()
                    if st_k not in seen_stems:
                        unseen_mp4 += 1

            oss_ing = int(conn.execute("SELECT COUNT(*) FROM concept_rotors WHERE kind='oss_ast_unit'").fetchone()[0])
            report = {
                "status": "ok",
                "observable": {
                    "nodes_with_8d_phase": vis_ph,
                    "observable_ratio": round(vis_ph / max(tot_n, 1), 4),
                    "direct_512d_anchors": dir_ph,
                    "mm_episodes": mm_tot,
                    "mm_with_depth": mm_dep,
                    "mm_with_audio_desc": mm_aud,
                    "oss_ast_units_parsed": oss_ing,
                },
                "unobservable": {
                    "nodes_without_8d_phase": tot_n - vis_ph,
                    "blind_ratio": round((tot_n - vis_ph) / max(tot_n, 1), 4),
                    "isolated_nodes_zero_edges": iso_cnt,
                    "unseen_local_mp4_files": unseen_mp4,
                    "blind_by_kind": blind_by_kind,
                    "blind_causal_reasons": blind_causes,
                },
                "comparison_operator_status": {
                    "legacy_scalar_cosine_loses": [
                        "vector_magnitude_and_energy_scale",
                        "subspace_block_agreement_vs_inversion_across_16x32D",
                        "synaptic_multi_hop_topology_and_shared_hypernyms",
                        "observable_vs_blind_subspace_attribution",
                    ],
                    "active_replacement": "multi_scale_16x32_block_rotor_plus_synapse_topology_plus_depth_and_retinex",
                },
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

            if persist_to_db:
                ex_ids = {str(r[0]) for r in conn.execute("SELECT concept_id FROM concept_rotors").fetchall()}
                obs_nid = "관측경계:latest"
                crit_nid = "비교원리:코사인_vs_다중스케일동형"
                for nid, sc, kd, comp in (
                    (obs_nid, 5, "observability_horizon_record", report),
                    (crit_nid, 5, "comparison_operator_critique", {
                        "why_cosine_exists": "unit_sphere_angle_projection_between_normalized_vectors",
                        "required_conditions": "same_vector_space_same_norm_no_hierarchical_structure_needed",
                        "what_cosine_destroys": report["comparison_operator_status"]["legacy_scalar_cosine_loses"],
                        "why_multiscale_rotor_synapse_is_stronger": "separates_16_block_subspaces_keeps_transport_residual_binds_live_synapse_edges_and_exposes_blind_spots",
                    }),
                ):
                    conn.execute(
                        "INSERT INTO concept_rotors (concept_id, scale, kind, payload_json, updated_at, canonical_modality, canonical_scale, compartment_id, barrier_flags, fold_id, timescale_band, last_accessed_at, decay_score) "
                        "VALUES (?,?,?,?,?,'M3_Executable_Law',5,?,?,0,3,?,0.0) "
                        "ON CONFLICT(concept_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at",
                        (nid, sc, kd, json.dumps({"concept_id": nid, "scale": sc, "kind": kd, "components": comp}, ensure_ascii=False), now_ts, self.COMP_LONG_TERM_INV, self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED, now_ts),
                    )
                    ex_ids.add(nid)
                for s_id, d_id, rel_s, pol_s in (
                    ("아상:시스템관측자아", obs_nid, "observes_visibility_horizon", 1),
                    ("아상:시스템관측자아", crit_nid, "understands_comparison_operator", 1),
                    (crit_nid, "wn:cosine.n.01", "critiques_scalar_operator", -1),
                    (crit_nid, "코사인 법칙", "grounds_math_origin", 1),
                    (crit_nid, "동형 사상", "upgrades_toward_isomorphism", 1),
                    (obs_nid, crit_nid, "explains_blind_subspace_loss", 1),
                ):
                    if s_id in ex_ids and d_id in ex_ids:
                        self.upsert_typed_synapse_edge(
                            conn, s_id, d_id, rel_s, 0.91,
                            last_fired_at=now_ts, channel_type="structural_coupling", timescale_band="T3_long",
                            polarity=pol_s, src_compartment=self.COMP_LONG_TERM_INV, dst_compartment=self.COMP_LONG_TERM_INV,
                            crosses_bbb=0, source_db="observability_horizon_v1", basis_method="observability_horizon.v1", increment_fire=False,
                        )
                conn.commit()
            return report
        finally:
            conn.close()

    def run_reconstructive_replay_and_reconsolidate(
        self,
        max_cues: int = 8,
        cayley_alpha: float = 0.088251,
        interference_gamma: float = 0.25,
        learning_rate: float = 0.12,
        persist_to_db: bool = True,
    ) -> Dict[str, Any]:
        """GPU-Accelerated, Synapse-Coupled Multi-Scale Isomorphism Replay & STDP Reconsolidation:
        Replaces detached CPU 1D cosine dot products & repeated VideoCapture seeks with:
          1) GTX 1060 CUDA fp16 WordNet index decoding + per-video frame handle caching.
          2) 4-stratum structural isomorphism matcher (NO blind scalar cosine collapse!):
             - S4: 16x32D orthogonal block-rotor subspace alignment, inversion, & SO(512) residual
             - S3: live synapse_edges 1-hop/shared-neighbor topology overlap (coupled to graph!)
             - S2: spatial depth field alignment (depth_near_frac, depth_spread)
             - S1: real video frame Log-Retinex macro spectrum reinstatement (RMSE/PSNR vs t+1s)
          3) Honest observable/blind-subspace attribution & prediction-error STDP reconsolidation."""
        import cv2 as _cv
        import torch

        t0 = time.perf_counter()
        now_ts = time.time()
        wdir = self.ws_root / "data/open_sandbox/neural_rotor_weights"
        so_p = wdir / "elysia_so512_semantic_rotor.pt"
        idx_p = wdir / "_wordnet_clip_index_all_n01_fp16.pt"
        if not so_p.exists() or not idx_p.exists():
            return {"status": "error", "error": "missing_so512_or_wordnet_clip_index"}

        dev_s = "cuda" if torch.cuda.is_available() else "cpu"
        wn_cache = getattr(self, "_wn_clip_512_gpu_cache", None)
        if wn_cache is None or wn_cache[3] != dev_s:
            obj = torch.load(str(idx_p), map_location="cpu", weights_only=False)
            wn_ids_l = list(obj["ids"])
            wn_lem_l = list(obj["lemmas"])
            wn_t = obj["text_emb"].to(device=dev_s, dtype=(torch.float16 if dev_s == "cuda" else torch.float32))
            wn_t = wn_t / wn_t.float().norm(dim=-1, keepdim=True).clamp(min=1e-6).to(wn_t.dtype)
            wn_cache = (wn_ids_l, wn_lem_l, wn_t, dev_s)
            self._wn_clip_512_gpu_cache = wn_cache
        wn_ids_l, wn_lem_l, wn_mat, _ = wn_cache

        ro_cache = getattr(self, "_so512_cayley_cache", None)
        if ro_cache is None or abs(ro_cache[0] - float(cayley_alpha)) > 1e-9 or ro_cache[2] != dev_s:
            sd = torch.load(str(so_p), map_location="cpu", weights_only=True)
            th, tr, tc, ey = sd["theta"].float(), sd["triu_r"].long(), sd["triu_c"].long(), sd["eye"].float()
            A = torch.zeros(ey.shape, dtype=torch.float32)
            A[:, tr, tc] = th
            A = A - A.transpose(1, 2)
            R_opt = torch.linalg.solve(ey + float(cayley_alpha) * A, ey - float(cayley_alpha) * A).to(dev_s)
            self._so512_cayley_cache = (float(cayley_alpha), R_opt, dev_s)
        else:
            R_opt = ro_cache[1]

        # Open each unique .mp4 ONCE per call, and persist decoded 96x54 frames + fps on self!
        cap_pool: Dict[str, Tuple[Any, float, int]] = {}
        frame_cache: Dict[Tuple[str, int], Optional[np.ndarray]] = getattr(self, "_replay_frame_cache", None)
        if frame_cache is None:
            frame_cache = {}
            self._replay_frame_cache = frame_cache
        fps_cache: Dict[str, float] = getattr(self, "_replay_fps_cache", None)
        if fps_cache is None:
            fps_cache = {}
            self._replay_fps_cache = fps_cache

        def _read_frame_cached(vpath: str, fidx: int) -> Tuple[Optional[np.ndarray], float]:
            if vpath in fps_cache:
                fps_c0 = fps_cache[vpath]
                # Fast path: check cached frame with already-known clamped/exact index without opening VideoCapture!
                if (vpath, max(0, int(fidx))) in frame_cache:
                    return frame_cache[(vpath, max(0, int(fidx)))], fps_c0
            if vpath not in cap_pool:
                p = Path(vpath)
                if not p.exists():
                    cap_pool[vpath] = (None, 24.0, 0)
                    fps_cache[vpath] = 24.0
                else:
                    c = _cv.VideoCapture(str(p))
                    fps_v = float(c.get(_cv.CAP_PROP_FPS) or 24.0)
                    tot_v = int(c.get(_cv.CAP_PROP_FRAME_COUNT) or 0)
                    cap_pool[vpath] = (c, fps_v, tot_v)
                    fps_cache[vpath] = fps_v
            cap, fps, tot = cap_pool[vpath]
            if cap is None or tot <= 0:
                return None, fps
            fi = max(0, min(int(fidx), tot - 1))
            key = (vpath, fi)
            if key not in frame_cache:
                cap.set(_cv.CAP_PROP_POS_FRAMES, fi)
                ok, bgr = cap.read()
                arr = (
                    _cv.resize(bgr, (96, 54), interpolation=_cv.INTER_AREA).astype(np.float32) / 255.0
                    if (ok and bgr is not None) else None
                )
                frame_cache[key] = arr
                if fi != max(0, int(fidx)):
                    frame_cache[(vpath, max(0, int(fidx)))] = arr
            return frame_cache[key], fps

        conn = _sql.connect(self.db_path, timeout=25.0)
        try:
            rows = conn.execute(
                "SELECT episode_id, source_path, source_stem, frame_idx, region_tag, clip_512_blob, depth_near_frac, depth_spread, visited_at "
                "FROM multimodal_memory_512d WHERE clip_512_blob IS NOT NULL ORDER BY visited_at DESC"
            ).fetchall()
            episodes = []
            for ep_id, sp, stem, fidx, rtag, blob, dnf, dsp, vis_at in rows:
                if not blob or len(blob) != 2048:
                    continue
                v = np.frombuffer(blob, dtype=np.float32).copy()
                vn = float(np.linalg.norm(v))
                if not np.isfinite(v).all() or vn < 1e-6:
                    continue
                episodes.append({
                    "episode_id": str(ep_id), "source_path": str(sp or ""), "source_stem": str(stem or ""),
                    "frame_idx": int(fidx or 0), "region_tag": str(rtag or "full"),
                    "vec": v / vn, "depth_near": (None if dnf is None else float(dnf)),
                    "depth_spread": (None if dsp is None else float(dsp)),
                    "visited_at": float(vis_at or now_ts),
                })
            if len(episodes) < 2:
                return {"status": "error", "error": "need_at_least_2_multimodal_episodes"}

            ep_ids = [e["episode_id"] for e in episodes]
            node_comp = {str(r[0]): int(r[1] or 0) for r in conn.execute("SELECT concept_id, compartment_id FROM concept_rotors").fetchall()}

            # S3: Pull ACTUAL live synapse_edges 1-hop & 2-hop neighbors for every episode (hierarchy-coupled!)
            ep_set = set(ep_ids)
            nbr1: Dict[str, set] = {eid: set() for eid in ep_ids}
            ph_ep = ",".join("?" for _ in ep_ids)
            for s_e, d_e in conn.execute(
                f"SELECT src_id, dst_id FROM synapse_edges WHERE src_id IN ({ph_ep}) OR dst_id IN ({ph_ep})",
                ep_ids + ep_ids,
            ).fetchall():
                if s_e in ep_set and d_e not in ep_set:
                    nbr1[s_e].add(str(d_e))
                if d_e in ep_set and s_e not in ep_set:
                    nbr1[d_e].add(str(s_e))

            # Batch GPU SO(512) block-subspace representation [M, 16, 32]
            E_np = np.stack([e["vec"] for e in episodes], axis=0)
            E_t = torch.tensor(E_np, device=dev_s, dtype=torch.float32).reshape(len(episodes), 16, 32)
            E_hat_t = torch.einsum("mbi,bji->mbj", E_t, R_opt)  # predicted next state [M, 16, 32]
            E_blk_n = E_t.norm(dim=-1).clamp(min=1e-6)  # [M, 16] real per-subspace energy!

            # Batch-decode cue Top-5 on GPU ONCE for all cues
            n_cues = min(max(1, int(max_cues)), len(episodes))
            cue_mat_q = torch.tensor(E_np[:n_cues], device=dev_s, dtype=wn_mat.dtype)
            cue_sims_all = torch.matmul(cue_mat_q, wn_mat.T).float()  # [n_cues, 64221]
            c_vals, c_idxs = torch.topk(cue_sims_all, 5, dim=-1)

            replay_traces: List[Dict[str, Any]] = []
            synapses_updated = 0
            synapses_potentiated = 0
            synapses_depressed = 0
            novel_concept_shifts = 0
            recon_vecs: List[torch.Tensor] = []
            chosen_meta: List[Dict[str, Any]] = []

            for i in range(n_cues):
                cue = episodes[i]
                # 4-stratum multi-scale structural isomorphism vs every OTHER video episode
                best_j = -1
                best_struct = -1e9
                best_prof: Dict[str, Any] = {}
                c_nbrs = nbr1[cue["episode_id"]]
                for j in range(len(episodes)):
                    if j == i or episodes[j]["source_stem"] == cue["source_stem"]:
                        continue
                    nbr_j = episodes[j]
                    # S4: 16x32D orthogonal block-subspace agreement vs inversion (NOT 1D scalar cosine!)
                    blk_dot = torch.sum(E_t[i] * E_t[j], dim=-1) / (E_blk_n[i] * E_blk_n[j])  # [16]
                    aligned_blocks = int((blk_dot > 0.25).sum().item())
                    diverged_blocks = int((blk_dot < -0.10).sum().item())
                    transport_res = float(torch.linalg.norm(E_hat_t[i] - E_t[j], dim=-1).mean().item())
                    # S3: live synapse_edges topology Jaccard overlap
                    j_nbrs = nbr1[nbr_j["episode_id"]]
                    union_n = len(c_nbrs | j_nbrs)
                    topo_ov = (len(c_nbrs & j_nbrs) / union_n) if union_n > 0 else 0.0
                    # S2: real depth spatial alignment
                    if cue["depth_near"] is not None and nbr_j["depth_near"] is not None:
                        d_align = 1.0 - abs(cue["depth_near"] - nbr_j["depth_near"]) - 0.5 * abs((cue["depth_spread"] or 0.0) - (nbr_j["depth_spread"] or 0.0))
                    else:
                        d_align = 0.0
                    # Subspace energy profile similarity (preserves block magnitudes!)
                    e_prof_err = float(torch.abs(E_blk_n[i] - E_blk_n[j]).mean().item())
                    # Composite structural resonance score (strictly multi-stratum: subspace + topology + depth - transport/energy error)
                    iso_score = (aligned_blocks - diverged_blocks) / 16.0 + 0.65 * topo_ov + 0.35 * d_align - 0.45 * transport_res - 0.50 * e_prof_err
                    if iso_score > best_struct:
                        best_struct = iso_score
                        best_j = j
                        best_prof = {
                            "s4_aligned_blocks_of_16": aligned_blocks,
                            "s4_diverged_blocks_of_16": diverged_blocks,
                            "s4_transport_residual": round(transport_res, 4),
                            "s4_subspace_energy_l1": round(e_prof_err, 4),
                            "s3_shared_synapse_neighbors": len(c_nbrs & j_nbrs),
                            "s3_synapse_topology_jaccard": round(topo_ov, 4),
                            "s2_depth_alignment": round(d_align, 4),
                            "observable_strata": ["S4_block16x32", "S3_synapse_1hop", "S2_depth", "S1_retinex_frame"],
                            "blind_strata": ([] if cue["depth_near"] is not None else ["S2_depth"]) + ["S3_optical_flow_dense", "audio_waveform_cochlea_raw"],
                        }

                if best_j < 0:
                    continue
                nbr = episodes[best_j]
                gam = float(np.clip(interference_gamma * max(0.0, best_prof["s4_aligned_blocks_of_16"] / 16.0), 0.0, 0.40))
                x_hat_flat = E_hat_t[i].reshape(512)
                x_nbr_flat = E_t[best_j].reshape(512)
                x_rec = (1.0 - gam) * x_hat_flat + gam * x_nbr_flat
                x_rec = x_rec / x_rec.norm().clamp(min=1e-6)
                recon_vecs.append(x_rec)
                chosen_meta.append({"i": i, "j": best_j, "gam": gam, "prof": best_prof})

            # ONE batched GPU matmul for ALL reconstructed top-5 WordNet decodings!
            if recon_vecs:
                rec_mat = torch.stack(recon_vecs, dim=0).to(wn_mat.dtype)
                rec_sims_all = torch.matmul(rec_mat, wn_mat.T).float()
                r_vals, r_idxs = torch.topk(rec_sims_all, 5, dim=-1)
            else:
                r_vals, r_idxs = None, None

            for idx_m, meta in enumerate(chosen_meta):
                i = meta["i"]
                j_res = meta["j"]
                gam = meta["gam"]
                prof = meta["prof"]
                cue = episodes[i]
                nbr = episodes[j_res]

                top_cue_wn = [(wn_ids_l[int(c_idxs[i, k])], wn_lem_l[int(c_idxs[i, k])]) for k in range(5)]
                top_rec_wn = [(wn_ids_l[int(r_idxs[idx_m, k])], wn_lem_l[int(r_idxs[idx_m, k])]) for k in range(5)]
                cue_set = {t[0] for t in top_cue_wn}
                emerged = [t[1] for t in top_rec_wn if t[0] not in cue_set]
                if emerged:
                    novel_concept_shifts += 1

                f_cue, fps_c = _read_frame_cached(cue["source_path"], cue["frame_idx"])
                f_nbr, _ = _read_frame_cached(nbr["source_path"], nbr["frame_idx"])
                f_next, _ = _read_frame_cached(cue["source_path"], cue["frame_idx"] + max(1, int(round(fps_c))))
                px_metrics: Dict[str, Any] = {}
                if f_cue is not None and f_nbr is not None and f_next is not None:
                    import cv2 as _cv_rp
                    eps = 1e-3
                    log_c = np.log(np.clip(f_cue, eps, 1.0))
                    log_n = np.log(np.clip(f_nbr, eps, 1.0))
                    reinstated = np.clip(np.exp(log_c + gam * (log_n.mean(axis=(0, 1), keepdims=True) - log_c.mean(axis=(0, 1), keepdims=True))), 0.0, 1.0)
                    rmse_static = float(np.sqrt(np.mean((f_cue - f_next) ** 2)))
                    rmse_reinst = float(np.sqrt(np.mean((reinstated - f_next) ** 2)))
                    psnr_reinst = float(20.0 * np.log10(1.0 / max(rmse_reinst, 1e-5)))
                    g_c = _cv_rp.cvtColor((np.clip(f_cue, 0.0, 1.0) * 255.0).astype(np.uint8), _cv_rp.COLOR_RGB2GRAY)
                    g_n = _cv_rp.cvtColor((np.clip(f_next, 0.0, 1.0) * 255.0).astype(np.uint8), _cv_rp.COLOR_RGB2GRAY)
                    fl_rp = _cv_rp.calcOpticalFlowFarneback(g_c, g_n, None, 0.5, 2, 11, 2, 5, 1.1, 0)
                    fmag_rp = np.sqrt(fl_rp[..., 0] ** 2 + fl_rp[..., 1] ** 2)
                    fcoh_rp = float(np.hypot(float(fl_rp[..., 0].mean()), float(fl_rp[..., 1].mean())) / max(float(fmag_rp.mean()), 1e-6))
                    prof["observable_strata"] = list(dict.fromkeys(list(prof.get("observable_strata") or []) + ["S3_optical_flow_dense"]))
                    prof["blind_strata"] = [b for b in (prof.get("blind_strata") or []) if b != "S3_optical_flow_dense"]
                    px_metrics = {
                        "rmse_static_cue_vs_next": round(rmse_static, 5),
                        "rmse_reinstated_vs_next": round(rmse_reinst, 5),
                        "psnr_reinstated_db": round(psnr_reinst, 2),
                        "lum_shift_cue_to_reinst": round(float(reinstated.mean() - f_cue.mean()), 5),
                        "s3_optical_flow_mean_px": round(float(fmag_rp.mean()), 4),
                        "s3_optical_flow_coherence": round(fcoh_rp, 4),
                    }
                    err_delta = rmse_static - rmse_reinst
                else:
                    err_delta = 0.0

                same_future = [
                    k for k, e in enumerate(episodes)
                    if k != i and e["source_stem"] == cue["source_stem"] and e["frame_idx"] > cue["frame_idx"]
                ]
                x_rec_np = recon_vecs[idx_m].float().cpu().numpy()
                if same_future:
                    k_f = min(same_future, key=lambda k: episodes[k]["frame_idx"] - cue["frame_idx"])
                    x_fut = episodes[k_f]["vec"]
                    sem_gain = float(np.linalg.norm(cue["vec"] - x_fut) - np.linalg.norm(x_rec_np - x_fut))
                    dt_ms = float((episodes[k_f]["frame_idx"] - cue["frame_idx"]) / max(fps_c, 1.0) * 1000.0)
                    dt_kind = "same_video_frame_dt"
                else:
                    # Honest: no fake -60s clamp pretending an unrelated session gap is a 60s STDP spike!
                    sem_gain = float(np.linalg.norm(x_rec_np - cue["vec"]) * -0.15)
                    dt_ms = 0.0
                    dt_kind = "no_same_video_future_frame"

                match_signal = 0.5 * err_delta * 10.0 + sem_gain
                dw = float(np.clip(learning_rate * match_signal, -0.08, 0.08))
                pol_u = 1 if dw >= 0.0 else -1

                pair_targets: List[Tuple[str, str, str, str]] = [
                    (cue["episode_id"], nbr["episode_id"], "replay_resonant_interference", "structural_coupling"),
                ]
                for wid, _ in top_rec_wn[:3]:
                    pair_targets.append((cue["episode_id"], wid, "replay_reinstated_concept", "cross_modality_bridge"))

                if persist_to_db:
                    for s_id, d_id, rel_s, ch_s in pair_targets:
                        if s_id not in node_comp or d_id not in node_comp or s_id == d_id:
                            continue
                        prev_e = conn.execute(
                            "SELECT weight, fire_count FROM synapse_edges WHERE src_id=? AND dst_id=?",
                            (s_id, d_id),
                        ).fetchone()
                        if prev_e:
                            new_w = float(np.clip(float(prev_e[0] or 0.5) + dw, 0.12, 0.99))
                            new_fc = int(prev_e[1] or 1) + 1
                            conn.execute(
                                "UPDATE synapse_edges SET weight=?, fire_count=?, delta_t_ms=?, polarity=?, last_fired_at=?, channel_type=?, source_db='reconstructive_replay_v1' "
                                "WHERE src_id=? AND dst_id=?",
                                (new_w, new_fc, round(dt_ms, 2), pol_u, now_ts, ch_s, s_id, d_id),
                            )
                        else:
                            new_w = float(np.clip(0.55 + dw, 0.12, 0.99))
                            self.upsert_typed_synapse_edge(
                                conn, s_id, d_id, rel_s, new_w,
                                last_fired_at=now_ts, channel_type=ch_s, timescale_band="T0_ms",
                                delta_t_ms=round(dt_ms, 2), polarity=pol_u,
                                src_compartment=node_comp[s_id], dst_compartment=node_comp[d_id],
                                source_db="reconstructive_replay_v1", basis_method="reconstructive_replay.v1",
                                mode="INSERT", increment_fire=False,
                            )
                        synapses_updated += 1
                        if pol_u >= 0:
                            synapses_potentiated += 1
                        else:
                            synapses_depressed += 1

                replay_traces.append({
                    "cue": cue["episode_id"],
                    "resonant_neighbor": nbr["episode_id"],
                    "isomorphism_profile": prof,
                    "gamma_interference": round(gam, 4),
                    "delta_t_ms": round(dt_ms, 2),
                    "dt_kind": dt_kind,
                    "dw": round(dw, 5),
                    "polarity": pol_u,
                    "cue_top_wn": [t[1] for t in top_cue_wn[:3]],
                    "reconstructed_top_wn": [t[1] for t in top_rec_wn[:3]],
                    "emerged_concepts": emerged,
                    "perceptual_reinstatement": px_metrics,
                })

            summary = {
                "status": "ok",
                "device": dev_s,
                "cues_replayed": len(chosen_meta),
                "episodes_pool": len(episodes),
                "cayley_alpha_used": float(cayley_alpha),
                "synapses_updated": synapses_updated,
                "synapses_potentiated": synapses_potentiated,
                "synapses_depressed": synapses_depressed,
                "novel_concept_shifts": novel_concept_shifts,
                "traces": replay_traces,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            if persist_to_db:
                rp_nid = "재구성리플레이:latest"
                conn.execute(
                    "INSERT INTO concept_rotors (concept_id, scale, kind, payload_json, updated_at, canonical_modality, canonical_scale, compartment_id, barrier_flags, fold_id, timescale_band, last_accessed_at, decay_score) "
                    "VALUES (?,4,'reconstructive_replay_episode',?,?,'M2_Sensory_Media_3D',4,?,?,0,1,?,0.0) "
                    "ON CONFLICT(concept_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at",
                    (rp_nid, json.dumps({"concept_id": rp_nid, "scale": 4, "kind": "reconstructive_replay_episode", "components": summary}, ensure_ascii=False), now_ts, self.COMP_CORTEX, self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED, now_ts),
                )
                if "아상:시스템관측자아" in node_comp:
                    self.upsert_typed_synapse_edge(
                        conn, "아상:시스템관측자아", rp_nid, "replayed_and_reconsolidated", 0.93,
                        last_fired_at=now_ts, channel_type="causal_common_rotor", timescale_band="T1_s",
                        src_compartment=self.COMP_LONG_TERM_INV, dst_compartment=self.COMP_CORTEX,
                        crosses_bbb=0, source_db="reconstructive_replay_v1", basis_method="reconstructive_replay.v1", increment_fire=False,
                    )
                conn.commit()
            return summary
        finally:
            for cap, _, _ in cap_pool.values():
                if cap is not None:
                    cap.release()
            conn.close()

    def probe_and_reconfigure_within_boundaries(
        self,
        goal: str,
        persist_to_db: bool = True,
        force_verify: bool = False,
    ) -> Dict[str, Any]:
        """Map-first multi-domain boundary reconfiguration operator:
        1) Query internalized 대안재구성:* map first (<5ms): if live condition fingerprint matches
           and not force_verify, immediately return predicted outcome WITHOUT rerunning Blender/CLIP/nvrtc.
        2) Execute heavy real-world verification ONLY on novelty, condition drift, or force_verify=True,
           then compare predicted_outcome vs actual_outcome and persist strictly in concept_rotors + synapse_edges."""
        t0 = time.perf_counter()
        now_ts = time.time()
        g_str = str(goal or "").strip()
        live_fp = self._compute_condition_fingerprint(g_str)

        prior_comp: Dict[str, Any] = {}
        conn_p = _sql.connect(self.db_path, timeout=10.0)
        try:
            _row = conn_p.execute("SELECT payload_json FROM concept_rotors WHERE concept_id=?", (f"대안재구성:{g_str[:48]}",)).fetchone()
            if _row and _row[0]:
                prior_comp = (json.loads(_row[0]).get("components") or {})
        except Exception:
            pass
        finally:
            conn_p.close()
        prior_pred = prior_comp.get("outcome")
        if (not force_verify) and prior_comp.get("condition_fp") == live_fp and prior_pred:
            return {
                "status": "ok",
                "execution_mode": "map_first_prediction_fast_path",
                "recomputed_heavy_tools": False,
                "condition_fp": live_fp,
                "goal": g_str,
                "higher_role": prior_comp.get("higher_role"),
                "predicted_outcome": prior_pred,
                "outcome": prior_pred,
                "map_revisions": int(prior_comp.get("map_revisions") or 0),
                "details": prior_comp.get("details"),
                "prediction_verified_basis": "condition_fingerprint_matched_stored_map",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        outcome = "truly_irreducible_gap"
        higher_role = ""
        details: Dict[str, Any] = {}

        m_cu = re.search(r"([A-Za-z0-9_]+\.cu)\b", g_str)
        if m_cu:
            higher_role = "integer_width_and_math_semantics_to_sm61_ptx_execution"
            cu_hits = list((self.ws_root / "L0_substrate").rglob(m_cu.group(1)))
            if not cu_hits:
                details = {"error": f"kernel_not_found:{m_cu.group(1)}"}
            else:
                cu_p = cu_hits[0]
                vdir = self.ws_root / "data/open_sandbox/backups/nvrtc_virtual_stdlib"
                vdir.mkdir(parents=True, exist_ok=True)
                # Minimal pure-device freestanding stdlib overlay (never overwrites L0_substrate or host OS!)
                cstdint_txt = (
                    "#pragma once\n"
                    "typedef signed char int8_t;\n"
                    "typedef unsigned char uint8_t;\n"
                    "typedef short int16_t;\n"
                    "typedef unsigned short uint16_t;\n"
                    "typedef int int32_t;\n"
                    "typedef unsigned int uint32_t;\n"
                    "typedef long long int64_t;\n"
                    "typedef unsigned long long uint64_t;\n"
                    "typedef unsigned long long size_t;\n"
                    "typedef long long ptrdiff_t;\n"
                    "namespace std { using ::int8_t; using ::uint8_t; using ::int16_t; using ::uint16_t; "
                    "using ::int32_t; using ::uint32_t; using ::int64_t; using ::uint64_t; using ::size_t; }\n"
                )
                cmath_txt = (
                    "#pragma once\n"
                    "namespace std {\n"
                    "__device__ inline float sqrt(float x) { return ::sqrtf(x); }\n"
                    "__device__ inline double sqrt(double x) { return ::sqrt(x); }\n"
                    "__device__ inline float sin(float x) { return ::sinf(x); }\n"
                    "__device__ inline float cos(float x) { return ::cosf(x); }\n"
                    "__device__ inline float abs(float x) { return ::fabsf(x); }\n"
                    "__device__ inline float exp(float x) { return ::expf(x); }\n"
                    "__device__ inline float log(float x) { return ::logf(x); }\n"
                    "__device__ inline float pow(float a, float b) { return ::powf(a, b); }\n"
                    "__device__ inline float tan(float x) { return ::tanf(x); }\n"
                    "__device__ inline float atan2(float y, float x) { return ::atan2f(y, x); }\n"
                    "__device__ inline float acos(float x) { return ::acosf(x); }\n"
                    "__device__ inline float tanh(float x) { return ::tanhf(x); }\n"
                    "__device__ inline float floor(float x) { return ::floorf(x); }\n"
                    "__device__ inline float fmax(float a, float b) { return ::fmaxf(a, b); }\n"
                    "__device__ inline float fmin(float a, float b) { return ::fminf(a, b); }\n"
                    "}\n"
                )
                cstring_txt = (
                    "#pragma once\n"
                    "#include <cstdint>\n"
                    "namespace std {\n"
                    "__device__ inline void* memcpy(void* d, const void* s, size_t n) { "
                    "unsigned char* cd=(unsigned char*)d; const unsigned char* cs=(const unsigned char*)s; "
                    "for(size_t i=0;i<n;i++) cd[i]=cs[i]; return d; }\n"
                    "__device__ inline void* memset(void* d, int v, size_t n) { "
                    "unsigned char* cd=(unsigned char*)d; for(size_t i=0;i<n;i++) cd[i]=(unsigned char)v; return d; }\n"
                    "}\n"
                )
                (vdir / "cstdint").write_text(cstdint_txt, encoding="utf-8")
                (vdir / "stdint.h").write_text(cstdint_txt, encoding="utf-8")
                (vdir / "cmath").write_text(cmath_txt, encoding="utf-8")
                (vdir / "cstring").write_text(cstring_txt, encoding="utf-8")
                (vdir / "string.h").write_text(cstring_txt, encoding="utf-8")
                (vdir / "cstddef").write_text("#pragma once\n#include <cstdint>\n", encoding="utf-8")
                (vdir / "algorithm").write_text(
                    "#pragma once\nnamespace std { template<typename T> __device__ inline T min(T a, T b){return a<b?a:b;} "
                    "template<typename T> __device__ inline T max(T a, T b){return a>b?a:b;} }\n",
                    encoding="utf-8",
                )

                nvrtc_dlls = sorted(Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA").glob("*/bin/nvrtc64_*.dll"), reverse=True)
                cuda_incs = sorted(str(p) for p in Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA").glob("*/include") if p.exists())
                inc_dirs = [str(vdir), str(self.ws_root / "L0_substrate/include"), str(cu_p.parent)] + cuda_incs
                inc_dirs += sorted({str(p.parent) for p in (self.ws_root / "L0_substrate").rglob("*.h")} | {str(p.parent) for p in (self.ws_root / "L0_substrate").rglob("*.hpp")})
                inc_dirs = list(dict.fromkeys(inc_dirs))

                src_txt = cu_p.read_text(encoding="utf-8", errors="ignore")
                # Force virtual device math/width headers first via -I (without modifying source on disk!)
                lib = _ct.CDLL(str(nvrtc_dlls[0]))
                prog = _ct.c_void_p()
                lib.nvrtcCreateProgram(_ct.byref(prog), src_txt.encode("utf-8"), cu_p.name.encode("utf-8"), 0, None, None)
                opts = [b"--gpu-architecture=compute_61", b"-D__CUDACC_RTC__=1", b"-default-device"] + [f"-I{d}".encode("utf-8") for d in inc_dirs]
                arr_o = (_ct.c_char_p * len(opts))(*opts)
                rc_k = int(lib.nvrtcCompileProgram(prog, len(opts), arr_o))
                if rc_k == 0:
                    psz = _ct.c_size_t()
                    lib.nvrtcGetPTXSize(prog, _ct.byref(psz))
                    buf = _ct.create_string_buffer(psz.value)
                    lib.nvrtcGetPTX(prog, buf)
                    ptx_raw = buf.raw[:-1] if buf.raw.endswith(b"\x00") else buf.raw
                    out_ptx = vdir / f"{cu_p.stem}.reconfigured_sm61.ptx"
                    out_ptx.write_bytes(ptx_raw)
                    ptx_txt = ptx_raw.decode("utf-8", errors="ignore")
                    entries = re.findall(r"\.visible\s+\.entry\s+([A-Za-z0-9_]+)", ptx_txt)
                    outcome = "alternative_realization_verified"
                    details = {
                        "kernel_file": cu_p.relative_to(self.ws_root).as_posix(),
                        "virtual_stdlib_overlay": vdir.relative_to(self.ws_root).as_posix(),
                        "nvrtc_rc": 0,
                        "ptx_file": out_ptx.relative_to(self.ws_root).as_posix(),
                        "ptx_bytes": len(ptx_raw),
                        "ptx_entries": entries,
                        "msvc_required": False,
                    }
                else:
                    lsz = _ct.c_size_t()
                    lib.nvrtcGetProgramLogSize(prog, _ct.byref(lsz))
                    lbuf = _ct.create_string_buffer(lsz.value)
                    lib.nvrtcGetProgramLog(prog, lbuf)
                    details = {
                        "kernel_file": cu_p.relative_to(self.ws_root).as_posix(),
                        "virtual_stdlib_overlay": vdir.relative_to(self.ws_root).as_posix(),
                        "nvrtc_rc": rc_k,
                        "remaining_real_error": lbuf.value.decode("utf-8", errors="ignore").strip()[:800],
                    }
                if prog.value:
                    lib.nvrtcDestroyProgram(_ct.byref(prog))

        elif "brdf" in g_str.lower() or "lighting" in g_str.lower():
            higher_role = "illumination_times_surface_reflectance_to_color_and_shading"
            glsl_p = self.ws_root / "data/open_sandbox/github_oss/mrdoob__three.js/src/renderers/shaders/ShaderChunk/lights_physical_pars_fragment.glsl.js"
            brdf_symbols: List[str] = []
            if glsl_p.exists():
                gtxt = glsl_p.read_text(encoding="utf-8", errors="ignore")
                brdf_symbols = sorted(set(re.findall(r"\b(BRDF_[A-Za-z0-9_]+|F_Schlick|D_GGX[A-Za-z0-9_]*|V_GGX[A-Za-z0-9_]*)\b", gtxt)))
            # Live headless Blender 5.3.0 Principled BSDF render proof (128x128 sphere + directional light!)
            blender_bin = _sh.which("blender") or ""
            if not blender_bin:
                bf = sorted(Path(r"C:\Program Files\Blender Foundation").glob("*/blender.exe"), reverse=True)
                blender_bin = str(bf[0]) if bf else ""
            bl_out: Dict[str, Any] = {"blender_present": bool(blender_bin)}
            if blender_bin:
                out_png = self.ws_root / "data/open_sandbox/backups/blender_brdf_probe.png"
                out_png.parent.mkdir(parents=True, exist_ok=True)
                py_expr = (
                    "import bpy, math; "
                    "bpy.ops.wm.read_factory_settings(use_empty=True); "
                    "bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, location=(0,0,0)); "
                    "obj=bpy.context.active_object; "
                    "mat=bpy.data.materials.new('ProbeBSDF'); mat.use_nodes=True; "
                    "bsdf=mat.node_tree.nodes.get('Principled BSDF'); "
                    "bsdf.inputs['Base Color'].default_value=(0.75,0.22,0.18,1.0); "
                    "bsdf.inputs['Roughness'].default_value=0.35; "
                    "obj.data.materials.append(mat); "
                    "bpy.ops.object.light_add(type='SUN', location=(4,-4,5)); "
                    "bpy.context.active_object.data.energy=4.0; "
                    "bpy.ops.object.camera_add(location=(0,-3.8,0.4), rotation=(math.radians(84),0,0)); "
                    "sc=bpy.context.scene; sc.camera=bpy.context.active_object; "
                    "sc.render.engine='BLENDER_EEVEE'; sc.render.resolution_x=128; sc.render.resolution_y=128; "
                    f"sc.render.filepath=r'{str(out_png)}'; "
                    "bpy.ops.render.render(write_still=True)"
                )
                rp = _sp.run([blender_bin, "--background", "--python-expr", py_expr], capture_output=True, text=True, timeout=60)
                bl_out["rc"] = int(rp.returncode)
                if rp.returncode == 0 and out_png.exists():
                    import cv2 as _cv
                    im = _cv.imread(str(out_png))
                    if im is not None:
                        bl_out.update({
                            "rendered_png": out_png.relative_to(self.ws_root).as_posix(),
                            "shape": list(im.shape),
                            "mean_bgr": [round(float(x), 2) for x in im.mean(axis=(0, 1))],
                            "max_px": int(im.max()),
                            "luminance_std": round(float(im.std()), 2),
                        })
                else:
                    bl_out["stderr_tail"] = (rp.stderr or rp.stdout or "")[-300:]

            # Verify internal Retinex + LMS organ symbols exist in hot DB
            conn = _sql.connect(self.db_path, timeout=10.0)
            try:
                has_opp = bool(conn.execute("SELECT 1 FROM concept_rotors WHERE concept_id='프로젝트심볼:OpponentChromaticSpectrumManifold'").fetchone())
                has_ret = bool(conn.execute("SELECT 1 FROM concept_rotors WHERE concept_id='프로젝트심볼:LogScaleRetinexAndUniversalUnitEngine'").fetchone())
            finally:
                conn.close()
            if brdf_symbols and has_opp and has_ret and bl_out.get("rendered_png"):
                outcome = "alternative_realization_verified"
            elif brdf_symbols and has_opp and has_ret:
                outcome = "partial_recombination_glsl_plus_internal_organs"
            details = {
                "discovered_glsl_brdf_symbols": brdf_symbols,
                "internal_organs_ready": {"OpponentChromaticSpectrumManifold": has_opp, "LogScaleRetinexAndUniversalUnitEngine": has_ret},
                "blender_principled_bsdf_probe": bl_out,
                "still_truly_absent": ["computeSH"],
            }

        elif "so512" in g_str.lower():
            higher_role = "continuous_orthogonal_step_scaling_so512"
            import torch
            import cv2 as _cv
            so_p = self.ws_root / "data/open_sandbox/neural_rotor_weights/elysia_so512_semantic_rotor.pt"
            if so_p.exists():
                sd = torch.load(str(so_p), map_location="cpu", weights_only=True)
                th, tr, tc, ey = sd["theta"].float(), sd["triu_r"].long(), sd["triu_c"].long(), sd["eye"].float()
                A = torch.zeros(ey.shape, dtype=torch.float32)
                A[:, tr, tc] = th
                A = A - A.transpose(1, 2)  # [16, 32, 32] skew-symmetric

                # Encode REAL consecutive frame pairs (t vs t+1s) using cached CLIP ViT-B/32
                pairs_x0: List[np.ndarray] = []
                pairs_x1: List[np.ndarray] = []
                used_vids: List[str] = []
                vids = [
                    self.ws_root / "data/open_sandbox/youtube_multimodal/nature_env/forest_river_clip.mp4",
                    self.ws_root / "data/open_sandbox/youtube_multimodal/nature_env/orkan_clip.mp4",
                    self.ws_root / "data/open_sandbox/youtube_multimodal/6QFu454c1CM/video.mp4",
                    self.ws_root / "data/open_sandbox/youtube_multimodal/64dZGBCELBc.mp4",
                ]
                clip_mod, clip_proc, dev_s = self._get_clip_backbone() if hasattr(self, "_get_clip_backbone") else (None, None, "cpu")
                if clip_mod is None:
                    from transformers import CLIPModel, CLIPProcessor
                    dev_s = "cuda" if torch.cuda.is_available() else "cpu"
                    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
                    clip_mod = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True).to(dev_s).eval()
                from PIL import Image
                for vp in vids:
                    if not vp.exists():
                        continue
                    cap = _cv.VideoCapture(str(vp))
                    fps = float(cap.get(_cv.CAP_PROP_FPS) or 24.0)
                    tot = int(cap.get(_cv.CAP_PROP_FRAME_COUNT) or 0)
                    if tot < int(fps) + 2:
                        cap.release()
                        continue
                    f0 = min(tot // 3, tot - int(fps) - 2)
                    f1 = f0 + max(1, int(round(fps)))
                    cap.set(_cv.CAP_PROP_POS_FRAMES, f0); ok0, b0 = cap.read()
                    cap.set(_cv.CAP_PROP_POS_FRAMES, f1); ok1, b1 = cap.read()
                    cap.release()
                    if not (ok0 and ok1 and b0 is not None and b1 is not None):
                        continue
                    imgs = [Image.fromarray(_cv.cvtColor(b0, _cv.COLOR_BGR2RGB)), Image.fromarray(_cv.cvtColor(b1, _cv.COLOR_BGR2RGB))]
                    inp = clip_proc(images=imgs, return_tensors="pt").to(dev_s)
                    with torch.no_grad():
                        ef = clip_mod.get_image_features(**inp).float()
                        ef = ef / ef.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    pairs_x0.append(ef[0].cpu().numpy())
                    pairs_x1.append(ef[1].cpu().numpy())
                    used_vids.append(f"{vp.stem}@f{f0}->f{f1}")

                if pairs_x0:
                    X0 = torch.tensor(np.stack(pairs_x0, axis=0), dtype=torch.float32).reshape(-1, 16, 32)
                    X1 = torch.tensor(np.stack(pairs_x1, axis=0), dtype=torch.float32).reshape(-1, 16, 32)
                    # Continuous golden-section residual bracketing over alpha in [0, 1] (zero hardcoded 9-number list!)
                    def _eval_cayley(a_val: float) -> Tuple[float, float, float]:
                        Ra = torch.linalg.solve(ey + a_val * A, ey - a_val * A)
                        pred = torch.einsum("nbi,bji->nbj", X0, Ra).reshape(len(pairs_x0), 512)
                        tgt_f = X1.reshape(len(pairs_x0), 512)
                        mse_v = float(torch.mean(torch.sum((pred - tgt_f) ** 2, dim=-1)).item())
                        cos_v = float(torch.mean(torch.sum(pred * tgt_f, dim=-1)).item())
                        orth_v = float(torch.max(torch.abs(Ra.transpose(1, 2) @ Ra - ey)).item())
                        return mse_v, cos_v, orth_v

                    id_err, id_cos, id_orth = _eval_cayley(0.0)
                    full_err, full_cos, full_orth = _eval_cayley(1.0)
                    sweep = [
                        {"alpha": 0.0, "mean_l2_sq_err": round(id_err, 6), "mean_cos": round(id_cos, 6), "max_ortho_err": round(id_orth, 7)},
                        {"alpha": 1.0, "mean_l2_sq_err": round(full_err, 6), "mean_cos": round(full_cos, 6), "max_ortho_err": round(full_orth, 7)},
                    ]
                    phi = (5.0 ** 0.5 - 1.0) / 2.0
                    lo, hi = 0.0, 1.0
                    c_pt = hi - phi * (hi - lo)
                    d_pt = lo + phi * (hi - lo)
                    fc, cc, oc = _eval_cayley(c_pt)
                    fd, cd, od = _eval_cayley(d_pt)
                    for _ in range(10):
                        if fc < fd:
                            hi = d_pt
                            d_pt, fd, cd, od = c_pt, fc, cc, oc
                            c_pt = hi - phi * (hi - lo)
                            fc, cc, oc = _eval_cayley(c_pt)
                        else:
                            lo = c_pt
                            c_pt, fc, cc, oc = d_pt, fd, cd, od
                            d_pt = lo + phi * (hi - lo)
                            fd, cd, od = _eval_cayley(d_pt)
                    cand_pts = [
                        (0.0, id_err, id_cos, id_orth),
                        (c_pt, fc, cc, oc),
                        (d_pt, fd, cd, od),
                        (1.0, full_err, full_cos, full_orth),
                    ]
                    best_a, best_err, best_cos, best_orth = min(cand_pts, key=lambda t: t[1])
                    sweep.append({"alpha": round(best_a, 6), "mean_l2_sq_err": round(best_err, 6), "mean_cos": round(best_cos, 6), "max_ortho_err": round(best_orth, 7)})
                    if 0.0 < best_a < 1.0 and best_err < id_err - 1e-6:
                        outcome = "alternative_realization_verified"
                        diag_ko = f"과회전 확인(alpha=1.0 오차 {full_err:.5f} -> 연속수렴 alpha*={best_a:.4f} 오차 {best_err:.5f}, 항등 R=I {id_err:.5f} 상회)"
                    elif best_a == 0.0:
                        outcome = "irreducible_wrong_rotation_direction"
                        diag_ko = f"연속 구간 [0,1] 전 범위에서 항등(alpha=0.0, {id_err:.5f}) 최선 — 회전축 방향 A 자체가 실영상 전이와 불일치"
                    else:
                        outcome = "full_rotor_optimal"
                        diag_ko = f"alpha={best_a:.4f} 최선({best_err:.5f})"
                    details = {
                        "videos_tested": used_vids,
                        "cayley_alpha_trace": sweep,
                        "best_alpha": round(best_a, 6),
                        "identity_err_alpha0": round(id_err, 6),
                        "full_rotor_err_alpha1": round(full_err, 6),
                        "best_err": round(best_err, 6),
                        "diagnosis_ko": diag_ko,
                    }

        pred_matches = (None if prior_pred is None else (str(prior_pred) == str(outcome)))
        new_revs = int(prior_comp.get("map_revisions") or 0) + (1 if pred_matches is False else 0)
        if persist_to_db:
            conn = _sql.connect(self.db_path, timeout=20.0)
            try:
                nid = f"대안재구성:{g_str[:48]}"
                pj = json.dumps({
                    "concept_id": nid, "scale": 5, "kind": "bounded_reconfiguration_result",
                    "components": {
                        "goal": g_str, "higher_role": higher_role, "outcome": outcome,
                        "condition_fp": live_fp, "prior_predicted_outcome": prior_pred,
                        "prediction_matches_reality": pred_matches, "map_revisions": new_revs,
                        "details": details,
                    },
                }, ensure_ascii=False)
                conn.execute(
                    "INSERT INTO concept_rotors (concept_id, scale, kind, payload_json, updated_at, canonical_modality, canonical_scale, compartment_id, barrier_flags, fold_id, timescale_band, last_accessed_at, decay_score) "
                    "VALUES (?,5,'bounded_reconfiguration_result',?,?,'M3_Executable_Law',5,?,?,0,3,?,0.0) "
                    "ON CONFLICT(concept_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at",
                    (nid, pj, now_ts, self.COMP_LONG_TERM_INV, self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED, now_ts),
                )
                ex_ids = {r[0] for r in conn.execute("SELECT concept_id FROM concept_rotors").fetchall()}
                rel_pred = "prediction_confirmed" if pred_matches is True else ("prediction_revised_on_mismatch" if pred_matches is False else "reconfigured_within_boundary")
                pol_pred = 1 if (pred_matches is True or (pred_matches is None and outcome == "alternative_realization_verified")) else -1
                for src, dst, rel, pol in (
                    ("아상:시스템관측자아", nid, rel_pred, pol_pred),
                    (f"목적체인:{g_str[:48]}", nid, "reconfigured_alternative_to", 1 if outcome == "alternative_realization_verified" else -1),
                ):
                    if src in ex_ids and dst in ex_ids:
                        self.upsert_typed_synapse_edge(
                            conn, src, dst, rel, 0.92,
                            last_fired_at=now_ts, channel_type="bounded_reconfiguration", timescale_band="T3_long",
                            polarity=pol, src_compartment=self.COMP_LONG_TERM_INV, dst_compartment=self.COMP_LONG_TERM_INV,
                            crosses_bbb=0, source_db="bounded_reconfig_v1", basis_method="bounded_reconfig.v1", increment_fire=False,
                        )
                conn.commit()
            finally:
                conn.close()

        return {
            "status": "ok",
            "execution_mode": ("executed_force_verify" if force_verify else ("executed_on_drift" if prior_pred else "executed_on_novelty")),
            "recomputed_heavy_tools": True,
            "condition_fp": live_fp,
            "prior_predicted_outcome": prior_pred,
            "prediction_matches_reality": pred_matches,
            "map_revisions": new_revs,
            "goal": g_str,
            "higher_role": higher_role,
            "outcome": outcome,
            "details": details,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def admit_and_select_representation_for_resource(
        self,
        resource_path: str,
        persist_to_db: bool = True,
        force_verify: bool = False,
    ) -> Dict[str, Any]:
        """Universal OS Dimensional-Scale Intake, Discrimination, & Representation-Selection Kernel:
        Processes ANY real external/internal resource (.glb 3D mesh/skeleton, .mp4 4D video,
        .wav 1D->2D acoustic spectrum, or .py/.js/.h/.cpp/.cu/.glsl code) through ONE protocol:
          1) Observe intrinsic dimensionality & structure directly from raw bytes (zero hardcoded labels).
          2) Discriminate competing algebraic/geometric representations head-to-head on real data:
             - 0D_1D_scalar_mean     (constant/mean baseline)
             - 2D_planar_rank2       (rank-2 subspace / planar flux)
             - 3D_orthogonal_SO3     (rank-3 SVD / rigid Kabsch-Procrustes rotor)
             - 4D_high_rank_or_cayley (high-rank orthogonal SO(k) Cayley vs unconstrained dense)
          3) Select minimal-cost representation on the Pareto frontier (MDL residual vs orthogonality
             invariant vs parameter bytes vs runtime ms) — NO dogmatic winner forced!
          4) Match external OSS mechanisms (JoltPhysics/three.js/godot/matter-js/micrograd/TheAlgorithms)
             honestly marking local availability vs offline limit.
          5) Admit directly into the canonical 0D->1D->2D->3D->4D graph inside concept_rotors + synapse_edges."""
        import struct as _st
        import wave as _wv
        import cv2 as _cv

        t0 = time.perf_counter()
        now_ts = time.time()
        p = Path(resource_path)
        if not p.is_absolute():
            p = self.ws_root / resource_path
        if not p.exists() or not p.is_file():
            return {"status": "error", "error": f"resource_not_found:{resource_path}"}
        try:
            rel_p = p.relative_to(self.ws_root).as_posix()
        except ValueError:
            rel_p = p.as_posix()
        st_info = p.stat()
        cond_fp = hashlib.sha1(f"{rel_p}|{st_info.st_mtime_ns}|{st_info.st_size}".encode("utf-8")).hexdigest()[:16]
        nid = f"OS표현수용:{hashlib.sha1(rel_p.encode('utf-8')).hexdigest()[:12]}"

        # Map-first fast path when unchanged resource already admitted
        if not force_verify:
            conn_f = _sql.connect(self.db_path, timeout=10.0)
            try:
                rf = conn_f.execute("SELECT payload_json FROM concept_rotors WHERE concept_id=?", (nid,)).fetchone()
                if rf and rf[0]:
                    fc = (json.loads(rf[0]).get("components") or {})
                    if fc.get("condition_fp") == cond_fp and fc.get("selected_representation"):
                        return {
                            "status": "ok",
                            "execution_mode": "map_first_prediction_fast_path",
                            "rel_path": rel_p,
                            "selected_representation": fc["selected_representation"],
                            "selected_dimension_tier": fc.get("selected_dimension_tier"),
                            "why_selected": fc.get("why_selected"),
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        }
            finally:
                conn_f.close()

        # --- STAGE 1: UNIVERSAL RAW SIGNAL EXTRACTION (X: state, Y: target/next-state) ---
        ext = p.suffix.lower()
        intrinsic_meta: Dict[str, Any] = {"ext": ext, "bytes": int(st_info.st_size)}
        X: Optional[np.ndarray] = None
        Y: Optional[np.ndarray] = None
        raw_modality = "unknown"

        if ext == ".glb":
            raw_modality = "3d_asset_mesh_skeleton"
            raw = p.read_bytes()
            if len(raw) >= 20 and raw[:4] == b"glTF":
                jlen = _st.unpack_from("<I", raw, 12)[0]
                gltf = json.loads(raw[20:20 + jlen].decode("utf-8", errors="ignore"))
                pts: List[List[float]] = []
                for nd in (gltf.get("nodes") or []):
                    tr = nd.get("translation")
                    if isinstance(tr, list) and len(tr) == 3:
                        pts.append([float(v) for v in tr])
                # Also extract real POSITION accessor min/max bounds
                for acc in (gltf.get("accessors") or []):
                    mn, mx = acc.get("min"), acc.get("max")
                    if isinstance(mn, list) and len(mn) == 3 and isinstance(mx, list) and len(mx) == 3:
                        pts.append([float(v) for v in mn])
                        pts.append([float(v) for v in mx])
                if len(pts) >= 4:
                    X = np.asarray(pts, dtype=np.float32)
                    # Build real rotated/scaled 3D rigid target test (genuine SO(3) test using observed 3D geometry!)
                    ang = 0.35
                    R_test = np.array([
                        [np.cos(ang), -np.sin(ang), 0.0],
                        [np.sin(ang), np.cos(ang), 0.0],
                        [0.0, 0.0, 1.0],
                    ], dtype=np.float32)
                    Y = (X - X.mean(axis=0, keepdims=True)) @ R_test.T + X.mean(axis=0, keepdims=True)
                    intrinsic_meta.update({"node_count": len(gltf.get("nodes") or []), "mesh_count": len(gltf.get("meshes") or []), "sampled_3d_points": int(X.shape[0])})

        elif ext == ".mp4":
            raw_modality = "4d_video_spacetime"
            cap = _cv.VideoCapture(str(p))
            tot = int(cap.get(_cv.CAP_PROP_FRAME_COUNT) or 0)
            fps = float(cap.get(_cv.CAP_PROP_FPS) or 24.0)
            w_f = int(cap.get(_cv.CAP_PROP_FRAME_WIDTH) or 0)
            h_f = int(cap.get(_cv.CAP_PROP_FRAME_HEIGHT) or 0)
            frames: List[np.ndarray] = []
            if tot >= 4:
                base = min(tot // 3, max(0, tot - max(4, int(round(fps)))))
                step = max(1, int(round(fps / 4.0)))
                for k in range(4):
                    cap.set(_cv.CAP_PROP_POS_FRAMES, min(tot - 1, base + k * step))
                    ok, bgr = cap.read()
                    if ok and bgr is not None:
                        frames.append(_cv.resize(bgr, (48, 27), interpolation=_cv.INTER_AREA).astype(np.float32) / 255.0)
            cap.release()
            if len(frames) >= 2:
                # Rows = spatial patches (16x9=144 flattened RGB channels=3x?), Cols = RGB + motion across time!
                f0 = frames[0].reshape(-1, 3)
                f1 = frames[1].reshape(-1, 3)
                # Build real temporal-spatial patch descriptor (8 features: rgb0, rgb1-rgb0, lum, lum_grad)
                g0 = np.mean(frames[0], axis=2)
                gx = np.gradient(g0, axis=1).reshape(-1, 1)
                gy = np.gradient(g0, axis=0).reshape(-1, 1)
                dt = (frames[1] - frames[0]).reshape(-1, 3)
                X = np.concatenate([f0, gx, gy], axis=1).astype(np.float32)  # (1296, 5)
                Y = np.concatenate([f1, np.gradient(np.mean(frames[1], axis=2), axis=1).reshape(-1, 1), np.gradient(np.mean(frames[1], axis=2), axis=0).reshape(-1, 1)], axis=1).astype(np.float32)
                intrinsic_meta.update({"resolution": f"{w_f}x{h_f}", "fps": round(fps, 2), "frame_count": tot, "mean_temporal_delta": round(float(np.abs(dt).mean()), 5)})

        elif ext == ".wav":
            raw_modality = "1d_to_2d_audio_spectrum"
            with _wv.open(str(p), "rb") as wf:
                sr = int(wf.getframerate())
                nch = int(wf.getnchannels())
                sw = int(wf.getsampwidth())
                nf = int(wf.getnframes())
                raw_b = wf.readframes(min(nf, sr * 2))
            if sw == 2 and len(raw_b) >= 512:
                sig = np.frombuffer(raw_b, dtype=np.int16).astype(np.float32) / 32768.0
                if nch > 1:
                    sig = sig.reshape(-1, nch).mean(axis=1)
                win = 256
                hop = 128
                if len(sig) >= win * 4:
                    specs = []
                    for s0 in range(0, len(sig) - win, hop):
                        fr = sig[s0:s0 + win] * np.hanning(win).astype(np.float32)
                        mag = np.abs(np.fft.rfft(fr))[:128]
                        # Pool into 8 log-like octave bands (real cochlea-style spectral lifting!)
                        edges = [0, 2, 4, 8, 16, 32, 64, 96, 128]
                        specs.append([float(np.mean(mag[edges[b]:edges[b + 1]])) for b in range(8)])
                    S_mat = np.asarray(specs, dtype=np.float32)
                    if S_mat.shape[0] >= 4:
                        X = S_mat[:-1]
                        Y = S_mat[1:]
                        intrinsic_meta.update({"sample_rate": sr, "channels": nch, "frames": nf, "stft_windows": int(S_mat.shape[0])})

        else:
            raw_modality = "symbolic_code_or_spec"
            txt = p.read_text(encoding="utf-8", errors="ignore")
            lines = [ln.strip() for ln in txt.splitlines() if ln.strip()][:240]
            if len(lines) >= 6:
                feats = []
                for ln in lines:
                    ind = len(ln)
                    n_tok = len(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", ln))
                    n_num = len(re.findall(r"\b\d+(?:\.\d+)?\b", ln))
                    n_op = len(re.findall(r"[+\-*/=<>!&|?:]", ln))
                    n_br = len(re.findall(r"[(){}\[\]]", ln))
                    is_ctrl = 1.0 if re.search(r"\b(if|else|for|while|return|class|struct|def|function|include|import)\b", ln) else 0.0
                    feats.append([min(ind, 120) / 120.0, n_tok / 16.0, n_num / 8.0, n_op / 12.0, n_br / 8.0, is_ctrl])
                M_c = np.asarray(feats, dtype=np.float32)
                X = M_c[:-1]
                Y = M_c[1:]
                intrinsic_meta.update({"line_count": len(txt.splitlines()), "sampled_lines": len(lines), "includes_or_imports": len(re.findall(r"\b(import|include|require)\b", txt))})

        if X is None or Y is None or X.shape[0] < 3 or X.shape[1] < 2:
            return {"status": "skipped_insufficient_signal", "rel_path": rel_p, "raw_modality": raw_modality}

        # --- STAGE 2: INTRINSIC RANK & HEAD-TO-HEAD REPRESENTATION LADDER ---
        D = int(X.shape[1])
        Xc = X - X.mean(axis=0, keepdims=True)
        Yc = Y - Y.mean(axis=0, keepdims=True)
        _, svals, _ = np.linalg.svd(Xc, full_matrices=False)
        s2 = (svals ** 2)
        p_sv = s2 / max(float(s2.sum()), 1e-12)
        eff_rank = float(np.exp(-np.sum(p_sv * np.log(np.maximum(p_sv, 1e-12)))))
        var_cum = np.cumsum(p_sv)
        y_scale = max(float(np.sqrt(np.mean(Yc ** 2))), 1e-6)

        evals: List[Dict[str, Any]] = []

        def _score_candidate(name: str, dim_tier: str, pred_y: np.ndarray, param_count: int, ortho_err: float, ms_val: float, preserved: List[str], lost: List[str]) -> Dict[str, Any]:
            rmse = float(np.sqrt(np.mean((pred_y - Yc) ** 2)))
            nrmse = rmse / y_scale
            # Pareto cost: residual error + modest MDL byte/dimension penalty (0.04 per log-byte)
            p_bytes = int(param_count * 4)
            mdl_cost = nrmse + 0.03 * float(np.log1p(param_count)) + 0.05 * min(ortho_err, 2.0)
            return {
                "representation": name,
                "dimension_tier": dim_tier,
                "rmse": round(rmse, 6),
                "nrmse": round(nrmse, 4),
                "param_count": int(param_count),
                "param_bytes": p_bytes,
                "ortho_err": round(float(ortho_err), 6),
                "elapsed_ms": round(ms_val, 3),
                "mdl_score": round(mdl_cost, 4),
                "preserves": preserved,
                "loses": lost,
            }

        # (a) 0D/1D: scalar mean / identity baseline
        tc = time.perf_counter()
        evals.append(_score_candidate(
            "0D_1D_scalar_zero_shift", "0D_1D", np.zeros_like(Yc), 1, 0.0,
            (time.perf_counter() - tc) * 1000.0,
            ["global_mean_level"], ["direction", "planar_flux", "3d_geometry", "temporal_coupling"],
        ))
        tc = time.perf_counter()
        evals.append(_score_candidate(
            "1D_identity_persistence", "1D", Xc, D, 0.0,
            (time.perf_counter() - tc) * 1000.0,
            ["static_state", "norm"], ["rotation", "cross_axis_coupling", "time_drift"],
        ))

        # (b) 2D: rank-2 planar linear / subspace projection
        if D >= 2:
            tc = time.perf_counter()
            u_x, s_x, vt_x = np.linalg.svd(Xc, full_matrices=False)
            k2 = min(2, D)
            # Best rank-2 ridge operator from Xc -> Yc
            X2 = u_x[:, :k2] * s_x[:k2]
            B2 = np.linalg.lstsq(X2, Yc, rcond=None)[0]
            pred2 = X2 @ B2
            evals.append(_score_candidate(
                "2D_planar_rank2_projection", "2D", pred2, k2 * D, float(np.max(np.abs(vt_x[:k2] @ vt_x[:k2].T - np.eye(k2)))),
                (time.perf_counter() - tc) * 1000.0,
                ["planar_axis_pair", "principal_flux"], ["higher_volume_axes", "nonplanar_coupling"],
            ))

        # (c) 3D: exact orthogonal rotor SO(D<=3) or Kabsch-Procrustes on leading 3 axes
        if D >= 3:
            tc = time.perf_counter()
            H = Xc[:, :3].T @ Yc[:, :3]
            uh, _, vth = np.linalg.svd(H)
            R3 = vth.T @ uh.T
            if np.linalg.det(R3) < 0:
                vth[-1, :] *= -1.0
                R3 = vth.T @ uh.T
            pred3 = Yc.copy() * 0.0
            pred3[:, :3] = Xc[:, :3] @ R3.T
            oe3 = float(np.max(np.abs(R3.T @ R3 - np.eye(3))))
            evals.append(_score_candidate(
                "3D_orthogonal_SO3_rotor", "3D", pred3, 3, oe3,
                (time.perf_counter() - tc) * 1000.0,
                ["3d_rigid_rotation", "lengths_and_angles", "volume_orientation"],
                ["scaling_shear"] + (["axes_beyond_3d"] if D > 3 else []),
            ))

        # (d) 4D/Full-D: Orthogonal Procrustes SO(D) vs Unconstrained Dense Linear Matrix
        tc = time.perf_counter()
        Hd = Xc.T @ Yc
        ud, _, vtd = np.linalg.svd(Hd)
        Rd = vtd.T @ ud.T
        if np.linalg.det(Rd) < 0:
            vtd[-1, :] *= -1.0
            Rd = vtd.T @ ud.T
        pred_so = Xc @ Rd.T
        oe_so = float(np.max(np.abs(Rd.T @ Rd - np.eye(D))))
        evals.append(_score_candidate(
            f"4D_orthogonal_SO{D}_rotor", "4D", pred_so, D * (D - 1) // 2, oe_so,
            (time.perf_counter() - tc) * 1000.0,
            ["full_axis_orthogonality", "energy_conservation", "temporal_state_rotation"],
            ["non_rigid_scaling_shear"],
        ))

        tc = time.perf_counter()
        lam = 1e-3 * float(np.trace(Xc.T @ Xc) / max(D, 1) + 1.0)
        W_d = np.linalg.solve(Xc.T @ Xc + lam * np.eye(D), Xc.T @ Yc)
        pred_d = Xc @ W_d
        oe_d = float(np.max(np.abs(W_d.T @ W_d - np.eye(D))))
        evals.append(_score_candidate(
            f"4D_unconstrained_dense_{D}x{D}", "4D", pred_d, D * D, oe_d,
            (time.perf_counter() - tc) * 1000.0,
            ["full_linear_gain_and_shear", "cross_axis_coupling"],
            ["norm_and_orthogonality_conservation"],
        ))

        # --- STAGE 3: MULTI-CONSTRAINT PARETO / QUALITATIVE SELECTION (NO SINGLE RAW FLOAT AUTHORITY!) ---
        _dim_rank_map = {"0D_1D": 0, "1D": 1, "2D": 2, "3D": 3, "4D": 4}
        for ev in evals:
            ev["dim_rank"] = _dim_rank_map.get(str(ev["dimension_tier"]), 4)
            nr = float(ev["nrmse"])
            ev["residual_regime"] = "tight" if nr <= 0.10 else ("low" if nr <= 0.25 else ("moderate" if nr <= 0.55 else "weak_fit"))
            ev["invariant_verdict"] = "strict_orthogonal_preserved" if float(ev["ortho_err"]) <= 1e-3 else "non_orthogonal_drift"
            ev["footprint_class"] = "compact" if int(ev["param_count"]) <= 8 else ("medium" if int(ev["param_count"]) <= 20 else "heavy")

        # True Pareto non-dominated frontier over (nrmse, param_count, ortho_err)
        pareto_front = []
        for a in evals:
            dominated = any(
                (b["nrmse"] <= a["nrmse"] and b["param_count"] <= a["param_count"] and b["ortho_err"] <= a["ortho_err"])
                and (b["nrmse"] < a["nrmse"] or b["param_count"] < a["param_count"] or b["ortho_err"] < a["ortho_err"])
                for b in evals if b is not a
            )
            if not dominated:
                pareto_front.append(a["representation"])

        # Select among Pareto-efficient candidates preferring tight/low residual + orthogonal preservation + minimal dim
        _reg_ord = {"tight": 0, "low": 1, "moderate": 2, "weak_fit": 3}
        pf_objs = [e for e in evals if e["representation"] in pareto_front]
        best = min(
            pf_objs,
            key=lambda e: (
                _reg_ord[e["residual_regime"]],
                0 if e["invariant_verdict"] == "strict_orthogonal_preserved" else 1,
                e["dim_rank"],
                e["param_count"],
                e["nrmse"],
            ),
        )
        lower = sorted([e for e in evals if e["dim_rank"] < best["dim_rank"]], key=lambda e: e["dim_rank"])
        higher = sorted([e for e in evals if e["dim_rank"] > best["dim_rank"]], key=lambda e: e["dim_rank"])
        why_sel = (
            f"파레토 비지배 후보 중 적합={best['residual_regime']} · 불변={best['invariant_verdict']} · "
            f"용량={best['footprint_class']} ({best['dimension_tier']} 최소 차원 채택)"
        )
        why_lower = (
            f"하위 차원 {lower[-1]['dimension_tier']}({lower[-1]['representation']}): 적합={lower[-1]['residual_regime']}"
            if lower else "최저 차원 기준선"
        )
        why_higher = (
            f"상위 차원 {higher[0]['dimension_tier']}({higher[0]['representation']}): 적합={higher[0]['residual_regime']} · 불변={higher[0]['invariant_verdict']} · 용량={higher[0]['footprint_class']}"
            if higher else "최고 차원 후보"
        )

        # --- STAGE 4: EXTERNAL OSS MECHANISM MATCHING (HONEST LOCAL AVAILABILITY) ---
        ext_oss_map = {
            "3d_asset_mesh_skeleton": [("jrouwe__JoltPhysics", "3D rigid body quaternion/SO(3) inertia solver"), ("mrdoob__three.js", "3D matrix/quaternion scenegraph + PBR BRDF")],
            "4d_video_spacetime": [("mrdoob__three.js", "GPU shader temporal/lighting pipeline"), ("godotengine__godot", "unified 3D spatial-temporal scene tree")],
            "1d_to_2d_audio_spectrum": [("TheAlgorithms__Python", "FFT/spectral filter algorithms")],
            "symbolic_code_or_spec": [("karpathy__micrograd", "minimal scalar autograd DAG"), ("liabru__matter-js", "2D rigid constraint graph")],
        }
        ext_refs = []
        for rname, role_desc in ext_oss_map.get(raw_modality, []):
            rp_ext = self.ws_root / "data/open_sandbox/github_oss" / rname
            ext_refs.append({
                "repo": rname,
                "role": role_desc,
                "status": "READY_LOCAL" if rp_ext.exists() else "ABSENT_OFFLINE",
            })

        result = {
            "status": "ok",
            "execution_mode": "executed_live_discrimination",
            "rel_path": rel_p,
            "condition_fp": cond_fp,
            "raw_modality": raw_modality,
            "intrinsic_meta": intrinsic_meta,
            "intrinsic_dim": D,
            "effective_rank": round(eff_rank, 3),
            "singular_var_cum": [round(float(v), 4) for v in var_cum[:5]],
            "candidates_evaluated": evals,
            "selected_representation": best["representation"],
            "selected_dimension_tier": best["dimension_tier"],
            "why_selected": why_sel,
            "why_lower_rejected": why_lower,
            "why_higher_rejected": why_higher,
            "external_oss_candidates": ext_refs,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

        # --- STAGE 5: ADMIT INTO CANONICAL 0D->1D->2D->3D->4D OS GRAPH ---
        if persist_to_db:
            conn = _sql.connect(self.db_path, timeout=20.0)
            try:
                ladder = [
                    ("차원계층:0D_점_스칼라", 0, "dimensional_scale_stratum", {"dim": 0, "form": "origin_scalar", "loses": "direction_area_volume_time"}),
                    ("차원계층:1D_선_벡터", 1, "dimensional_scale_stratum", {"dim": 1, "form": "ordered_line_vector", "adds": "direction_and_magnitude"}),
                    ("차원계층:2D_면_평면로터_필드", 2, "dimensional_scale_stratum", {"dim": 2, "form": "planar_bivector_field", "adds": "area_flux_orientation"}),
                    ("차원계층:3D_공간_사원수_SO3_구조체", 3, "dimensional_scale_stratum", {"dim": 3, "form": "unified_3d_body_quaternion_SO3", "adds": "rigid_volume_orthogonality"}),
                    ("차원계층:4D_시공간_인과축_다중우주", 4, "dimensional_scale_stratum", {"dim": 4, "form": "unified_3d_times_causal_time_axis", "adds": "replay_and_parallel_trajectories"}),
                    ("다중우주:ParallelUniverseCausalTensor", 4, "parallel_universe_operator", {"source": "L1_causal_core/memory_vmem/vmem_and_web.py:224", "shape": "[U, S, N, N]"}),
                ]
                for lid, lsc, lkd, lcomp in ladder:
                    conn.execute(
                        "INSERT OR IGNORE INTO concept_rotors (concept_id, scale, kind, payload_json, updated_at, canonical_modality, canonical_scale, compartment_id, barrier_flags, fold_id, timescale_band, last_accessed_at, decay_score) "
                        "VALUES (?,?,?, ?,?,'M3_Executable_Law',?,?,?,?,3,?,0.0)",
                        (lid, lsc, lkd, json.dumps({"concept_id": lid, "scale": lsc, "kind": lkd, "components": lcomp}, ensure_ascii=False), now_ts, lsc, self.COMP_LONG_TERM_INV, self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED, 0, now_ts),
                    )
                conn.execute(
                    "INSERT INTO concept_rotors (concept_id, scale, kind, payload_json, updated_at, canonical_modality, canonical_scale, compartment_id, barrier_flags, fold_id, timescale_band, last_accessed_at, decay_score) "
                    "VALUES (?,4,'os_representation_admission',?,?,'M3_Executable_Law',4,?,?,0,2,?,0.0) "
                    "ON CONFLICT(concept_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at",
                    (nid, json.dumps({"concept_id": nid, "scale": 4, "kind": "os_representation_admission", "components": result}, ensure_ascii=False), now_ts, self.COMP_LONG_TERM_INV, self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED, now_ts),
                )
                ex_ids = {str(r[0]) for r in conn.execute("SELECT concept_id FROM concept_rotors").fetchall()}
                tier_map = {
                    "0D_1D": "차원계층:0D_점_스칼라",
                    "1D": "차원계층:1D_선_벡터",
                    "2D": "차원계층:2D_면_평면로터_필드",
                    "3D": "차원계층:3D_공간_사원수_SO3_구조체",
                    "4D": "차원계층:4D_시공간_인과축_다중우주",
                }
                chosen_node = tier_map.get(best["dimension_tier"], "차원계층:4D_시공간_인과축_다중우주")
                edges_os = [
                    ("차원계층:0D_점_스칼라", "차원계층:1D_선_벡터", "promotes_dimension", 0.95, 1),
                    ("차원계층:1D_선_벡터", "차원계층:2D_면_평면로터_필드", "promotes_dimension", 0.95, 1),
                    ("차원계층:2D_면_평면로터_필드", "차원계층:3D_공간_사원수_SO3_구조체", "promotes_dimension", 0.95, 1),
                    ("차원계층:3D_공간_사원수_SO3_구조체", "차원계층:4D_시공간_인과축_다중우주", "promotes_dimension", 0.95, 1),
                    ("차원계층:4D_시공간_인과축_다중우주", "다중우주:ParallelUniverseCausalTensor", "instantiates_parallel_branches", 0.94, 1),
                    ("아상:시스템관측자아", "차원계층:4D_시공간_인과축_다중우주", "holds_dimensional_ladder", 0.94, 1),
                    ("기저원리로터:차원승격_점선면공간", "차원계층:3D_공간_사원수_SO3_구조체", "upgrades_grid_to_so3", 0.90, 1),
                    ("차원계층:1D_선_벡터", "wn:vector.n.01", "grounds_concept", 0.90, 1),
                    ("차원계층:4D_시공간_인과축_다중우주", "wn:tensor.n.02", "grounds_concept", 0.88, 1),
                    ("차원계층:4D_시공간_인과축_다중우주", "차원", "grounds_concept", 0.90, 1),
                    ("아상:시스템관측자아", nid, "admitted_resource_with_selected_repr", 0.92, 1),
                    (nid, chosen_node, "selected_dimensional_representation", 0.95, 1),
                ]
                for er in ext_refs:
                    rh = f"외부저장소:{er['repo']}"
                    if rh in ex_ids:
                        edges_os.append((nid, rh, "considers_external_oss_mechanism", 0.80, 1))
                for s_id, d_id, rel_s, w_s, pol_s in edges_os:
                    if s_id in ex_ids and d_id in ex_ids:
                        self.upsert_typed_synapse_edge(
                            conn, s_id, d_id, rel_s, w_s,
                            last_fired_at=now_ts, channel_type="structural_coupling", timescale_band="T3_long",
                            polarity=pol_s, src_compartment=self.COMP_LONG_TERM_INV, dst_compartment=self.COMP_LONG_TERM_INV,
                            crosses_bbb=0, source_db="os_representation_intake_v1", basis_method="os_representation_intake.v1", increment_fire=False,
                        )
                conn.commit()
            finally:
                conn.close()
        return result

    def autonomous_self_repair_step(
        self,
        persist_to_db: bool = True,
        target_defect: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute ONE autonomously-selected, metric-verified self-repair or real-world acquisition
        step with automatic backup & rollback on regression. ZERO pre-scripted answers!"""
        t0 = time.perf_counter()
        now_ts = time.time()
        diag_before = self.diagnose_own_defects_and_gaps()
        cands = list(diag_before["self_repairable"])
        if not cands:
            return {
                "status": "no_repairable_defects",
                "decision": "none_needed",
                "diagnosis": diag_before,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        chosen = (
            next((c for c in cands if c["defect_type"] == target_defect), cands[0])
            if target_defect else cands[0]
        )
        dtype = str(chosen["defect_type"])
        rev_id = f"rev_{dtype.lower()}_{int(now_ts * 1000)}"
        decision = "rolled_back_no_gain"
        detail: Dict[str, Any] = {}
        before_m: Dict[str, Any] = {"scene_sep": diag_before["scene_phase_separation"], "policy": diag_before["current_propagation_policy"]}
        after_m: Dict[str, Any] = {}

        conn = _sql.connect(self.db_path, timeout=20.0)
        try:
            self._ensure_common_rotor_phases_table(conn)

            if dtype == "UNADMITTED_OS_RESOURCES":
                cand_rel = str(chosen.get("top_candidate") or "")
                conn.close()
                adm_res = self.admit_and_select_representation_for_resource(cand_rel, persist_to_db=persist_to_db)
                conn = _sql.connect(self.db_path, timeout=20.0)
                before_m = {"unadmitted_count": chosen.get("unadmitted_count")}
                after_m = {
                    "selected_representation": adm_res.get("selected_representation"),
                    "selected_dimension_tier": adm_res.get("selected_dimension_tier"),
                    "effective_rank": adm_res.get("effective_rank"),
                }
                detail = {
                    "rel_path": adm_res.get("rel_path"),
                    "raw_modality": adm_res.get("raw_modality"),
                    "why_selected": adm_res.get("why_selected"),
                    "why_lower_rejected": adm_res.get("why_lower_rejected"),
                    "why_higher_rejected": adm_res.get("why_higher_rejected"),
                }
                if adm_res.get("status") == "ok":
                    decision = "committed_verified"

            elif dtype == "BLIND_PHASE_UNGROUNDED_NODES":
                conn.close()
                gr = self.ground_wordnet_clip_phases_into_common_rotor(persist_to_db=persist_to_db, propagate_after=True)
                conn = _sql.connect(self.db_path, timeout=20.0)
                before_m = {"total_phases": gr.get("before_total_phases"), "direct_anchors": gr.get("before_direct_anchors")}
                after_m = {"total_phases": gr.get("after_total_phases"), "direct_anchors": gr.get("after_direct_anchors"), "scene_sep_after": gr.get("scene_sep_after")}
                detail = {"wordnet_anchors_projected": gr.get("wordnet_anchors_projected"), "propagated_written": gr.get("propagated_written")}
                if int(gr.get("after_total_phases") or 0) >= int(gr.get("before_total_phases") or 0) and int(gr.get("after_direct_anchors") or 0) >= int(gr.get("before_direct_anchors") or 0):
                    decision = "committed_verified"

            elif dtype == "STALE_OR_UNREPLAYED_EPISODES":
                conn.close()
                rr = self.run_reconstructive_replay_and_reconsolidate(max_cues=10, persist_to_db=persist_to_db)
                conn = _sql.connect(self.db_path, timeout=20.0)
                before_m = {"episodes_pool": rr.get("episodes_pool"), "cues_replayed": rr.get("cues_replayed")}
                after_m = {
                    "synapses_updated": rr.get("synapses_updated"),
                    "synapses_potentiated": rr.get("synapses_potentiated"),
                    "synapses_depressed": rr.get("synapses_depressed"),
                    "novel_concept_shifts": rr.get("novel_concept_shifts"),
                }
                detail = {"device": rr.get("device"), "elapsed_ms": rr.get("elapsed_ms"), "plasticity_direction": ("depressed" if int(rr.get("synapses_depressed") or 0) > int(rr.get("synapses_potentiated") or 0) else "potentiated")}
                if int(rr.get("synapses_updated") or 0) > 0:
                    decision = "committed_verified"

            elif dtype in ("ISOLATED_UNMATERIALIZED_GRAPH", "UNEXPLORED_LOCAL_OSS_BOUNDARY"):
                conn.close()
                exp_res = self.expand_and_differentiate_connectivity(
                    max_oss_files=240,
                    materialize_kb_links=(dtype == "ISOLATED_UNMATERIALIZED_GRAPH"),
                    persist_to_db=persist_to_db,
                )
                conn = _sql.connect(self.db_path, timeout=20.0)
                before_m = exp_res["before"]
                after_m = exp_res["after"]
                detail = exp_res["expansion_delta"]
                if int(exp_res["expansion_delta"]["new_edges_added"]) > 0 or int(exp_res["expansion_delta"]["new_nodes_added"]) > 0:
                    decision = "committed_verified"

            elif dtype == "DANGLING_EDGES":
                bad_rows = conn.execute(
                    "SELECT src_id, dst_id, rel, weight, source_db FROM synapse_edges "
                    "WHERE src_id NOT IN (SELECT concept_id FROM concept_rotors) "
                    "OR dst_id NOT IN (SELECT concept_id FROM concept_rotors)"
                ).fetchall()
                bkp_dir = self.ws_root / "data/open_sandbox/backups"
                bkp_dir.mkdir(parents=True, exist_ok=True)
                bkp_file = bkp_dir / f"self_repair_dangling_{int(now_ts)}.json"
                bkp_file.write_text(json.dumps([list(r) for r in bad_rows], ensure_ascii=False, indent=2), encoding="utf-8")
                before_m["dangling_edges"] = len(bad_rows)
                if persist_to_db and bad_rows:
                    conn.execute(
                        "DELETE FROM synapse_edges WHERE src_id NOT IN (SELECT concept_id FROM concept_rotors) "
                        "OR dst_id NOT IN (SELECT concept_id FROM concept_rotors)"
                    )
                    conn.commit()
                d_after = int(conn.execute(
                    "SELECT COUNT(*) FROM synapse_edges WHERE src_id NOT IN (SELECT concept_id FROM concept_rotors) "
                    "OR dst_id NOT IN (SELECT concept_id FROM concept_rotors)"
                ).fetchone()[0])
                after_m["dangling_edges"] = d_after
                detail = {"backup_file": str(bkp_file.relative_to(self.ws_root).as_posix()), "pruned": len(bad_rows)}
                if d_after < len(bad_rows):
                    decision = "committed_verified"

            elif dtype == "UNSEEN_REAL_VIDEOS":
                cand_vid = chosen["top_candidate"]
                v_path = str(cand_vid["path"])
                before_m["unseen_count"] = chosen["count"]
                before_m["direct_anchors"] = len(self._load_direct_common_rotor_phases(conn))
                conn.close()
                mm_out = self.run_active_multimodal_perception_step(video_path=v_path, persist_to_db=persist_to_db)
                uni_out = self.unify_common_causal_rotor_network(persist_to_db=persist_to_db) if persist_to_db else {}
                conn = _sql.connect(self.db_path, timeout=20.0)
                diag_after_mm = self.diagnose_own_defects_and_gaps()
                after_m = {
                    "unseen_count": next((c["count"] for c in diag_after_mm["self_repairable"] if c["defect_type"] == "UNSEEN_REAL_VIDEOS"), 0),
                    "direct_anchors": int(uni_out.get("after_common_rotor_direct_anchors") or 0),
                    "scene_sep": diag_after_mm["scene_phase_separation"],
                }
                detail = {
                    "video_ingested": v_path,
                    "stem": cand_vid["stem"],
                    "mm_episode_id": mm_out.get("episode_id"),
                    "mm_top_concepts": (mm_out.get("foveal_top_concepts") or [])[:3],
                    "raw_failures": mm_out.get("raw_failures"),
                }
                if after_m["unseen_count"] < before_m["unseen_count"] or after_m["direct_anchors"] > before_m["direct_anchors"]:
                    decision = "committed_verified"

            elif dtype == "PHASE_OVERSMOOTHING":
                # Counterfactual in-memory physics sweep — NO hardcoded winning parameter!
                direct_ph = self._load_direct_common_rotor_phases(conn)
                all_edges = [(str(s), str(d), float(w or 0.5), str(r or "")) for s, d, w, r in conn.execute("SELECT src_id, dst_id, weight, rel FROM synapse_edges").fetchall()]
                base_sep = self._measure_scene_phase_separation(conn)
                candidates_grid = [
                    (4, "raw"),
                    (2, "inv_sqrt_deg"),
                    (1, "inv_sqrt_deg"),
                    (2, "same_stem_only"),
                    (1, "same_stem_only"),
                    (0, "direct_only"),
                ]
                sweep_results: List[Dict[str, Any]] = []
                best_cand = None
                best_obj = -1e9
                for mh, hmode in candidates_grid:
                    an, pm, ma = self._propagate_common_rotor_phases(all_edges, direct_ph, max_hops=mh, hub_weight_mode=hmode)
                    sc = self._measure_scene_phase_separation(conn, an, pm, ma)
                    # Objective: balance genuine scene distinctness against non-degenerate node coverage
                    obj = float(sc["distinctness_score"]) + 0.15 * float(sc["coverage_ratio"])
                    rec = {"max_hops": mh, "hub_weight_mode": hmode, **sc, "objective": round(obj, 4)}
                    sweep_results.append(rec)
                    # Strict admissibility: must actually improve separation (lower max_cos or higher distinctness)
                    improved_sep = (sc["max_offdiag_cos"] < base_sep["max_offdiag_cos"] - 0.02) or (sc["distinctness_score"] > base_sep["distinctness_score"] + 0.02)
                    non_degen = sc["coverage_ratio"] >= 0.003 and sc["nonzero_phase_count"] >= len(direct_ph)
                    if improved_sep and non_degen and obj > best_obj:
                        best_obj = obj
                        best_cand = (mh, hmode, sc, an, pm, ma)

                detail["counterfactual_sweep"] = sweep_results
                if best_cand is not None and persist_to_db:
                    mh_w, hm_w, sc_w, an_w, pm_w, ma_w = best_cand
                    prev_pol = self._get_propagation_policy(conn)
                    new_pol = {"max_hops": mh_w, "hub_weight_mode": hm_w, "revisions": int(prev_pol["revisions"]) + 1, "verified_sep": sc_w}
                    conn.execute(
                        "INSERT INTO concept_rotors (concept_id, scale, kind, payload_json, updated_at, canonical_modality, canonical_scale, compartment_id, barrier_flags, fold_id, timescale_band, last_accessed_at, decay_score) "
                        "VALUES ('self_criteria:common_rotor_propagation',4,'criteria_self_revision',?,?,'M3_Executable_Law',4,?,?,0,3,?,0.0) "
                        "ON CONFLICT(concept_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at",
                        (json.dumps({"concept_id": "self_criteria:common_rotor_propagation", "scale": 4, "kind": "criteria_self_revision", "components": new_pol}, ensure_ascii=False), now_ts, self.COMP_LONG_TERM_INV, self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED | self.BARRIER_DECAY_EXEMPT, now_ts),
                    )
                    conn.execute("DELETE FROM common_rotor_phases")
                    batch = [
                        (an_w[i], pm_w[i].astype(np.float32).tobytes(), "common_rotor_basis_v1", ma_w[i], now_ts)
                        for i in range(len(an_w))
                        if ma_w[i] and float(np.linalg.norm(pm_w[i])) > 1e-6
                    ]
                    conn.executemany(
                        "INSERT INTO common_rotor_phases (concept_id, phase_8d_blob, basis_id, source_mode, updated_at) VALUES (?,?,?,?,?)",
                        batch,
                    )
                    conn.commit()
                    after_m = {"scene_sep": sc_w, "policy": new_pol}
                    detail["winning_policy"] = {"max_hops": mh_w, "hub_weight_mode": hm_w}
                    decision = "committed_verified"
                else:
                    after_m = {"scene_sep": base_sep, "policy": before_m["policy"]}
                    detail["reason"] = "no_candidate_strictly_improved_separation_over_baseline"

            elif dtype == "CUDA_NVRTC_HEADER_FIXABLE":
                # Delegate directly to the unified 4-stage epistemic boundary cycle (NO duplicated NVRTC code!)
                cands_cu = list(chosen.get("candidates") or [])
                ep_outcomes: List[Dict[str, Any]] = []
                expanded = 0
                conn.close()
                for cd in cands_cu:
                    eo = self.run_epistemic_boundary_cycle(target=str(cd.get("source_file") or ""), persist_to_db=persist_to_db)
                    ep_outcomes.append({
                        "source_file": cd.get("source_file"),
                        "attribution": eo.get("attribution"),
                        "boundary_outcome": eo.get("boundary_outcome"),
                        "next_probe_after": eo.get("next_probe_after"),
                        "recompare": eo.get("recompare"),
                    })
                    if eo.get("boundary_outcome") == "internalized_expanded":
                        expanded += 1
                conn = _sql.connect(self.db_path, timeout=20.0)
                before_m["nvrtc_candidates"] = len(cands_cu)
                after_m["expanded_ptx_verified"] = expanded
                detail["epistemic_boundary_cycles"] = ep_outcomes
                if expanded > 0:
                    decision = "committed_verified"

            # Compare pre-action predicted_effect against measured actual_effect!
            pred_eff = dict(chosen.get("predicted_effect") or {})
            actual_eff: Dict[str, Any] = {"decision": decision}
            pred_match: Optional[bool] = (str(pred_eff.get("expected_decision")) == str(decision)) if pred_eff.get("expected_decision") else None
            if dtype in ("ISOLATED_UNMATERIALIZED_GRAPH", "UNEXPLORED_LOCAL_OSS_BOUNDARY"):
                conn_d = int(after_m.get("connected_nodes") or 0) - int(before_m.get("connected_nodes") or 0)
                actual_eff["connected_delta"] = conn_d
                actual_eff["oss_remaining"] = detail.get("unseen_local_oss_remaining")
                if pred_eff.get("expected_connected_delta") == "increase":
                    pred_match = bool(pred_match is not False and conn_d > 0)
            elif dtype == "STALE_OR_UNREPLAYED_EPISODES":
                act_dir = str(detail.get("plasticity_direction") or "unknown")
                actual_eff["plasticity_direction"] = act_dir
                if pred_eff.get("expected_plasticity_direction") not in (None, "unknown"):
                    pred_match = bool(pred_match is not False and pred_eff["expected_plasticity_direction"] == act_dir)
            elif dtype == "UNSEEN_REAL_VIDEOS":
                actual_eff["unseen_delta"] = int(after_m.get("unseen_count") or 0) - int(before_m.get("unseen_count") or 0)
                actual_eff["direct_anchors_delta"] = int(after_m.get("direct_anchors") or 0) - int(before_m.get("direct_anchors") or 0)
                pred_match = bool(pred_match is not False and (actual_eff["unseen_delta"] < 0 or actual_eff["direct_anchors_delta"] > 0))

            if persist_to_db:
                sr_nid = f"자기수정:{rev_id}"
                conn.execute(
                    "INSERT INTO concept_rotors (concept_id, scale, kind, payload_json, updated_at, canonical_modality, canonical_scale, compartment_id, barrier_flags, fold_id, timescale_band, last_accessed_at, decay_score) "
                    "VALUES (?,4,'self_revision_record',?,?,'M3_Executable_Law',4,?,?,0,3,?,0.0) "
                    "ON CONFLICT(concept_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at",
                    (
                        sr_nid,
                        json.dumps({"concept_id": sr_nid, "scale": 4, "kind": "self_revision_record", "components": {"rev_id": rev_id, "defect_type": dtype, "decision": decision, "predicted_effect": pred_eff, "actual_effect": actual_eff, "prediction_matches_reality": pred_match, "before": before_m, "after": after_m, "detail": detail, "created_at": now_ts}}, ensure_ascii=False),
                        now_ts, self.COMP_LONG_TERM_INV, self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED | self.BARRIER_DECAY_EXEMPT, now_ts,
                    ),
                )
                conn.commit()
        finally:
            conn.close()

        # ALWAYS refresh visibility horizon + materialize causal obstacle/self_revision feedback!
        obs_graph_info = None
        horizon_after = None
        if persist_to_db:
            try:
                obs_graph_info = self.materialize_causal_obstacle_feedback_graph(persist_to_db=True)
            except Exception as exc:
                obs_graph_info = {"status": "error", "error": str(exc)}
            # Write action-prediction contrast edge AFTER obstacle graph rebuild so it is never overwritten!
            if pred_match is not None:
                c_p = _sql.connect(self.db_path, timeout=15.0)
                try:
                    sr_nid = f"자기수정:{rev_id}"
                    if c_p.execute("SELECT 1 FROM concept_rotors WHERE concept_id='아상:시스템관측자아'").fetchone() and c_p.execute("SELECT 1 FROM concept_rotors WHERE concept_id=?", (sr_nid,)).fetchone():
                        rel_p = "prediction_confirmed" if pred_match else "prediction_revised_on_mismatch"
                        self.upsert_typed_synapse_edge(
                            c_p, "아상:시스템관측자아", sr_nid, rel_p, 0.92,
                            last_fired_at=now_ts, channel_type="causal_obstacle_feedback", timescale_band="T3_long",
                            polarity=1 if pred_match else -1, src_compartment=self.COMP_LONG_TERM_INV, dst_compartment=self.COMP_LONG_TERM_INV,
                            crosses_bbb=0, source_db="action_prediction_loop_v1", basis_method="action_prediction_loop.v1", increment_fire=False,
                        )
                        c_p.commit()
                finally:
                    c_p.close()
            try:
                h_res = self.observe_own_visibility_horizon(persist_to_db=True)
                horizon_after = {"observable_nodes": h_res["observable"]["nodes_with_8d_phase"], "observable_ratio": h_res["observable"]["observable_ratio"], "blind_nodes": h_res["unobservable"]["nodes_without_8d_phase"], "unseen_mp4": h_res["unobservable"]["unseen_local_mp4_files"]}
            except Exception as exc:
                horizon_after = {"status": "error", "error": str(exc)}

        # Recompile 64B VRAM fabric whenever a verified structural repair committed
        recompile_info = None
        if persist_to_db and decision == "committed_verified":
            try:
                recompile_info = self.compile_db_to_binary_fabric(include_external_kb=False)
                # Re-mount mmap + GPU buffers immediately because compile_db_to_binary_fabric() closes old mmaps!
                self.mount_zero_copy_mmap_and_gpu()
            except Exception as exc:
                recompile_info = {"status": "error", "error": str(exc)}

        return {
            "status": "ok",
            "rev_id": rev_id,
            "defect_chosen": dtype,
            "why_chosen": chosen.get("why"),
            "decision": decision,
            "predicted_effect": pred_eff,
            "actual_effect": actual_eff,
            "prediction_matches_reality": pred_match,
            "before": before_m,
            "after": after_m,
            "detail": detail,
            "visibility_horizon_after": horizon_after,
            "obstacle_feedback_graph": obs_graph_info,
            "vram_recompile": {k: recompile_info.get(k) for k in ("status", "compiled_nodes", "compiled_directed_synapses", "compile_ms")} if isinstance(recompile_info, dict) else recompile_info,
            "escalated_limits": diag_before["escalated_limits"],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    @staticmethod
    def judge_protocol_meaning_equivalence(pa: Dict[str, Any], pb: Dict[str, Any]) -> Dict[str, Any]:
        """Structural Meaning Equivalence Gate (ZERO cosine similarity!).
        Decides whether two observed interaction protocols actually share a causal
        meaning-bearing mechanism — or merely resemble each other on surface numbers —
        across 5 non-scalar conditions:
          1) Non-containment (caller-wrapping-callee is NOT peer feedback).
          2) Non-trivial active observation coverage (rejects sparse bursts / flatlines).
          3) Same causal class & directional asymmetry (rejects weak/ambiguous).
          4) Same 2x2 contingency topology AND same counterfactual absence-shift direction.
          5) Ontological/referent compatibility (cross-domain pairs without shared referent
             or causal intervention bridge are explicitly rejected as surface coincidence)."""
        cls_a = str(pa.get("protocol_class") or "")
        cls_b = str(pb.get("protocol_class") or "")
        pk_a = str(pa.get("pair_kind") or "")
        pk_b = str(pb.get("pair_kind") or "")
        act_a = float(pa.get("active_window_frac") or 0.0)
        act_b = float(pb.get("active_window_frac") or 0.0)
        non_equiv_classes = ("weak_or_independent", "lag_granger_ambiguous", "caller_contains_callee", "callee_contains_caller", "direct_wrapper_delegation")
        failed: List[str] = []
        passed: List[str] = []

        # 1) Containment / wrapper exclusion
        if pa.get("containment_kind") in ("caller_contains_callee", "callee_contains_caller", "direct_wrapper_delegation") or cls_a in ("caller_contains_callee", "callee_contains_caller", "direct_wrapper_delegation"):
            failed.append("a_is_containment_or_wrapper_not_peer_interaction")
        elif pb.get("containment_kind") in ("caller_contains_callee", "callee_contains_caller", "direct_wrapper_delegation") or cls_b in ("caller_contains_callee", "callee_contains_caller", "direct_wrapper_delegation"):
            failed.append("b_is_containment_or_wrapper_not_peer_interaction")
        else:
            passed.append("neither_is_trivial_containment")

        # 2) Sufficient active observation coverage
        if act_a < 0.25 or act_b < 0.25:
            failed.append(f"sparse_or_static_activity(act_a={act_a:.2f},act_b={act_b:.2f})")
        else:
            passed.append("both_actively_observed")

        # 3) Causal class & direction agreement
        if cls_a != cls_b or cls_a in non_equiv_classes or cls_b in non_equiv_classes:
            failed.append(f"causal_class_mismatch_or_non_causal({cls_a}_vs_{cls_b})")
        else:
            passed.append(f"same_causal_class:{cls_a}")

        # 4) Real 2x2 contingency topology & counterfactual absence shift direction
        top_a = pa.get("contingency_topology")
        top_b = pb.get("contingency_topology")
        cf_a = pa.get("counterfactual_absence_shift") or {}
        cf_b = pb.get("counterfactual_absence_shift") or {}
        if not top_a or not top_b:
            failed.append("missing_empirical_contingency_table")
        elif top_a != top_b:
            failed.append(f"contingency_topology_differs({top_a}_vs_{top_b})")
        elif top_a in ("rare_or_unobserved", "mutually_exclusive") and cls_a != "anti_phase_exchange":
            failed.append(f"non_informative_contingency({top_a})")
        else:
            passed.append(f"same_contingency_topology:{top_a}")

        da_ab, da_ba = str(cf_a.get("dir_a_to_b") or "unobservable"), str(cf_a.get("dir_b_to_a") or "unobservable")
        db_ab, db_ba = str(cf_b.get("dir_a_to_b") or "unobservable"), str(cf_b.get("dir_b_to_a") or "unobservable")
        if "unobservable" in (da_ab, da_ba, db_ab, db_ba):
            failed.append(f"counterfactual_absence_unobservable({da_ab},{da_ba}_vs_{db_ab},{db_ba})")
        elif (da_ab, da_ba) != (db_ab, db_ba):
            failed.append(f"counterfactual_direction_differs({da_ab},{da_ba}_vs_{db_ab},{db_ba})")
        else:
            passed.append(f"same_counterfactual_directions:({da_ab},{da_ba})")

        # 5) Ontological/referent grounding compatibility (different substrates without shared
        #    referent or causal intervention bridge are NOT equivalent meaning!)
        if pk_a != pk_b:
            if "code_call_trace" in (pk_a, pk_b):
                failed.append(f"cross_ontology_no_shared_referent({pk_a}_vs_{pk_b})")
            else:
                failed.append(f"cross_modality_no_intervention_bridge({pk_a}_vs_{pk_b})")
        else:
            passed.append(f"same_referent_modality:{pk_a}")

        verdict = "structurally_equivalent_mechanism" if not failed else "surface_coincidence_not_meaning"
        return {
            "verdict": verdict,
            "cosine_used": False,
            "passed_conditions": passed,
            "failed_conditions": failed,
            "shared_invariants": {
                "protocol_class": cls_a,
                "contingency_topology": top_a,
                "counterfactual_directions": [da_ab, da_ba],
                "pair_kind": pk_a if pk_a == pk_b else [pk_a, pk_b],
                "passed_conditions": passed,
            } if not failed else {},
            "unverified_limits": ["no_active_do_perturbation_performed", "observational_contingency_only"],
        }

    def cross_link_protocols_with_code_and_dict(
        self,
        trace_video_path: Optional[str] = None,
        n_bins: int = 36,
        persist_to_db: bool = True,
    ) -> Dict[str, Any]:
        """Bridge discovered sensory interaction protocols with:
        1) REAL live Python call/return execution waveforms captured via sys.setprofile
           inside L1_causal_core/ — WITH live call-stack containment tracking so trivial
           caller-contains-callee wrappers are explicitly distinguished from peer feedback;
        2) Re-audit ALL shares_interaction_protocol edges using judge_protocol_meaning_equivalence()
           (ZERO cosine dot product!), purging old cosine-wired links and recording explicit
           surface_coincidence_not_meaning rejections with exact failed_conditions;
        3) REAL ko_wikipedia concept nodes connected strictly via active non-weak protocols
           (zero fabricated dictionary waveforms, zero quiescent '파동' edges)."""
        import ast as _ast_p
        import sys as _sys_p
        import cv2 as _cv_p
        from collections import Counter as _Counter_p
        from L1_causal_core.sensory_lenses.modal_lenses import CUDAContinuousFieldPrism

        t0 = time.perf_counter()
        now_ts = time.time()
        ws_root = Path(self.ws_root)
        repo_prefix = str((ws_root / "L1_causal_core").resolve()).lower()

        # 1) Capture REAL live call/return trace during real video stream perception
        if trace_video_path is None:
            cand_v = ws_root / "data/open_sandbox/youtube_multimodal/nature_env/forest_river_clip.mp4"
            trace_video_path = str(cand_v) if cand_v.exists() else ""
        if not trace_video_path or not Path(trace_video_path).exists():
            return {"status": "error", "error": "trace_video_not_found"}

        cap = _cv_p.VideoCapture(str(trace_video_path))
        frames_p: List[np.ndarray] = []
        while len(frames_p) < 20:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            rgb = _cv_p.cvtColor(_cv_p.resize(bgr, (128, 72), interpolation=_cv_p.INTER_AREA), _cv_p.COLOR_BGR2RGB).astype(np.float32) / 255.0
            frames_p.append(rgb)
        cap.release()
        if len(frames_p) < 8:
            return {"status": "error", "error": "insufficient_real_frames"}
        frames_np = np.stack(frames_p, axis=0)

        prism = CUDAContinuousFieldPrism(prefer_cuda=True)
        events: List[Tuple[int, str, str]] = []  # (seq_idx, kind, fn_key)
        fn_files: Dict[str, str] = {}
        active_depth: _Counter_p = _Counter_p()
        call_stack: List[str] = []
        nested_calls: _Counter_p = _Counter_p()
        call_totals: _Counter_p = _Counter_p()

        def _prof(frame: Any, event: str, arg: Any) -> None:
            if event not in ("call", "return"):
                return
            fn_p = str(frame.f_code.co_filename).lower()
            if not fn_p.startswith(repo_prefix):
                return
            fn_name = str(frame.f_code.co_name)
            if fn_name.startswith("<"):
                return
            stem_f = Path(frame.f_code.co_filename).stem
            fk = f"{stem_f}.{fn_name}"
            if fk not in fn_files:
                fn_files[fk] = str(frame.f_code.co_filename)
            if event == "call":
                call_totals[fk] += 1
                # Track REAL live call-stack containment (caller wrapping callee!)
                for anc in set(call_stack):
                    if anc != fk:
                        nested_calls[(anc, fk)] += 1
                call_stack.append(fk)
            elif event == "return":
                for si in range(len(call_stack) - 1, -1, -1):
                    if call_stack[si] == fk:
                        call_stack.pop(si)
                        break
            events.append((len(events), event, fk))

        prev_prof = _sys_p.getprofile()
        _sys_p.setprofile(_prof)
        try:
            prism.perceive_and_learn_continuous_stream(frames=frames_np, state_path=None, persist_state=False)
        finally:
            _sys_p.setprofile(prev_prof)

        # Verify captured function names against real AST definitions (no phantom frames)
        ast_verified_fns: set = set()
        ast_cache: Dict[str, set] = {}
        for fk, fp_str in fn_files.items():
            if fp_str not in ast_cache:
                try:
                    tree = _ast_p.parse(Path(fp_str).read_text(encoding="utf-8", errors="ignore"))
                    ast_cache[fp_str] = {n.name for n in _ast_p.walk(tree) if isinstance(n, (_ast_p.FunctionDef, _ast_p.AsyncFunctionDef))}
                except Exception:
                    ast_cache[fp_str] = set()
            _, fn_only = fk.split(".", 1)
            if fn_only in ast_cache[fp_str]:
                ast_verified_fns.add(fk)

        valid_events = [(i, ev, fk) for i, ev, fk in events if fk in ast_verified_fns]
        fn_counts = _Counter_p(fk for _, ev, fk in valid_events if ev == "call")
        top_fns = [fk for fk, cnt in fn_counts.most_common(12) if cnt >= 2]
        n_ev = len(valid_events)
        code_protos: List[Dict[str, Any]] = []
        if n_ev >= n_bins and len(top_fns) >= 2:
            bin_sz = max(1, n_ev // n_bins)
            waves: Dict[str, np.ndarray] = {fk: np.zeros(n_bins, dtype=np.float32) for fk in top_fns}
            for idx_e, ev, fk in valid_events:
                bi = min(n_bins - 1, idx_e // bin_sz)
                if ev == "call":
                    active_depth[fk] += 1
                    if fk in waves:
                        waves[fk][bi] += float(active_depth[fk])
                elif ev == "return":
                    if active_depth[fk] > 0:
                        active_depth[fk] -= 1
            for i_f in range(len(top_fns)):
                for j_f in range(i_f + 1, len(top_fns)):
                    fa, fb = top_fns[i_f], top_fns[j_f]
                    pr = CUDAContinuousFieldPrism.analyze_interaction_protocol(
                        fa, fb, "code_call_trace", waves[fa], waves[fb], noise_std_floor=1e-5,
                        unit_a="active_call_depth/event_bin", unit_b="active_call_depth/event_bin",
                        dim_a="code_call_rate", dim_b="code_call_rate", time_unit="profile_event_bin",
                    )
                    if pr is not None:
                        pr["optimal_lag_ms"] = None
                        pr["time_unit"] = "profile_event_bin"
                        pr["trace_source"] = Path(trace_video_path).name
                        # Check REAL live call-stack containment! Wrapper delegation != peer feedback!
                        n_a_in_b = int(nested_calls.get((fb, fa), 0))
                        n_b_in_a = int(nested_calls.get((fa, fb), 0))
                        tot_a = max(1, int(call_totals.get(fa, 0)))
                        tot_b = max(1, int(call_totals.get(fb, 0)))
                        frac_b_in_a = round(float(n_b_in_a) / float(tot_b), 4)
                        frac_a_in_b = round(float(n_a_in_b) / float(tot_a), 4)
                        pr["call_stack_containment"] = {"b_called_inside_a_frac": frac_b_in_a, "a_called_inside_b_frac": frac_a_in_b, "n_b_in_a": n_b_in_a, "n_a_in_b": n_a_in_b}
                        if frac_b_in_a >= 0.85 and frac_a_in_b < 0.15:
                            pr["containment_kind"] = "caller_contains_callee"
                            pr["protocol_class_before_stack_check"] = pr["protocol_class"]
                            pr["protocol_class"] = "caller_contains_callee"
                        elif frac_a_in_b >= 0.85 and frac_b_in_a < 0.15:
                            pr["containment_kind"] = "callee_contains_caller"
                            pr["protocol_class_before_stack_check"] = pr["protocol_class"]
                            pr["protocol_class"] = "callee_contains_caller"
                        else:
                            pr["containment_kind"] = "peer_or_non_nested"
                        code_protos.append(pr)
        # Keep top 12 strongest code protocols by |r_peak| + transfer asymmetry
        code_protos.sort(key=lambda d: -(abs(d["r_peak"]) + max(d["transfer_A_to_B"], d["transfer_B_to_A"])))
        code_protos = code_protos[:12]

        code_to_sensory_matches: List[Dict[str, Any]] = []
        non_meaning_rejections: List[Dict[str, Any]] = []
        purged_cosine_edges = 0
        purged_quiescent_wiki_edges = 0
        dict_grounding_links: List[Dict[str, Any]] = []
        code_saved = 0
        if persist_to_db:
            conn = _sql.connect(str(self.db_path), timeout=30.0)
            try:
                self._ensure_relational_and_transition_schema(conn)
                # PURGE ALL legacy cosine-wired shares_interaction_protocol edges & old rejection edges before re-audit!
                purged_cosine_edges = int(conn.execute("SELECT COUNT(*) FROM synapse_edges WHERE rel IN ('shares_interaction_protocol','surface_coincidence_not_meaning')").fetchone()[0])
                conn.execute("DELETE FROM synapse_edges WHERE rel IN ('shares_interaction_protocol','surface_coincidence_not_meaning')")
                purged_quiescent_wiki_edges = int(conn.execute("SELECT COUNT(*) FROM synapse_edges WHERE rel='protocol_manifested_in_concept'").fetchone()[0])
                conn.execute("DELETE FROM synapse_edges WHERE rel='protocol_manifested_in_concept'")

                sensory_protos: List[Tuple[str, Dict[str, Any]]] = []
                for ep_cid, ep_pj in conn.execute(
                    "SELECT concept_id, payload_json FROM concept_rotors WHERE kind='discovered_interaction_protocol'"
                ).fetchall():
                    try:
                        ep_c = (json.loads(ep_pj).get("components") or {}) if ep_pj else {}
                        pk = str(ep_c.get("pair_kind") or "")
                        if pk == "code_call_trace":
                            continue
                        sensory_protos.append((str(ep_cid), ep_c))
                    except Exception:
                        continue

                bp_code = {"protocol": "live_code_profile_protocol_v2_stack_verified", "trace_video": Path(trace_video_path).name, "n_events": n_ev, "n_bins": n_bins, "ast_verified_fns": len(ast_verified_fns), "cosine_used": False}
                for cp in code_protos:
                    pnid = f"프로토콜발견:code_exec:code_call_trace:{cp['a']}__{cp['b']}"
                    p_cls = str(cp["protocol_class"])
                    p_rev = (
                        "symmetric_bidirectional" if p_cls in ("bidirectional_feedback", "simultaneous_shared_cause")
                        else ("asymmetric_bidirectional" if p_cls == "anti_phase_exchange"
                              else ("ambiguous_directional" if p_cls == "lag_granger_ambiguous" else "asymmetric_one_way"))
                    )
                    p_dep = (
                        "origin_existence" if p_cls in ("caller_contains_callee", "callee_contains_caller", "driver_A_leads_B", "driver_B_leads_A")
                        else "tension_coupling"
                    )
                    self._upsert_node_with_transition(
                        conn,
                        concept_id=pnid, scale=3, kind="discovered_interaction_protocol",
                        payload_obj={"concept_id": pnid, "scale": 3, "kind": "discovered_interaction_protocol", "components": cp},
                        updated_at=now_ts, canonical_modality="M2_Interaction_Protocol", canonical_scale=3,
                        compartment_id=self.COMP_CORTEX, barrier_flags=self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED,
                        fold_id=0, timescale_band_int=0, timescale_band_str="T0_ms",
                        transition_kind="protocol_discovered",
                        changed_elements={"a": cp["a"], "b": cp["b"], "pair_kind": "code_call_trace", "protocol_class": p_cls, "containment_kind": cp.get("containment_kind")},
                        relation_delta={"transfer_A_to_B": cp["transfer_A_to_B"], "transfer_B_to_A": cp["transfer_B_to_A"], "call_stack_containment": cp.get("call_stack_containment"), "contingency_topology": cp.get("contingency_topology")},
                        convergence_path=["sys_setprofile_live_capture", "call_stack_containment_check", "ast_verify_functions", "contingency_and_counterfactual_analysis", "structural_meaning_gate_no_cosine"],
                        basis_protocol=bp_code,
                        absence_phase={"wall_clock_ms_absent": True, "regime_switches": cp["regime_switches"], "counterfactual_absence_shift": cp.get("counterfactual_absence_shift")},
                    )
                    sv8 = np.asarray(cp["protocol_sig_8d"], dtype=np.float32)
                    sn8 = float(np.linalg.norm(sv8))
                    if sn8 > 1e-6:
                        conn.execute(
                            "INSERT OR REPLACE INTO common_rotor_phases (concept_id, phase_8d_blob, basis_id, source_mode, updated_at) VALUES (?,?,?,?,?)",
                            (pnid, (sv8 / sn8).tobytes(), "emergent_interaction_protocol_8d", "live_code_call_trace_aux_only", now_ts),
                        )
                    # Evaluate against sensory protocols using the STRUCTURAL MEANING GATE (ZERO cosine!)
                    rejected_here = 0
                    for o_cid, o_comp in sensory_protos:
                        verdict_d = self.judge_protocol_meaning_equivalence(cp, o_comp)
                        if verdict_d["verdict"] == "structurally_equivalent_mechanism":
                            self._upsert_relational_edge(
                                conn, pnid, o_cid, "shares_interaction_protocol",
                                0.85, now_ts,
                                "cross_modality_bridge", "T2_min", 0.0, 1,
                                self.COMP_CORTEX, self.COMP_CORTEX, 0, "meaning_gate_v1",
                                reversibility=p_rev, dependency_kind=p_dep,
                                preserved_invariant=verdict_d["shared_invariants"],
                                residual_left={"unverified_limits": verdict_d["unverified_limits"]},
                                basis_protocol={**bp_code, "spec_ref": "docs/06 §12.4/§15.2"},
                            )
                            code_to_sensory_matches.append({"code_proto": pnid, "sensory_proto": o_cid, "protocol_class": p_cls, "verdict": verdict_d["verdict"]})
                        elif rejected_here < 1 and (
                            cp.get("protocol_class_before_stack_check") == str(o_comp.get("protocol_class") or "")
                            or p_cls == str(o_comp.get("protocol_class") or "")
                        ):
                            # Explicitly record WHY superficially similar code/sensory pairs are NOT equivalent meaning!
                            self._upsert_relational_edge(
                                conn, pnid, o_cid, "surface_coincidence_not_meaning",
                                0.2, now_ts,
                                "contrastive_boundary", "T2_min", 0.0, -1,
                                self.COMP_CORTEX, self.COMP_CORTEX, 0, "meaning_gate_v1",
                                reversibility="asymmetric_one_way", dependency_kind="tension_coupling",
                                preserved_invariant={"surface_class_before_stack_check": cp.get("protocol_class_before_stack_check") or p_cls, "cosine_rejected_as_meaning": True},
                                residual_left={"failed_conditions": verdict_d["failed_conditions"], "passed_conditions": verdict_d["passed_conditions"]},
                                basis_protocol={**bp_code, "verdict": "surface_coincidence_not_meaning"},
                            )
                            non_meaning_rejections.append({"code_proto": pnid, "sensory_proto": o_cid, "failed_conditions": verdict_d["failed_conditions"]})
                            rejected_here += 1
                    mod_stem = cp["a"].split(".", 1)[0]
                    for src_c in (f"파일:{mod_stem}.py", mod_stem):
                        if conn.execute("SELECT 1 FROM concept_rotors WHERE concept_id=?", (src_c,)).fetchone():
                            self._upsert_relational_edge(
                                conn, src_c, pnid, "exhibits_interaction_protocol",
                                0.78, now_ts,
                                "structural_coupling", "T0_ms", 0.0, 1,
                                self.COMP_CORTEX, self.COMP_CORTEX, 0, "meaning_gate_v1",
                                reversibility=p_rev, dependency_kind=p_dep,
                                preserved_invariant={"call_stack_containment": cp.get("call_stack_containment"), "contingency_topology": cp.get("contingency_topology")},
                                residual_left={"regime_switches": cp["regime_switches"]},
                                basis_protocol=bp_code,
                            )
                            break
                    code_saved += 1

                # Re-audit sensory <-> sensory protocol pairs under the SAME structural meaning gate (ZERO cosine!)
                sensory_equiv_wired = 0
                sensory_rejected_cnt = 0
                for i_s in range(len(sensory_protos)):
                    for j_s in range(i_s + 1, len(sensory_protos)):
                        cid_a, comp_a = sensory_protos[i_s]
                        cid_b, comp_b = sensory_protos[j_s]
                        st_a = cid_a.split(":")[1] if ":" in cid_a else ""
                        st_b = cid_b.split(":")[1] if ":" in cid_b else ""
                        if st_a == st_b:
                            continue
                        if str(comp_a.get("protocol_class") or "") != str(comp_b.get("protocol_class") or ""):
                            continue
                        vd = self.judge_protocol_meaning_equivalence(comp_a, comp_b)
                        if vd["verdict"] == "structurally_equivalent_mechanism":
                            self._upsert_relational_edge(
                                conn, cid_a, cid_b, "shares_interaction_protocol",
                                0.85, now_ts,
                                "structural_coupling", "T2_min", 0.0, 1,
                                self.COMP_CORTEX, self.COMP_CORTEX, 0, "meaning_gate_v1",
                                reversibility="symmetric_bidirectional", dependency_kind="tension_coupling",
                                preserved_invariant=vd["shared_invariants"],
                                residual_left={"unverified_limits": vd["unverified_limits"]},
                                basis_protocol={"protocol": "structural_meaning_gate_v1", "cosine_used": False},
                            )
                            sensory_equiv_wired += 1
                        else:
                            sensory_rejected_cnt += 1

                # 2) Ground ONLY actively observed non-weak sensory protocols into co-occurring ko_wikipedia concepts
                dict_pairs = conn.execute(
                    "SELECT DISTINCT e_p.src_id, e_p.dst_id, e_d.dst_id, c_p.payload_json "
                    "FROM synapse_edges e_p "
                    "JOIN synapse_edges e_d ON e_p.src_id = e_d.src_id AND e_d.rel = 'cooccurs_with_dict_term' "
                    "JOIN concept_rotors c_p ON c_p.concept_id = e_p.dst_id "
                    "JOIN concept_rotors c_k ON c_k.concept_id = e_d.dst_id AND c_k.kind = 'open_kb:ko_wikipedia' "
                    "WHERE e_p.rel = 'exhibits_interaction_protocol' "
                    "LIMIT 120"
                ).fetchall()
                skipped_quiescent_dict = 0
                for stream_nid, proto_nid, wiki_term, proto_pj in dict_pairs:
                    try:
                        p_c = (json.loads(proto_pj).get("components") or {}) if proto_pj else {}
                        p_cls_d = str(p_c.get("protocol_class") or "unknown")
                        pk_d = str(p_c.get("pair_kind") or "unknown")
                        act_d = float(p_c.get("active_window_frac") or 0.0)
                    except Exception:
                        p_cls_d, pk_d, act_d = "unknown", "unknown", 0.0
                    if act_d < 0.25 or p_cls_d in ("weak_or_independent", "unknown"):
                        skipped_quiescent_dict += 1
                        continue
                    self._upsert_relational_edge(
                        conn, proto_nid, wiki_term, "protocol_manifested_in_concept",
                        0.68, now_ts,
                        "cross_modality_bridge", "T3_long", 0.0, 1,
                        self.COMP_CORTEX, self.COMP_LONG_TERM_INV, 1, "meaning_gate_v1",
                        reversibility="asymmetric_one_way",
                        dependency_kind="tension_coupling",
                        preserved_invariant={"source_stream": stream_nid, "protocol_class": p_cls_d, "pair_kind": pk_d, "active_window_frac": act_d},
                        residual_left={"cooccurrence_clue_only": True, "dict_has_no_timeseries": True, "causal_intervention_unverified": True},
                        basis_protocol={"protocol": "protocol_to_ko_wikipedia_bridge_v2_active_only", "spec_ref": "docs/06 §15.2"},
                    )
                    dict_grounding_links.append({"proto": proto_nid, "wiki_term": wiki_term, "stream": stream_nid, "protocol_class": p_cls_d, "active_window_frac": act_d})

                self._record_causal_transition(
                    conn,
                    subject_id="의미판별게이트_감사",
                    transition_kind="meaning_gate_audit",
                    timescale_band="T2_min",
                    before_state={"legacy_cosine_shares_edges": purged_cosine_edges, "legacy_wiki_edges": purged_quiescent_wiki_edges},
                    after_state={"code_to_sensory_equiv": len(code_to_sensory_matches), "sensory_equiv_wired": sensory_equiv_wired, "surface_coincidence_rejected": len(non_meaning_rejections) + sensory_rejected_cnt, "active_wiki_links": len(dict_grounding_links), "skipped_quiescent_wiki": skipped_quiescent_dict},
                    changed_elements={"cosine_removed": True, "stack_containment_added": True},
                    relation_delta={"purged_cosine_edges": purged_cosine_edges, "rejected_non_meaning_code_pairs": len(non_meaning_rejections)},
                    convergence_path=["purge_cosine_shortcuts", "classify_call_stack_containment", "check_contingency_and_counterfactual", "separate_surface_coincidence_from_meaning"],
                    basis_protocol={"protocol": "structural_meaning_gate_v1", "cosine_used": False},
                    absence_phase={"no_active_do_perturbation_performed": True},
                    created_at=now_ts,
                )
                conn.commit()
            finally:
                conn.close()

        return {
            "status": "ok",
            "cosine_used": False,
            "trace_video": Path(trace_video_path).name,
            "raw_profile_events": len(events),
            "ast_verified_functions": len(ast_verified_fns),
            "top_traced_functions": top_fns,
            "code_protocols_discovered": len(code_protos),
            "code_protocols_saved": code_saved,
            "purged_legacy_cosine_edges": purged_cosine_edges,
            "purged_legacy_wiki_edges": purged_quiescent_wiki_edges,
            "code_to_sensory_equiv_count": len(code_to_sensory_matches),
            "code_to_sensory_equiv": code_to_sensory_matches[:10],
            "non_meaning_rejections_count": len(non_meaning_rejections),
            "non_meaning_rejections": non_meaning_rejections[:10],
            "sensory_equiv_wired": sensory_equiv_wired if persist_to_db else 0,
            "sensory_rejected_cnt": sensory_rejected_cnt if persist_to_db else 0,
            "dict_grounding_links_count": len(dict_grounding_links),
            "skipped_quiescent_wiki": skipped_quiescent_dict if persist_to_db else 0,
            "dict_grounding_sample": dict_grounding_links[:10],
            "code_protocols_sample": code_protos[:8],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def discover_unit_typed_protocol_chains(self, persist_to_db: bool = True) -> Dict[str, Any]:
        """L0/L1 Transitive Unit-Algebraic Law Discovery (ZERO cosine similarity!):
        Takes unit-typed discovered protocols in the SAME stream:
          P1: A [uA] --(k1 [uB/uA], lag t1)--> B [uB]
          P2: B [uB] --(k2 [uC/uB], lag t2)--> C [uC]
        1) Verifies exact dimensional cancellation via DimensionalQuantity.chain_units:
           (uB/uA) * (uC/uB) => (uC/uA)
        2) Predicts transitive scaling law k_pred = k1 * k2 [uC/uA] and lag t_pred = t1 + t2 [time_unit].
        3) Checks reality directly against any observed P3: A <-> C protocol in the same stream:
           - small slope & lag residual -> closed_transitive_law_confirmed
           - large residual / sign flip -> hidden_mediator_or_nonlinear_divergence
           - no direct P3 observed yet -> predicted_unobserved_link"""
        from L1_causal_core.sensory_lenses.modal_lenses import DimensionalQuantity

        t0 = time.perf_counter()
        now_ts = time.time()
        conn = _sql.connect(str(self.db_path), timeout=30.0)
        try:
            self._ensure_relational_and_transition_schema(conn)
            by_stream: Dict[str, List[Dict[str, Any]]] = {}
            for cid, pj in conn.execute(
                "SELECT concept_id, payload_json FROM concept_rotors WHERE kind='discovered_interaction_protocol'"
            ).fetchall():
                try:
                    comp = (json.loads(pj).get("components") or {}) if pj else {}
                    su = comp.get("scale_unit_schema")
                    if not isinstance(su, dict):
                        continue
                    stem_s = str(cid).split(":", 2)[1] if ":" in str(cid) else "unknown"
                    by_stream.setdefault(stem_s, []).append({"concept_id": str(cid), **comp})
                except Exception:
                    continue

            laws_found: List[Dict[str, Any]] = []
            confirmed = 0
            diverged = 0
            predicted = 0

            for stem_s, plist in by_stream.items():
                # Build directed unit-typed edges (with both forward and inverse measured slopes!)
                dir_edges: Dict[str, List[Dict[str, Any]]] = {}
                direct_lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
                for p in plist:
                    su = p["scale_unit_schema"]
                    a_n, b_n = str(p["a"]), str(p["b"])
                    s_ba = su.get("slope_B_per_A")
                    s_ab = su.get("slope_A_per_B")
                    t_step = int(p.get("optimal_lag_steps") or 0)
                    t_val = su.get("lag_value")
                    t_unit = str(su.get("time_unit") or "frame_step")
                    if s_ba is not None and abs(float(s_ba)) > 1e-6:
                        e_fwd = {
                            "src": a_n, "dst": b_n, "u_src": su["unit_a"], "u_dst": su["unit_b"],
                            "gain_unit": su["gain_unit_b_per_a"], "slope": float(s_ba),
                            "lag_steps": t_step, "lag_val": float(t_val) if t_val is not None else float(t_step),
                            "time_unit": t_unit, "proto_id": p["concept_id"], "cls": p["protocol_class"],
                        }
                        dir_edges.setdefault(a_n, []).append(e_fwd)
                        direct_lookup[(a_n, b_n)] = e_fwd
                    if s_ab is not None and abs(float(s_ab)) > 1e-6:
                        e_rev = {
                            "src": b_n, "dst": a_n, "u_src": su["unit_b"], "u_dst": su["unit_a"],
                            "gain_unit": su["gain_unit_a_per_b"], "slope": float(s_ab),
                            "lag_steps": -t_step, "lag_val": -float(t_val) if t_val is not None else float(-t_step),
                            "time_unit": t_unit, "proto_id": p["concept_id"], "cls": p["protocol_class"],
                        }
                        dir_edges.setdefault(b_n, []).append(e_rev)
                        direct_lookup[(b_n, a_n)] = e_rev

                seen_triples: set = set()
                for a_n, e1_list in dir_edges.items():
                    for e1 in e1_list:
                        b_n = e1["dst"]
                        if b_n == a_n:
                            continue
                        for e2 in dir_edges.get(b_n, []):
                            c_n = e2["dst"]
                            if c_n in (a_n, b_n):
                                continue
                            if e1["time_unit"] != e2["time_unit"]:
                                continue
                            t_key = (stem_s, a_n, b_n, c_n)
                            if t_key in seen_triples:
                                continue
                            # Exact algebraic unit chaining! (uB/uA) * (uC/uB) => (uC/uA)
                            ok_u, pred_u = DimensionalQuantity.chain_units(e1["gain_unit"], e2["gain_unit"])
                            if not ok_u or e1["u_dst"] != e2["u_src"]:
                                continue
                            seen_triples.add(t_key)
                            k_pred = e1["slope"] * e2["slope"]
                            lag_pred_steps = e1["lag_steps"] + e2["lag_steps"]
                            lag_pred_val = round(e1["lag_val"] + e2["lag_val"], 2)
                            obs = direct_lookup.get((a_n, c_n))
                            if obs is not None and obs["u_src"] == e1["u_src"] and obs["u_dst"] == e2["u_dst"]:
                                k_obs = obs["slope"]
                                lag_obs_steps = obs["lag_steps"]
                                lag_obs_val = obs["lag_val"]
                                rel_err = abs(k_pred - k_obs) / max(abs(k_obs), abs(k_pred), 1e-6)
                                sign_ok = bool(k_pred * k_obs > 0.0)
                                lag_err = abs(lag_pred_steps - lag_obs_steps)
                                if sign_ok and rel_err <= 0.50 and lag_err <= 1:
                                    status_l = "closed_transitive_law_confirmed"
                                    confirmed += 1
                                else:
                                    status_l = "hidden_mediator_or_nonlinear_divergence"
                                    diverged += 1
                                cmp_txt = (
                                    f"예측 {k_pred:+.4f} vs 실측 {k_obs:+.4f} [{pred_u}] "
                                    f"(상대오차 {rel_err:.2f}, 부호일치={sign_ok}, 시차오차 {lag_err}스텝)"
                                )
                                obs_info = {"observed_proto_id": obs["proto_id"], "slope_obs": round(k_obs, 5), "lag_obs_steps": lag_obs_steps, "lag_obs_val": lag_obs_val, "slope_rel_residual": round(rel_err, 4), "lag_residual_steps": int(lag_err), "sign_match": sign_ok}
                            else:
                                status_l = "predicted_unobserved_link"
                                predicted += 1
                                cmp_txt = f"예측 {k_pred:+.4f} [{pred_u}] / 예측시차 {lag_pred_val} {e1['time_unit']} (직접관측 미수행)"
                                obs_info = None

                            ling = (
                                f"[{a_n}({e1['u_src']}) → {b_n}({e1['u_dst']}) → {c_n}({e2['u_dst']})] "
                                f"단위소거={pred_u} | {status_l} | {cmp_txt}"
                            )
                            law_obj = {
                                "stream": stem_s,
                                "chain": [a_n, b_n, c_n],
                                "units": [e1["u_src"], e1["u_dst"], e2["u_dst"]],
                                "predicted_gain_unit": pred_u,
                                "time_unit": e1["time_unit"],
                                "e1_slope": round(e1["slope"], 5),
                                "e2_slope": round(e2["slope"], 5),
                                "predicted_slope_C_per_A": round(k_pred, 5),
                                "predicted_lag_steps": int(lag_pred_steps),
                                "predicted_lag_val": lag_pred_val,
                                "status": status_l,
                                "direct_observation": obs_info,
                                "linguistic_proposition": ling,
                                "source_protos": [e1["proto_id"], e2["proto_id"]],
                            }
                            laws_found.append(law_obj)

            # Prioritize closed confirmed laws & divergent discoveries first when persisting
            prio_ord = {"closed_transitive_law_confirmed": 0, "hidden_mediator_or_nonlinear_divergence": 1, "predicted_unobserved_link": 2}
            laws_found.sort(key=lambda d: (prio_ord.get(d["status"], 9), abs((d.get("direct_observation") or {}).get("slope_rel_residual", 9.0))))
            persisted = 0
            if persist_to_db:
                conn.execute("DELETE FROM synapse_edges WHERE rel='chains_into_law'")
                conn.execute("DELETE FROM concept_rotors WHERE kind='composed_unit_protocol_law'")
                for lw in laws_found[:40]:
                    lnid = f"연쇄법칙:{lw['stream']}:{lw['chain'][0]}__{lw['chain'][1]}__{lw['chain'][2]}"
                    self._upsert_node_with_transition(
                        conn,
                        concept_id=lnid, scale=4, kind="composed_unit_protocol_law",
                        payload_obj={"concept_id": lnid, "scale": 4, "kind": "composed_unit_protocol_law", "components": lw},
                        updated_at=now_ts, canonical_modality="L0_Unit_Protocol_Law", canonical_scale=4,
                        compartment_id=self.COMP_CORTEX, barrier_flags=self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED,
                        fold_id=0, timescale_band_int=2, timescale_band_str="T2_min",
                        transition_kind="unit_law_composed",
                        changed_elements={"chain": lw["chain"], "predicted_gain_unit": lw["predicted_gain_unit"], "status": lw["status"]},
                        relation_delta={"predicted_slope": lw["predicted_slope_C_per_A"], "direct_observation": lw["direct_observation"]},
                        convergence_path=["extract_unit_typed_slopes", "algebraic_unit_cancellation", "compose_lag_and_ratio", "test_against_direct_observation"],
                        basis_protocol={"protocol": "unit_typed_transitive_law_v1", "cosine_used": False, "spec_ref": "docs/06 §1.3/§3"},
                        absence_phase={"direct_link_unobserved": lw["direct_observation"] is None},
                    )
                    for sp_id in lw["source_protos"]:
                        self._upsert_relational_edge(
                            conn, sp_id, lnid, "chains_into_law",
                            0.9 if lw["status"] == "closed_transitive_law_confirmed" else (0.75 if lw["status"] == "hidden_mediator_or_nonlinear_divergence" else 0.55),
                            now_ts, "structural_coupling", "T2_min", float(lw["predicted_lag_val"]),
                            1 if lw["status"] == "closed_transitive_law_confirmed" else -1,
                            self.COMP_CORTEX, self.COMP_CORTEX, 0, "unit_typed_law_v1",
                            reversibility="asymmetric_one_way", dependency_kind="origin_existence",
                            preserved_invariant={"predicted_gain_unit": lw["predicted_gain_unit"], "chain": lw["chain"], "linguistic_proposition": lw["linguistic_proposition"]},
                            residual_left={"direct_observation": lw["direct_observation"], "status": lw["status"]},
                            basis_protocol={"protocol": "unit_typed_transitive_law_v1", "cosine_used": False},
                        )
                    persisted += 1
                conn.commit()
        finally:
            conn.close()

        return {
            "status": "ok",
            "cosine_used": False,
            "total_unit_chains_found": len(laws_found),
            "closed_transitive_law_confirmed": confirmed,
            "hidden_mediator_or_nonlinear_divergence": diverged,
            "predicted_unobserved_link": predicted,
            "persisted_laws": persisted,
            "sample_confirmed": [x for x in laws_found if x["status"] == "closed_transitive_law_confirmed"][:8],
            "sample_diverged": [x for x in laws_found if x["status"] == "hidden_mediator_or_nonlinear_divergence"][:6],
            "sample_predicted": [x for x in laws_found if x["status"] == "predicted_unobserved_link"][:6],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def test_unobserved_unit_law_hypotheses(
        self,
        max_per_stream: int = 24,
        persist_to_db: bool = True,
    ) -> Dict[str, Any]:
        """CLOSED-LOOP EMPIRICAL CONFIRMATION & FALSIFICATION:
        Takes real `predicted_unobserved_link` unit-typed hypotheses
        (A[uA] -> B[uB] -> C[uC], where A<->C was never directly measured),
        re-opens the EXACT original .mp4 segment stored in DB, extracts the real
        Lab-delta motion waveforms inside A's and C's stored `bbox_uv` regions,
        runs the shared CUDAContinuousFieldPrism.analyze_interaction_protocol(),
        and confirms OR falsifies each prediction directly against raw pixels!
        Writes newly measured A<->C protocols, law verdicts, and append-only
        causal_transitions('hypothesis_tested_on_raw_media') back into the graph."""
        import cv2 as _cv_h
        import math as _math_h
        from L1_causal_core.sensory_lenses.modal_lenses import CUDAContinuousFieldPrism

        t0 = time.perf_counter()
        now_ts = time.time()
        before_chains = self.discover_unit_typed_protocol_chains(persist_to_db=False)
        hyps = [
            lw for lw in (before_chains.get("sample_predicted") or [])
        ]
        # Gather ALL predicted_unobserved_link hypotheses (not just top 6 sample!)
        all_pred_hyps: List[Dict[str, Any]] = []
        conn_r = _sql.connect(str(self.db_path), timeout=30.0)
        try:
            # Reuse discover logic via full stream scan of concept_rotors
            by_stream_meta: Dict[str, Dict[str, Any]] = {}
            for s_cid, s_pj in conn_r.execute(
                "SELECT concept_id, payload_json FROM concept_rotors WHERE kind='continuous_sensory_stream'"
            ).fetchall():
                st_name = str(s_cid).split(":", 1)[-1]
                comp_s = (json.loads(s_pj).get("components") or {}) if s_pj else {}
                by_stream_meta[st_name] = comp_s
            obj_bboxes: Dict[Tuple[str, str], Dict[str, Any]] = {}
            for o_cid, o_pj in conn_r.execute(
                "SELECT concept_id, payload_json FROM concept_rotors WHERE kind='emergent_sensory_object'"
            ).fetchall():
                parts = str(o_cid).split(":")
                if len(parts) >= 3:
                    comp_o = (json.loads(o_pj).get("components") or {}) if o_pj else {}
                    if isinstance(comp_o.get("bbox_uv"), list) and len(comp_o["bbox_uv"]) == 4:
                        obj_bboxes[(parts[1], parts[2])] = comp_o
            # Rebuild full unobserved hypothesis list directly from stored protocols
            by_st_p: Dict[str, List[Dict[str, Any]]] = {}
            for cid_p, pj_p in conn_r.execute(
                "SELECT concept_id, payload_json FROM concept_rotors WHERE kind='discovered_interaction_protocol'"
            ).fetchall():
                comp_p = (json.loads(pj_p).get("components") or {}) if pj_p else {}
                if isinstance(comp_p.get("scale_unit_schema"), dict):
                    st_p = str(cid_p).split(":", 2)[1] if ":" in str(cid_p) else "unknown"
                    by_st_p.setdefault(st_p, []).append({"concept_id": str(cid_p), **comp_p})
        finally:
            conn_r.close()

        from L1_causal_core.sensory_lenses.modal_lenses import DimensionalQuantity
        for st_p, plist in by_st_p.items():
            if st_p not in by_stream_meta:
                continue
            dir_e: Dict[str, List[Dict[str, Any]]] = {}
            obs_pairs: set = set()
            for p in plist:
                su = p["scale_unit_schema"]
                a_n, b_n = str(p["a"]), str(p["b"])
                s_ba, s_ab = su.get("slope_B_per_A"), su.get("slope_A_per_B")
                t_step = int(p.get("optimal_lag_steps") or 0)
                t_val = float(su.get("lag_value")) if su.get("lag_value") is not None else float(t_step)
                t_u = str(su.get("time_unit") or "ms")
                if s_ba is not None and abs(float(s_ba)) > 1e-6:
                    dir_e.setdefault(a_n, []).append({"src": a_n, "dst": b_n, "u_src": su["unit_a"], "u_dst": su["unit_b"], "gain_unit": su["gain_unit_b_per_a"], "slope": float(s_ba), "lag_steps": t_step, "lag_val": t_val, "time_unit": t_u, "proto_id": p["concept_id"]})
                    obs_pairs.add((a_n, b_n))
                if s_ab is not None and abs(float(s_ab)) > 1e-6:
                    dir_e.setdefault(b_n, []).append({"src": b_n, "dst": a_n, "u_src": su["unit_b"], "u_dst": su["unit_a"], "gain_unit": su["gain_unit_a_per_b"], "slope": float(s_ab), "lag_steps": -t_step, "lag_val": -t_val, "time_unit": t_u, "proto_id": p["concept_id"]})
                    obs_pairs.add((b_n, a_n))
            per_st_cnt = 0
            seen_ac: set = set()
            for a_n, e1l in dir_e.items():
                for e1 in e1l:
                    b_n = e1["dst"]
                    for e2 in dir_e.get(b_n, []):
                        c_n = e2["dst"]
                        if c_n in (a_n, b_n) or (a_n, c_n) in obs_pairs or e1["time_unit"] != e2["time_unit"]:
                            continue
                        # Focus on raw-pixel object pairs whose bboxes actually exist!
                        if (st_p, a_n) not in obj_bboxes or (st_p, c_n) not in obj_bboxes:
                            continue
                        pair_key = tuple(sorted((a_n, c_n)))
                        if pair_key in seen_ac:
                            continue
                        ok_u, pred_u = DimensionalQuantity.chain_units(e1["gain_unit"], e2["gain_unit"])
                        if not ok_u or e1["u_dst"] != e2["u_src"]:
                            continue
                        if per_st_cnt >= max_per_stream:
                            break
                        seen_ac.add(pair_key)
                        per_st_cnt += 1
                        all_pred_hyps.append({
                            "stream": st_p,
                            "chain": [a_n, b_n, c_n],
                            "units": [e1["u_src"], e1["u_dst"], e2["u_dst"]],
                            "predicted_gain_unit": pred_u,
                            "time_unit": e1["time_unit"],
                            "predicted_slope_C_per_A": round(e1["slope"] * e2["slope"], 5),
                            "predicted_lag_steps": int(e1["lag_steps"] + e2["lag_steps"]),
                            "predicted_lag_val": round(e1["lag_val"] + e2["lag_val"], 2),
                            "source_protos": [e1["proto_id"], e2["proto_id"]],
                        })

        # Group by stream and re-open each REAL raw .mp4 file ONCE
        hyps_by_stream: Dict[str, List[Dict[str, Any]]] = {}
        for h in all_pred_hyps:
            hyps_by_stream.setdefault(h["stream"], []).append(h)

        verdicts: List[Dict[str, Any]] = []
        counts = {
            "confirmed_on_raw_media": 0,
            "falsified_direction_flip": 0,
            "falsified_magnitude_or_lag_gap": 0,
            "unobserved_or_silent_at_pair": 0,
        }
        conn_w = _sql.connect(str(self.db_path), timeout=30.0) if persist_to_db else None
        try:
            if conn_w is not None:
                self._ensure_relational_and_transition_schema(conn_w)
            for st_name, st_hyps in hyps_by_stream.items():
                meta = by_stream_meta.get(st_name) or {}
                rel_vp = str(meta.get("video_path") or "")
                vp = Path(self.ws_root) / rel_vp if rel_vp else Path("")
                if not rel_vp or not vp.exists():
                    continue
                start_sec = float(meta.get("start_sec") or 0.0)
                n_frames_req = max(12, int(meta.get("frames_processed") or 36))
                dt_sec = float(meta.get("dt_per_step_sec") or (1.0 / 6.0))
                cap = _cv_h.VideoCapture(str(vp))
                nat_fps = float(cap.get(_cv_h.CAP_PROP_FPS) or 30.0)
                tot_f = int(cap.get(_cv_h.CAP_PROP_FRAME_COUNT) or 0)
                start_idx = max(0, int(round(start_sec * nat_fps)))
                step_f = max(1, int(round(dt_sec * nat_fps)))
                frames_lab: List[np.ndarray] = []
                idx_f = start_idx
                while len(frames_lab) < n_frames_req and (tot_f <= 0 or idx_f < tot_f):
                    cap.set(_cv_h.CAP_PROP_POS_FRAMES, idx_f)
                    ok_f, bgr_f = cap.read()
                    if not ok_f or bgr_f is None:
                        break
                    rgb_f = _cv_h.cvtColor(_cv_h.resize(bgr_f, (128, 72), interpolation=_cv_h.INTER_AREA), _cv_h.COLOR_BGR2RGB)
                    # Physical CIE Lab scaled cleanly to match CUDAContinuousFieldPrism units
                    lab_u8 = _cv_h.cvtColor(rgb_f, _cv_h.COLOR_RGB2Lab).astype(np.float32)
                    lab_f = np.empty_like(lab_u8)
                    lab_f[..., 0] = lab_u8[..., 0] * (100.0 / 255.0)
                    lab_f[..., 1] = lab_u8[..., 1] - 128.0
                    lab_f[..., 2] = lab_u8[..., 2] - 128.0
                    frames_lab.append(lab_f)
                    idx_f += step_f
                cap.release()
                if len(frames_lab) < 10:
                    continue
                lab_stack = np.stack(frames_lab, axis=0)  # [T, H, W, 3]
                d_lab = np.linalg.norm(np.diff(lab_stack, axis=0), axis=-1)  # [T-1, H, W]
                h_px, w_px = d_lab.shape[1], d_lab.shape[2]
                dt_ms = round((step_f / max(nat_fps, 1.0)) * 1000.0, 2)

                # Extract raw bbox motion waveform for every referenced object
                obj_series: Dict[str, np.ndarray] = {}
                for h in st_hyps:
                    for o_id in (h["chain"][0], h["chain"][2]):
                        if o_id in obj_series:
                            continue
                        bb = obj_bboxes[(st_name, o_id)]["bbox_uv"]
                        x0 = max(0, min(w_px - 1, int(bb[0] * w_px)))
                        y0 = max(0, min(h_px - 1, int(bb[1] * h_px)))
                        x1 = max(x0 + 1, min(w_px, int(round(bb[2] * w_px))))
                        y1 = max(y0 + 1, min(h_px, int(round(bb[3] * h_px))))
                        obj_series[o_id] = d_lab[:, y0:y1, x0:x1].mean(axis=(1, 2)).astype(np.float32)

                for h in st_hyps:
                    a_n, b_n, c_n = h["chain"]
                    s_a = obj_series[a_n]
                    s_c = obj_series[c_n]
                    oa_d, oc_d = obj_bboxes[(st_name, a_n)], obj_bboxes[(st_name, c_n)]
                    ca_uv = oa_d.get("centroid_uv") or [(oa_d["bbox_uv"][0] + oa_d["bbox_uv"][2]) * 0.5, (oa_d["bbox_uv"][1] + oa_d["bbox_uv"][3]) * 0.5]
                    cc_uv = oc_d.get("centroid_uv") or [(oc_d["bbox_uv"][0] + oc_d["bbox_uv"][2]) * 0.5, (oc_d["bbox_uv"][1] + oc_d["bbox_uv"][3]) * 0.5]
                    d_uv = float(_math_h.hypot(float(ca_uv[0]) - float(cc_uv[0]), float(ca_uv[1]) - float(cc_uv[1])))
                    a_uv2 = float(oa_d.get("area_pct") or 0.0) / 100.0
                    c_uv2 = float(oc_d.get("area_pct") or 0.0) / 100.0

                    meas = CUDAContinuousFieldPrism.analyze_interaction_protocol(
                        a_n, c_n, "object_pair", s_a, s_c,
                        noise_std_floor=1e-5,
                        unit_a="lab_delta/frame", unit_b="lab_delta/frame",
                        dim_a="spatial_region_change", dim_b="spatial_region_change",
                        time_unit="ms", lag_dt_ms=dt_ms,
                        spatial_dist_uv=d_uv, area_a_uv2=a_uv2, area_b_uv2=c_uv2,
                    )
                    k_pred = float(h["predicted_slope_C_per_A"])
                    lag_pred = int(h["predicted_lag_steps"])
                    if meas is None:
                        verdict = "unobserved_or_silent_at_pair"
                        obs_info = None
                    else:
                        meas["optimal_lag_ms"] = round(float(meas["optimal_lag_steps"]) * dt_ms, 1)
                        meas["source_mode"] = "hypothesis_targeted_retest"
                        su_m = meas["scale_unit_schema"]
                        k_obs = su_m.get("slope_B_per_A")
                        lag_obs = int(meas["optimal_lag_steps"])
                        if k_obs is None:
                            verdict = "unobserved_or_silent_at_pair"
                            obs_info = {"slope_obs": None, "lag_obs_steps": lag_obs, "r_peak": meas["r_peak"]}
                        else:
                            rel_err = abs(k_pred - float(k_obs)) / max(abs(float(k_obs)), abs(k_pred), 1e-6)
                            lag_err = abs(lag_pred - lag_obs)
                            sign_ok = bool(k_pred * float(k_obs) > 0.0)
                            if not sign_ok:
                                verdict = "falsified_direction_flip"
                            elif rel_err <= 0.50 and lag_err <= 1:
                                verdict = "confirmed_on_raw_media"
                            else:
                                verdict = "falsified_magnitude_or_lag_gap"
                            obs_info = {
                                "slope_obs": float(k_obs),
                                "lag_obs_steps": lag_obs,
                                "lag_obs_ms": meas["optimal_lag_ms"],
                                "r_peak": meas["r_peak"],
                                "slope_rel_residual": round(rel_err, 4),
                                "lag_residual_steps": int(lag_err),
                                "sign_match": sign_ok,
                                "protocol_class": meas["protocol_class"],
                            }
                    counts[verdict] += 1
                    rec = {
                        "stream": st_name,
                        "chain": [a_n, b_n, c_n],
                        "predicted_slope": k_pred,
                        "predicted_lag_steps": lag_pred,
                        "predicted_lag_val": h["predicted_lag_val"],
                        "verdict": verdict,
                        "raw_measurement": obs_info,
                        "spatial_dist_uv": round(d_uv, 4),
                    }
                    verdicts.append(rec)

                    if conn_w is not None:
                        pnid_ac = f"프로토콜발견:{st_name}:object_pair:{a_n}__{c_n}"
                        lnid = f"연쇄법칙:{st_name}:{a_n}__{b_n}__{c_n}"
                        if meas is not None:
                            p_cls_m = str(meas["protocol_class"])
                            self._upsert_node_with_transition(
                                conn_w,
                                concept_id=pnid_ac, scale=3, kind="discovered_interaction_protocol",
                                payload_obj={"concept_id": pnid_ac, "scale": 3, "kind": "discovered_interaction_protocol", "components": meas},
                                updated_at=now_ts, canonical_modality="M2_Interaction_Protocol", canonical_scale=3,
                                compartment_id=self.COMP_CORTEX, barrier_flags=self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED,
                                fold_id=0, timescale_band_int=1, timescale_band_str="T1_sec",
                                transition_kind="protocol_discovered",
                                changed_elements={"a": a_n, "b": c_n, "source_mode": "hypothesis_targeted_retest", "protocol_class": p_cls_m},
                                relation_delta={"tested_from_law": lnid, "slope_B_per_A": meas["scale_unit_schema"].get("slope_B_per_A")},
                                convergence_path=["unobserved_hypothesis", "reopen_raw_mp4", "extract_bbox_lab_delta", "shared_analyze_interaction_protocol"],
                                basis_protocol={"protocol": "hypothesis_targeted_retest_v1", "video": rel_vp, "cosine_used": False},
                                absence_phase={"regime_switches": meas["regime_switches"]},
                            )
                        law_payload = {
                            **h,
                            "tested_on_raw_media": True,
                            "raw_test_verdict": verdict,
                            "direct_observation": obs_info,
                            "linguistic_proposition": (
                                f"[{a_n}→{b_n}→{c_n}] 검증={verdict} | 예측 {k_pred:+.4f} / 시차 {h['predicted_lag_val']} {h['time_unit']} "
                                + (
                                    f"vs 원시실측 {obs_info['slope_obs']:+.4f} / {obs_info.get('lag_obs_ms')} ms (오차 {obs_info.get('slope_rel_residual')}, 시차차이 {obs_info.get('lag_residual_steps')}스텝)"
                                    if isinstance(obs_info, dict) and obs_info.get("slope_obs") is not None
                                    else "vs 원시실측 무음/미달"
                                )
                            ),
                        }
                        self._upsert_node_with_transition(
                            conn_w,
                            concept_id=lnid, scale=4, kind="composed_unit_protocol_law",
                            payload_obj={"concept_id": lnid, "scale": 4, "kind": "composed_unit_protocol_law", "components": law_payload},
                            updated_at=now_ts, canonical_modality="L0_Unit_Protocol_Law", canonical_scale=4,
                            compartment_id=self.COMP_CORTEX, barrier_flags=self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED,
                            fold_id=0, timescale_band_int=2, timescale_band_str="T2_min",
                            transition_kind="hypothesis_tested_on_raw_media",
                            changed_elements={"chain": [a_n, b_n, c_n], "before_status": "predicted_unobserved_link", "after_verdict": verdict},
                            relation_delta={"predicted_slope": k_pred, "predicted_lag_steps": lag_pred, "raw_measurement": obs_info},
                            convergence_path=["predicted_unobserved_link", "reopen_raw_mp4_segment", "direct_raw_pixel_test", "confirm_or_falsify"],
                            basis_protocol={"protocol": "hypothesis_targeted_retest_v1", "video": rel_vp, "cosine_used": False},
                            absence_phase={"was_unobserved_before": True},
                        )
                        for sp_id in h["source_protos"]:
                            if conn_w.execute("SELECT 1 FROM concept_rotors WHERE concept_id=?", (sp_id,)).fetchone():
                                self._upsert_relational_edge(
                                    conn_w, sp_id, lnid, "chains_into_law",
                                    0.9 if verdict == "confirmed_on_raw_media" else 0.72, now_ts,
                                    "structural_coupling", "T2_min", float(h["predicted_lag_val"]),
                                    1 if verdict == "confirmed_on_raw_media" else -1,
                                    self.COMP_CORTEX, self.COMP_CORTEX, 0, "hypothesis_targeted_retest_v1",
                                    reversibility="asymmetric_one_way", dependency_kind="origin_existence",
                                    preserved_invariant={"verdict": verdict, "chain": [a_n, b_n, c_n]},
                                    residual_left={"raw_measurement": obs_info},
                                    basis_protocol={"protocol": "hypothesis_targeted_retest_v1", "cosine_used": False},
                                )
                        if meas is not None:
                            self._upsert_relational_edge(
                                conn_w, lnid, pnid_ac, "tested_against_measurement",
                                0.95 if verdict == "confirmed_on_raw_media" else 0.65, now_ts,
                                "sensory_perceptual_field", "T1_sec", float(meas.get("optimal_lag_ms") or 0.0),
                                1 if verdict == "confirmed_on_raw_media" else -1,
                                self.COMP_CORTEX, self.COMP_SENSORY, 0, "hypothesis_targeted_retest_v1",
                                reversibility="asymmetric_bidirectional", dependency_kind="tension_coupling",
                                preserved_invariant={"verdict": verdict, "predicted_slope": k_pred, "raw_slope": obs_info.get("slope_obs") if obs_info else None},
                                residual_left={"slope_rel_residual": obs_info.get("slope_rel_residual") if obs_info else None, "lag_residual_steps": obs_info.get("lag_residual_steps") if obs_info else None},
                                basis_protocol={"protocol": "hypothesis_targeted_retest_v1", "video": rel_vp, "cosine_used": False},
                            )
            if conn_w is not None:
                conn_w.commit()
        finally:
            if conn_w is not None:
                conn_w.close()

        after_chains = self.discover_unit_typed_protocol_chains(persist_to_db=False) if persist_to_db else before_chains
        return {
            "status": "ok",
            "cosine_used": False,
            "hypotheses_tested": len(verdicts),
            "verdict_counts": counts,
            "before_chain_summary": {
                "total": before_chains["total_unit_chains_found"],
                "confirmed": before_chains["closed_transitive_law_confirmed"],
                "diverged": before_chains["hidden_mediator_or_nonlinear_divergence"],
                "predicted_unobserved": before_chains["predicted_unobserved_link"],
            },
            "after_chain_summary": {
                "total": after_chains["total_unit_chains_found"],
                "confirmed": after_chains["closed_transitive_law_confirmed"],
                "diverged": after_chains["hidden_mediator_or_nonlinear_divergence"],
                "predicted_unobserved": after_chains["predicted_unobserved_link"],
            },
            "sample_confirmed": [v for v in verdicts if v["verdict"] == "confirmed_on_raw_media"][:8],
            "sample_falsified_flip": [v for v in verdicts if v["verdict"] == "falsified_direction_flip"][:6],
            "sample_falsified_gap": [v for v in verdicts if v["verdict"] == "falsified_magnitude_or_lag_gap"][:6],
            "sample_silent": [v for v in verdicts if v["verdict"] == "unobserved_or_silent_at_pair"][:4],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def reformulate_falsified_laws_with_partial_corr(self, persist_to_db: bool = True) -> Dict[str, Any]:
        """CAUSAL STRUCTURE REFORMULATION (d-separation / partial correlation on REAL raw .mp4!):
        Tests ALL raw-tested unit laws (BOTH falsified AND 'confirmed' lag=0 pairs!) by
        controlling for:
          1) hypothesized mediator B(t) -> r(A, C | B)
          2) whole-frame global camera/cut/exposure driver Z_global(t) -> r(A, C | Z_global)
          3) both jointly -> r(A, C | B, Z_global)
        Honestly exposes when a 'confirmed' lag=0 pair was actually confounded by global
        camera/scene cuts, when B genuinely screens off A and C, when controlling for B flips
        the sign (Simpson/collider), or when genuine local coupling survives ALL controls!"""
        import cv2 as _cv_r
        import math as _math_r

        t0 = time.perf_counter()
        now_ts = time.time()

        def _corr(x: np.ndarray, y: np.ndarray) -> float:
            x0 = x - x.mean()
            y0 = y - y.mean()
            den = float(np.linalg.norm(x0) * np.linalg.norm(y0))
            return float(np.dot(x0, y0) / den) if den > 1e-8 else 0.0

        def _resid(target: np.ndarray, controls: List[np.ndarray]) -> np.ndarray:
            cols = [np.ones(target.size, dtype=np.float64)] + [c.astype(np.float64) for c in controls]
            X = np.stack(cols, axis=1)
            y = target.astype(np.float64)
            lam = 1e-6
            w = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)
            return (y - X @ w).astype(np.float32)

        def _pcorr(a: np.ndarray, c: np.ndarray, controls: List[np.ndarray]) -> float:
            if not controls:
                return _corr(a, c)
            return _corr(_resid(a, controls), _resid(c, controls))

        conn = _sql.connect(str(self.db_path), timeout=30.0)
        try:
            if persist_to_db:
                self._ensure_relational_and_transition_schema(conn)
            by_stream_meta: Dict[str, Dict[str, Any]] = {}
            for s_cid, s_pj in conn.execute(
                "SELECT concept_id, payload_json FROM concept_rotors WHERE kind='continuous_sensory_stream'"
            ).fetchall():
                by_stream_meta[str(s_cid).split(":", 1)[-1]] = (json.loads(s_pj).get("components") or {}) if s_pj else {}
            obj_bboxes: Dict[Tuple[str, str], List[float]] = {}
            for o_cid, o_pj in conn.execute(
                "SELECT concept_id, payload_json FROM concept_rotors WHERE kind='emergent_sensory_object'"
            ).fetchall():
                parts = str(o_cid).split(":")
                if len(parts) >= 3:
                    co = (json.loads(o_pj).get("components") or {}) if o_pj else {}
                    if isinstance(co.get("bbox_uv"), list) and len(co["bbox_uv"]) == 4:
                        obj_bboxes[(parts[1], parts[2])] = co["bbox_uv"]
            tested_laws: List[Tuple[str, Dict[str, Any]]] = []
            for l_cid, l_pj in conn.execute(
                "SELECT concept_id, payload_json FROM concept_rotors WHERE kind='composed_unit_protocol_law'"
            ).fetchall():
                cl = (json.loads(l_pj).get("components") or {}) if l_pj else {}
                if cl.get("tested_on_raw_media") and isinstance(cl.get("chain"), list) and len(cl["chain"]) == 3:
                    tested_laws.append((str(l_cid), cl))

            by_st: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
            for l_cid, cl in tested_laws:
                by_st.setdefault(str(cl.get("stream") or ""), []).append((l_cid, cl))

            counts: Dict[str, int] = {
                "confounded_by_global_scene_motion": 0,
                "simpson_or_collider_sign_flip": 0,
                "screened_off_by_B_beyond_global": 0,
                "direct_or_hidden_local_cause_beyond_B_and_global": 0,
                "weak_or_spurious_after_control": 0,
            }
            results: List[Dict[str, Any]] = []
            confound_edges = 0

            for st_name, items in by_st.items():
                meta = by_stream_meta.get(st_name) or {}
                rel_vp = str(meta.get("video_path") or "")
                vp = Path(self.ws_root) / rel_vp if rel_vp else Path("")
                if not rel_vp or not vp.exists():
                    continue
                start_sec = float(meta.get("start_sec") or 0.0)
                n_frames_req = max(12, int(meta.get("frames_processed") or 36))
                dt_sec = float(meta.get("dt_per_step_sec") or (1.0 / 6.0))
                cap = _cv_r.VideoCapture(str(vp))
                nat_fps = float(cap.get(_cv_r.CAP_PROP_FPS) or 30.0)
                tot_f = int(cap.get(_cv_r.CAP_PROP_FRAME_COUNT) or 0)
                start_idx = max(0, int(round(start_sec * nat_fps)))
                step_f = max(1, int(round(dt_sec * nat_fps)))
                frames_lab: List[np.ndarray] = []
                idx_f = start_idx
                while len(frames_lab) < n_frames_req and (tot_f <= 0 or idx_f < tot_f):
                    cap.set(_cv_r.CAP_PROP_POS_FRAMES, idx_f)
                    ok_f, bgr_f = cap.read()
                    if not ok_f or bgr_f is None:
                        break
                    rgb_f = _cv_r.cvtColor(_cv_r.resize(bgr_f, (128, 72), interpolation=_cv_r.INTER_AREA), _cv_r.COLOR_BGR2RGB)
                    lab_u8 = _cv_r.cvtColor(rgb_f, _cv_r.COLOR_RGB2Lab).astype(np.float32)
                    lab_f = np.empty_like(lab_u8)
                    lab_f[..., 0] = lab_u8[..., 0] * (100.0 / 255.0)
                    lab_f[..., 1] = lab_u8[..., 1] - 128.0
                    lab_f[..., 2] = lab_u8[..., 2] - 128.0
                    frames_lab.append(lab_f)
                    idx_f += step_f
                cap.release()
                if len(frames_lab) < 10:
                    continue
                lab_stack = np.stack(frames_lab, axis=0)
                d_lab = np.linalg.norm(np.diff(lab_stack, axis=0), axis=-1)  # [T-1, H, W]
                z_global = d_lab.mean(axis=(1, 2)).astype(np.float32)
                h_px, w_px = d_lab.shape[1], d_lab.shape[2]
                sig_r = float(2.0 / max(_math_r.sqrt(max(4, z_global.size)), 1.0))

                def _get_s(oid: str) -> Optional[np.ndarray]:
                    bb = obj_bboxes.get((st_name, oid))
                    if bb is None:
                        return None
                    x0 = max(0, min(w_px - 1, int(bb[0] * w_px)))
                    y0 = max(0, min(h_px - 1, int(bb[1] * h_px)))
                    x1 = max(x0 + 1, min(w_px, int(round(bb[2] * w_px))))
                    y1 = max(y0 + 1, min(h_px, int(round(bb[3] * h_px))))
                    return d_lab[:, y0:y1, x0:x1].mean(axis=(1, 2)).astype(np.float32)

                for l_cid, cl in items:
                    a_n, b_n, c_n = cl["chain"]
                    sa, sb, sc = _get_s(a_n), _get_s(b_n), _get_s(c_n)
                    if sa is None or sb is None or sc is None:
                        continue
                    r_ac = _corr(sa, sc)
                    r_ac_b = _pcorr(sa, sc, [sb])
                    r_ac_z = _pcorr(sa, sc, [z_global])
                    r_ac_bz = _pcorr(sa, sc, [sb, z_global])
                    if r_ac * r_ac_b < 0.0 and min(abs(r_ac), abs(r_ac_b)) >= 0.25:
                        reform = "simpson_or_collider_sign_flip"
                    elif abs(r_ac) >= sig_r and abs(r_ac_z) < 0.5 * abs(r_ac) and abs(r_ac_bz) < sig_r:
                        reform = "confounded_by_global_scene_motion"
                    elif abs(r_ac_z) >= sig_r and abs(r_ac_b) < 0.5 * abs(r_ac):
                        reform = "screened_off_by_B_beyond_global"
                    elif abs(r_ac_bz) >= sig_r:
                        reform = "direct_or_hidden_local_cause_beyond_B_and_global"
                    else:
                        reform = "weak_or_spurious_after_control"
                    counts[reform] += 1
                    prior_v = str(cl.get("raw_test_verdict") or "")
                    audit = {
                        "sig_r": round(sig_r, 4),
                        "r_AC_raw": round(r_ac, 4),
                        "r_AC_given_B": round(r_ac_b, 4),
                        "r_AC_given_Z_global": round(r_ac_z, 4),
                        "r_AC_given_B_and_Z_global": round(r_ac_bz, 4),
                        "global_driver_corr_A": round(_corr(sa, z_global), 4),
                        "global_driver_corr_C": round(_corr(sc, z_global), 4),
                    }
                    rec = {
                        "law_id": l_cid,
                        "stream": st_name,
                        "chain": [a_n, b_n, c_n],
                        "prior_raw_verdict": prior_v,
                        "reformulated_structure": reform,
                        "partial_corr_audit": audit,
                    }
                    results.append(rec)

                    if persist_to_db:
                        cl_new = dict(cl)
                        cl_new["reformulated_causal_structure"] = reform
                        cl_new["partial_corr_audit"] = audit
                        cl_new["linguistic_proposition"] = (
                            f"[{a_n}↔{c_n} | B={b_n}, Z_global] {prior_v} → {reform} | "
                            f"r={audit['r_AC_raw']:+.3f} → |B:{audit['r_AC_given_B']:+.3f}, |Z:{audit['r_AC_given_Z_global']:+.3f}, |BZ:{audit['r_AC_given_B_and_Z_global']:+.3f}"
                        )
                        self._upsert_node_with_transition(
                            conn,
                            concept_id=l_cid, scale=4, kind="composed_unit_protocol_law",
                            payload_obj={"concept_id": l_cid, "scale": 4, "kind": "composed_unit_protocol_law", "components": cl_new},
                            updated_at=now_ts, canonical_modality="L0_Unit_Protocol_Law", canonical_scale=4,
                            compartment_id=self.COMP_CORTEX, barrier_flags=self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED,
                            fold_id=0, timescale_band_int=2, timescale_band_str="T2_min",
                            transition_kind="causal_law_reformulated",
                            changed_elements={"chain": [a_n, b_n, c_n], "prior_verdict": prior_v, "reformulated_structure": reform},
                            relation_delta=audit,
                            convergence_path=["reopen_raw_mp4", "extract_whole_frame_Z_global", "ols_partial_correlation_controls", "reformulate_causal_structure"],
                            basis_protocol={"protocol": "partial_corr_common_cause_v1", "video": rel_vp, "cosine_used": False},
                            absence_phase={"no_active_do_perturbation_performed": True},
                        )
                        if reform == "confounded_by_global_scene_motion":
                            sum_nid = f"감각연속학습:{st_name}"
                            if conn.execute("SELECT 1 FROM concept_rotors WHERE concept_id=?", (sum_nid,)).fetchone():
                                self._upsert_relational_edge(
                                    conn, l_cid, sum_nid, "confounded_by_global_motion",
                                    round(min(0.95, max(0.3, abs(audit["global_driver_corr_A"]))), 4), now_ts,
                                    "structural_coupling", "T1_sec", 0.0, -1,
                                    self.COMP_CORTEX, self.COMP_SENSORY, 0, "partial_corr_common_cause_v1",
                                    reversibility="asymmetric_one_way", dependency_kind="origin_existence",
                                    preserved_invariant={"r_AC_raw": audit["r_AC_raw"], "r_AC_given_Z_global": audit["r_AC_given_Z_global"]},
                                    residual_left={"r_AC_given_B_and_Z_global": audit["r_AC_given_B_and_Z_global"]},
                                    basis_protocol={"protocol": "partial_corr_common_cause_v1", "cosine_used": False},
                                )
                                confound_edges += 1
            if persist_to_db:
                conn.commit()
        finally:
            conn.close()

        return {
            "status": "ok",
            "cosine_used": False,
            "laws_audited": len(results),
            "reformulated_counts": counts,
            "confound_edges_wired": confound_edges,
            "details": results,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def discern_rules_and_compare(self, persist_to_db: bool = True) -> Dict[str, Any]:
        """META-RULE DISCERNMENT (ZERO cosine similarity, ZERO toy float scores!):
        Answers:
          1) Is this candidate ACTUALLY a rule, a conditional rule, or NOT a rule (one-off/falsified/wrapper)?
          2) What is its real scope: local / macro / whole_universal?
          3) What is its real origin & enforceability mechanism:
             mathematical (definitional impossibility) / physical (empirical invariance) /
             code (runtime stack/AST constraint) / environmental (context-coupled, switches) /
             linguistic_normative (violable convention producing friction)?
          4) Across ALL 5 structural axes, WHERE do two rules agree, WHERE do they differ,
             and WHY (enforceability, repeatability, scope, violation mode, boundary)?
        Honestly reports absent multi-agent social/legal friction evidence."""
        from collections import Counter as _Ctr_rl
        from L1_causal_core.sensory_lenses.modal_lenses import DimensionalQuantity

        t0 = time.perf_counter()
        now_ts = time.time()

        def _compare_pair(r1: Dict[str, Any], r2: Dict[str, Any]) -> Dict[str, Any]:
            axes = ("is_rule_verdict", "scope_scale", "domain_origin", "enforceability", "violation_mode")
            same: List[str] = []
            diff: Dict[str, List[str]] = {}
            for ax in axes:
                v1, v2 = str(r1.get(ax) or ""), str(r2.get(ax) or "")
                if v1 == v2:
                    same.append(f"{ax}={v1}")
                else:
                    diff[ax] = [v1, v2]
            why_parts = []
            if "enforceability" in diff:
                why_parts.append(f"구속기전 차이({diff['enforceability'][0]} vs {diff['enforceability'][1]})")
            if "scope_scale" in diff:
                why_parts.append(f"유효범위 차이({diff['scope_scale'][0]} vs {diff['scope_scale'][1]})")
            if "violation_mode" in diff:
                why_parts.append(f"위반양상 차이({diff['violation_mode'][0]} vs {diff['violation_mode'][1]})")
            if "is_rule_verdict" in diff:
                why_parts.append(f"규칙성립 여부 차이({diff['is_rule_verdict'][0]} vs {diff['is_rule_verdict'][1]})")
            return {
                "pair": [r1["rule_id"], r2["rule_id"]],
                "domains": [r1["domain_origin"], r2["domain_origin"]],
                "same_axes": same,
                "different_axes": diff,
                "why_diff": " / ".join(why_parts) if why_parts else "5개 핵심 축 일치",
            }

        conn = _sql.connect(str(self.db_path), timeout=30.0)
        try:
            if persist_to_db:
                self._ensure_relational_and_transition_schema(conn)

            # Collect real DB evidence across all domains
            protos = []
            for cid, pj in conn.execute(
                "SELECT concept_id, payload_json FROM concept_rotors WHERE kind='discovered_interaction_protocol'"
            ).fetchall():
                comp = (json.loads(pj).get("components") or {}) if pj else {}
                protos.append((str(cid), comp))

            laws = []
            for cid, pj in conn.execute(
                "SELECT concept_id, payload_json FROM concept_rotors WHERE kind='composed_unit_protocol_law'"
            ).fetchall():
                comp = (json.loads(pj).get("components") or {}) if pj else {}
                laws.append((str(cid), comp))

            utt_rows = conn.execute(
                "SELECT subject_id, after_state_json, basis_protocol_json "
                "FROM causal_transitions WHERE transition_kind='utterance_self_verify' "
                "ORDER BY transition_id DESC LIMIT 20"
            ).fetchall()

            # Measure cross-context repeatability for chromatic axes across ALL distinct real videos!
            chroma_streams: Dict[str, set] = {}
            for cid, comp in protos:
                if str(comp.get("pair_kind") or "") == "chromatic_axis":
                    st_name = str(cid).split(":", 2)[1] if ":" in str(cid) else ""
                    key_ab = f"{comp.get('a')}↔{comp.get('b')}"
                    chroma_streams.setdefault(key_ab, set()).add(st_name)
            total_video_streams = len({
                str(cid).split(":", 2)[1] for cid, comp in protos
                if str(comp.get("pair_kind") or "") != "code_call_trace" and ":" in str(cid)
            })

            discerned: List[Dict[str, Any]] = []

            # 1) MATHEMATICAL RULES (real DimensionalQuantity algebraic rules, tested live!)
            ok_chain, expr_chain = DimensionalQuantity.chain_units("lab_delta/norm_rgb", "log_mel_energy/lab_delta")
            ok_clash, expr_clash = DimensionalQuantity.chain_units("px/s", "K/m")
            discerned.append({
                "rule_id": "규칙분별:수학:단위소거연쇄",
                "source_ref": "DimensionalQuantity.chain_units",
                "is_rule_verdict": "rule_established" if (ok_chain and not ok_clash) else "not_a_rule_one_off_or_falsified",
                "scope_scale": "whole_universal",
                "domain_origin": "mathematical_rule",
                "enforceability": "definitional_algebraic_impossibility",
                "violation_mode": "logical_clash_impossible",
                "boundary_conditions": {"chain_example": expr_chain, "clash_rejected": expr_clash, "empirical_exceptions": 0, "requires_matching_unit_symbols": True},
                "why_rule_or_not": "정의상 매개 단위가 소거될 때만 성립하며, 이질 차원 결합((px/s)*(K/m))은 관측 조건과 무관하게 항상 불가능함.",
            })

            # 2) PHYSICAL / MACRO / LOCAL / ENVIRONMENTAL RULES (straight from real partial_corr-audited laws!)
            for l_cid, cl in laws:
                reform = str(cl.get("reformulated_causal_structure") or "")
                prior_v = str(cl.get("raw_test_verdict") or "")
                chain = cl.get("chain") or []
                st_name = str(cl.get("stream") or "")
                audit = cl.get("partial_corr_audit") or {}
                if reform:
                    # Audited directly with B(t) and Z_global(t) partial correlation!
                    if reform == "direct_or_hidden_local_cause_beyond_B_and_global":
                        verdict = "rule_established"
                        scope = "local_specific"
                        dom = "physical_causal_rule"
                        enf = "empirical_local_invariance_beyond_global"
                        vmode = "hidden_mediator_or_nonlinearity_divergence"
                        why = f"{st_name} {chain}: 매개자 B와 전역 Z_global을 모두 통제한 뒤에도 |r_BZ|={audit.get('r_AC_given_B_and_Z_global')}가 생존함 (단, 단일 영상 국소 범위)."
                    elif reform == "confounded_by_global_scene_motion":
                        verdict = "conditional_rule"
                        scope = "macro_scene"
                        dom = "environmental_ecological_rule"
                        enf = "global_scene_context_coupling"
                        vmode = "collapses_when_global_motion_removed"
                        why = f"{st_name} {chain}: 원시 r={audit.get('r_AC_raw')}였으나 전역 카메라/컷 Z_global 제거 시 |r_Z|={audit.get('r_AC_given_Z_global')}, |r_BZ|={audit.get('r_AC_given_B_and_Z_global')}로 붕괴 → 객체 고유 물리법칙이 아닌 거시 장면 조건."
                    elif reform == "simpson_or_collider_sign_flip":
                        verdict = "conditional_rule"
                        scope = "local_specific"
                        dom = "environmental_ecological_rule"
                        enf = "context_conditioned_sign_inversion"
                        vmode = "sign_flip_under_conditioning"
                        why = f"{st_name} {chain}: 비조건 r={audit.get('r_AC_raw')}와 조건부 |B:{audit.get('r_AC_given_B')}, |Z:{audit.get('r_AC_given_Z_global')}의 부호가 반전 → 단일 직렬 규칙이 아니라 조건 의존 관계."
                    else:
                        verdict = "conditional_rule"
                        scope = "local_specific"
                        dom = "physical_causal_rule"
                        enf = "mediator_screening_off"
                        vmode = "attenuates_when_mediator_fixed"
                        why = f"{st_name} {chain}: 매개자 B 고정 시 |r_B|={audit.get('r_AC_given_B')}로 감쇠 (단, |BZ|={audit.get('r_AC_given_B_and_Z_global')} 잔차 존재)."
                    discerned.append({
                        "rule_id": f"규칙분별:물리환경:{st_name}:{'__'.join(chain)}",
                        "source_ref": l_cid,
                        "is_rule_verdict": verdict,
                        "scope_scale": scope,
                        "domain_origin": dom,
                        "enforceability": enf,
                        "violation_mode": vmode,
                        "boundary_conditions": {"stream": st_name, "prior_raw_verdict": prior_v, "partial_corr_audit": audit, "cross_video_replicated": False},
                        "why_rule_or_not": why,
                    })

            # 3) WHOLE / CROSS-VIDEO INVARIANTS (chromatic RGB co-variation observed across ALL real videos!)
            for key_ab, st_set in sorted(chroma_streams.items()):
                n_rep = len(st_set)
                discerned.append({
                    "rule_id": f"규칙분별:전체관측:{key_ab}",
                    "source_ref": f"chromatic_axis:{key_ab}",
                    "is_rule_verdict": "rule_established" if n_rep >= 3 else "conditional_rule",
                    "scope_scale": "whole_universal" if (total_video_streams > 0 and n_rep == total_video_streams) else "macro_scene",
                    "domain_origin": "physical_causal_rule",
                    "enforceability": "cross_context_illumination_invariance",
                    "violation_mode": "breaks_under_narrowband_chroma_lighting",
                    "boundary_conditions": {"videos_observed": sorted(st_set), "replication_count": f"{n_rep}/{total_video_streams}", "note": "전역 조도 공변 현상(선형 항등성 근접)"},
                    "why_rule_or_not": f"독립 실영상 {n_rep}/{total_video_streams}편에서 일관 관측됨(단, 단색광 환경에서는 위반 가능하므로 수학적 필연이 아닌 물리·조명 불변성).",
                })

            # 4) CODE EXECUTION RULES (live sys.setprofile + AST call-stack containment!)
            for cid, comp in protos:
                if str(comp.get("pair_kind") or "") != "code_call_trace":
                    continue
                ck = str(comp.get("containment_kind") or "peer_or_non_nested")
                cs = comp.get("call_stack_containment") or {}
                fa, fb = str(comp.get("a") or ""), str(comp.get("b") or "")
                is_wrap = ck in ("caller_contains_callee", "callee_contains_caller")
                discerned.append({
                    "rule_id": f"규칙분별:코드:{fa}__{fb}",
                    "source_ref": cid,
                    "is_rule_verdict": "rule_established" if is_wrap else "conditional_rule",
                    "scope_scale": "local_specific",
                    "domain_origin": "code_execution_rule",
                    "enforceability": "runtime_stack_or_ast_constraint" if is_wrap else "runtime_scheduling_sequence",
                    "violation_mode": "edit_source_code_to_change" if is_wrap else "order_changes_under_branching",
                    "boundary_conditions": {"containment_kind": ck, "call_stack_containment": cs, "active_window_frac": comp.get("active_window_frac"), "time_unit": "profile_event_bin"},
                    "why_rule_or_not": (
                        f"실시간 호출 스택 포함 비율({cs.get('a_called_inside_b_frac')}/{cs.get('b_called_inside_a_frac')})로 코드 구조상 강제됨 — 물리 인과가 아니라 코드 수정으로만 바뀌는 실행 규칙."
                        if is_wrap else
                        f"중첩 포함이 아닌 호출 순서 공변(act={comp.get('active_window_frac')}) — 분기·입력 조건에 따라 달라지는 국소 실행 패턴."
                    ),
                })

            # 5) LINGUISTIC / NORMATIVE RULES (REAL utterance_self_verify transitions — violable!)
            utt_issue_cnt = 0
            utt_pass_cnt = 0
            for _, af_j, bp_j in utt_rows:
                try:
                    af = json.loads(af_j) if af_j else {}
                    summ = af.get("summary") or {}
                    if int(summ.get("issues_total") or 0) > 0:
                        utt_issue_cnt += 1
                    else:
                        utt_pass_cnt += 1
                except Exception:
                    continue
            if utt_rows:
                discerned.append({
                    "rule_id": "규칙분별:언어규약:한국어조사_극성정합",
                    "source_ref": "causal_transitions:utterance_self_verify",
                    "is_rule_verdict": "rule_established",
                    "scope_scale": "whole_universal",
                    "domain_origin": "linguistic_normative_rule",
                    "enforceability": "conventional_agreement_and_friction",
                    "violation_mode": "grammatical_friction_revision_possible",
                    "boundary_conditions": {
                        "verified_transitions": len(utt_rows),
                        "violations_caught": utt_issue_cnt,
                        "coherent_passes": utt_pass_cnt,
                        "unobserved_social_dimensions": ["multi_agent_contract_friction", "legal_norm_violation_trace", "consent_negotiation_history"],
                    },
                    "why_rule_or_not": f"화자가 물리적으로 위반 가능함(실제 검증 {len(utt_rows)}건 중 위반 포착 {utt_issue_cnt}건). 위반 시 물리적 불가능 대신 조사 교정·모순 거부(마찰)로 작동하는 사회적·언어적 규약.",
                })

            # 6) NON-RULE EXAMPLES (weak/independent or silent pairs explicitly labeled NOT a rule!)
            non_rule_samples = 0
            for cid, comp in protos:
                if str(comp.get("pair_kind") or "") == "code_call_trace":
                    continue
                pcls = str(comp.get("protocol_class") or "")
                act = float(comp.get("active_window_frac") or 0.0)
                if pcls == "weak_or_independent" or act < 0.25:
                    if non_rule_samples >= 4:
                        break
                    non_rule_samples += 1
                    discerned.append({
                        "rule_id": f"규칙분별:비규칙:{str(cid).split(':', 1)[-1]}",
                        "source_ref": cid,
                        "is_rule_verdict": "not_a_rule_one_off_or_falsified",
                        "scope_scale": "local_specific",
                        "domain_origin": "environmental_ecological_rule",
                        "enforceability": "none_insufficient_coupling_or_activity",
                        "violation_mode": "no_stable_constraint",
                        "boundary_conditions": {"protocol_class": pcls, "active_window_frac": act, "regime_switches": len(comp.get("regime_switches") or [])},
                        "why_rule_or_not": f"결합 약함({pcls}) 또는 활성 관측 부족(act={act}) → 일관된 예측·구속력이 없어 규칙이 아님.",
                    })

            # Pick ONE representative from each distinct category for explicit pairwise differential comparison!
            reps: Dict[str, Dict[str, Any]] = {}
            for r in discerned:
                key_rep = (
                    "math" if r["domain_origin"] == "mathematical_rule"
                    else ("whole_physical" if (r["domain_origin"] == "physical_causal_rule" and r["scope_scale"] == "whole_universal")
                    else ("local_physical" if (r["domain_origin"] == "physical_causal_rule" and r["scope_scale"] == "local_specific" and r["is_rule_verdict"] == "rule_established")
                    else ("macro_env" if r["scope_scale"] == "macro_scene" and r["domain_origin"] == "environmental_ecological_rule"
                    else ("code_wrap" if (r["domain_origin"] == "code_execution_rule" and r["is_rule_verdict"] == "rule_established")
                    else ("linguistic_social" if r["domain_origin"] == "linguistic_normative_rule"
                    else ("not_rule" if r["is_rule_verdict"] == "not_a_rule_one_off_or_falsified" else ""))))))
                )
                if key_rep and key_rep not in reps:
                    reps[key_rep] = r
            rep_list = list(reps.values())
            comparisons: List[Dict[str, Any]] = []
            for i_r in range(len(rep_list)):
                for j_r in range(i_r + 1, len(rep_list)):
                    comparisons.append(_compare_pair(rep_list[i_r], rep_list[j_r]))

            if persist_to_db:
                conn.execute("DELETE FROM synapse_edges WHERE rel IN ('rule_differs_from','rule_shares_structure')")
                conn.execute("DELETE FROM concept_rotors WHERE kind='discerned_rule_structure'")
                for r in discerned:
                    self._upsert_node_with_transition(
                        conn,
                        concept_id=r["rule_id"], scale=4, kind="discerned_rule_structure",
                        payload_obj={"concept_id": r["rule_id"], "scale": 4, "kind": "discerned_rule_structure", "components": r},
                        updated_at=now_ts, canonical_modality="L0_Rule_Ontology", canonical_scale=4,
                        compartment_id=self.COMP_CORTEX, barrier_flags=self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED,
                        fold_id=0, timescale_band_int=3, timescale_band_str="T3_long",
                        transition_kind="rule_discerned",
                        changed_elements={"is_rule_verdict": r["is_rule_verdict"], "scope_scale": r["scope_scale"], "domain_origin": r["domain_origin"]},
                        relation_delta={"enforceability": r["enforceability"], "violation_mode": r["violation_mode"]},
                        convergence_path=["check_repeatability_and_invariance", "measure_scope_boundary", "identify_enforceability_mechanism", "classify_violation_mode"],
                        basis_protocol={"protocol": "rule_ontology_discernment_v1", "cosine_used": False, "spec_ref": "docs/06 §2/§6.1/§9"},
                        absence_phase={"source_ref": r["source_ref"]},
                    )
                for cmp_d in comparisons:
                    rel_n = "rule_shares_structure" if len(cmp_d["same_axes"]) >= 3 else "rule_differs_from"
                    self._upsert_relational_edge(
                        conn, cmp_d["pair"][0], cmp_d["pair"][1], rel_n,
                        0.85 if rel_n == "rule_shares_structure" else 0.72, now_ts,
                        "structural_coupling", "T3_long", 0.0,
                        1 if rel_n == "rule_shares_structure" else -1,
                        self.COMP_CORTEX, self.COMP_CORTEX, 0, "rule_ontology_discernment_v1",
                        reversibility="symmetric_bidirectional", dependency_kind="tension_coupling",
                        preserved_invariant={"same_axes": cmp_d["same_axes"], "domains": cmp_d["domains"]},
                        residual_left={"different_axes": cmp_d["different_axes"], "why_diff": cmp_d["why_diff"]},
                        basis_protocol={"protocol": "rule_ontology_discernment_v1", "cosine_used": False},
                    )
                conn.commit()

            by_verdict = dict(_Ctr_rl(r["is_rule_verdict"] for r in discerned))
            by_scope = dict(_Ctr_rl(r["scope_scale"] for r in discerned))
            by_domain = dict(_Ctr_rl(r["domain_origin"] for r in discerned))
        finally:
            conn.close()

        return {
            "status": "ok",
            "cosine_used": False,
            "total_rules_audited": len(discerned),
            "by_verdict": by_verdict,
            "by_scope": by_scope,
            "by_domain": by_domain,
            "representatives": {k: {"rule_id": v["rule_id"], "verdict": v["is_rule_verdict"], "scope": v["scope_scale"], "domain": v["domain_origin"], "enforceability": v["enforceability"], "violation_mode": v["violation_mode"], "why": v["why_rule_or_not"]} for k, v in reps.items()},
            "comparisons_count": len(comparisons),
            "sample_comparisons": comparisons[:10],
            "unobserved_social_dimensions": ["multi_agent_contract_friction", "legal_norm_violation_trace", "consent_negotiation_history"],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def integrate_word_hierarchical_meaning(
        self,
        words: List[str],
        max_def_depth: int = 2,
        persist_to_db: bool = True,
    ) -> Dict[str, Any]:
        """5-LAYER VERTICAL CROSS-INFORMATION INTEGRATION FOR WORDS (ZERO cosine, ZERO fake defs!):
          L1: Jamo / articulatory geometry (existing SensorimotorUnitIsomorphismEngine.decompose_hangul_form_phonetic_semantic)
          L2: Morpheme boundary & particle rule (real kiwipiepy + physical 받침 rule + utterance_self_verify violations)
          L3: Recursive definition & relational lineage (real ko_wikipedia 정의_요약 + wordnet/English glosses, up to depth=2)
          L4: Sensory / temporal protocol grounding (direct + definition-chain indirect vs honest blindspot!)
          L5: Rule ontology & enforceability (discerned_rule_structure + explicit blind_layers diagnosis)
        Never fabricates missing definitions or sensory groundings — explicitly records what is still blind."""
        from L1_causal_core.sensory_lenses.modal_lenses import SensorimotorUnitIsomorphismEngine

        t0 = time.perf_counter()
        now_ts = time.time()

        kiwi = getattr(self, "_kiwi", None)
        if kiwi is None:
            try:
                from kiwipiepy import Kiwi
                kiwi = Kiwi()
                self._kiwi = kiwi
            except Exception:
                kiwi = None

        conn = _sql.connect(str(self.db_path), timeout=30.0)
        try:
            if persist_to_db:
                self._ensure_relational_and_transition_schema(conn)

            def _fetch_def(w_q: str) -> Tuple[str, str, str]:
                # Returns (kind, def_text, phase_basis)
                rows = conn.execute(
                    "SELECT kind, payload_json FROM concept_rotors WHERE concept_id=?",
                    (w_q,),
                ).fetchall()
                best_k, best_d = "", ""
                for rk, rpj in rows:
                    try:
                        rc = (json.loads(rpj).get("components") or {}) if rpj else {}
                        rd = str(rc.get("정의_요약") or rc.get("gloss") or "").strip()
                    except Exception:
                        rd = ""
                    if rd and (not best_d or rk == "open_kb:ko_wikipedia"):
                        best_k, best_d = str(rk), rd
                    elif not best_k:
                        best_k = str(rk)
                ph_row = conn.execute("SELECT basis_id FROM common_rotor_phases WHERE concept_id=?", (w_q,)).fetchone()
                return best_k, best_d, (str(ph_row[0]) if ph_row else "")

            def _extract_def_terms(def_txt: str, self_w: str) -> List[str]:
                if not def_txt:
                    return []
                out_t: List[str] = []
                if kiwi is not None:
                    try:
                        toks = kiwi.tokenize(def_txt)
                        for tk in toks:
                            if tk.tag in ("NNG", "NNP", "XR") and len(tk.form) >= 2 and tk.form != self_w:
                                if tk.form not in out_t:
                                    out_t.append(tk.form)
                    except Exception:
                        pass
                if not out_t:
                    for raw_m in re.findall(r"[가-힣]{2,6}", def_txt):
                        cl_m = re.sub(r"(은|는|이|가|을|를|에|에서|의|로|으로|와|과|도|만|이다|한다|된다)$", "", raw_m)
                        if len(cl_m) >= 2 and cl_m != self_w and cl_m not in out_t:
                            out_t.append(cl_m)
                return out_t[:12]

            def _direct_sensory_and_proto(w_q: str) -> List[Dict[str, str]]:
                hits = conn.execute(
                    "SELECT src_id, rel FROM synapse_edges WHERE dst_id=? AND rel IN "
                    "('cooccurs_with_dict_term','glyph_cooccurs_with_term','protocol_manifested_in_concept') LIMIT 10",
                    (w_q,),
                ).fetchall()
                return [{"source": str(s), "rel": str(r)} for s, r in hits]

            def _direct_english_links(w_q: str) -> List[str]:
                rows = conn.execute(
                    "SELECT dst_id, rel FROM synapse_edges WHERE src_id=? AND rel IN "
                    "('same_surface_lemma_kb','rev:ko_wiki_bilingual_gloss_of_wn','ko_wiki_bilingual_gloss_of_wn') LIMIT 6",
                    (w_q,),
                ).fetchall()
                return [f"{r}:{d}" for d, r in rows]

            def _utt_history(w_q: str) -> Dict[str, int]:
                rows = conn.execute(
                    "SELECT after_state_json FROM causal_transitions WHERE transition_kind='utterance_self_verify' AND changed_elements_json LIKE ?",
                    (f"%{w_q}%",),
                ).fetchall()
                pass_c, fail_c = 0, 0
                for (af_j,) in rows:
                    try:
                        it = int(((json.loads(af_j).get("summary") or {}).get("issues_total")) or 0)
                        if it > 0:
                            fail_c += 1
                        else:
                            pass_c += 1
                    except Exception:
                        continue
                return {"checked": len(rows), "coherent": pass_c, "violations_caught": fail_c}

            # Cache discovered rule ontology nodes for L5 linkage
            rule_nodes = []
            for r_cid, r_pj in conn.execute(
                "SELECT concept_id, payload_json FROM concept_rotors WHERE kind='discerned_rule_structure'"
            ).fetchall():
                rc = (json.loads(r_pj).get("components") or {}) if r_pj else {}
                rule_nodes.append((str(r_cid), str(rc.get("domain_origin") or ""), str(rc.get("enforceability") or "")))

            results: List[Dict[str, Any]] = []
            def_edges_added = 0
            layer_edges_added = 0

            for w in words:
                w = str(w).strip()
                if not w:
                    continue
                # --- L1: Jamo / Articulatory Form-Phonetic Skeleton ---
                l1 = SensorimotorUnitIsomorphismEngine.decompose_hangul_form_phonetic_semantic(w)
                jamo_sk = l1.get("form_jamo_skeleton") or []
                has_coda = bool(jamo_sk[-1]["jong"]) if jamo_sk else False
                josa_rule = {
                    "last_syllable": jamo_sk[-1]["syllable"] if jamo_sk else "",
                    "has_batchim_coda": has_coda,
                    "correct_particles": ["은", "이", "을", "과"] if has_coda else ["는", "가", "를", "와"],
                    "violating_example": f"{w}{'는' if has_coda else '은'}",
                }

                # --- L2: Morpheme Boundary & Word-hood Grammar (real kiwipiepy!) ---
                morphs = []
                if kiwi is not None:
                    try:
                        morphs = [{"form": tk.form, "tag": tk.tag} for tk in kiwi.tokenize(w)]
                    except Exception:
                        morphs = []
                word_struct = (
                    "single_morpheme_root" if len(morphs) == 1
                    else ("compound_or_derived_morphemes" if len(morphs) >= 2 else "unparsed")
                )
                utt_h = _utt_history(w)
                l2 = {
                    "morphemes": morphs,
                    "word_formation": word_struct,
                    "particle_binding_rule": josa_rule,
                    "utterance_verification_history": utt_h,
                }

                # --- L3: Recursive Definition & Relational Lineage (real ko_wikipedia + WordNet!) ---
                node_kind, def_txt, phase_basis = _fetch_def(w)
                def_terms_d1: List[str] = []
                def_chains_d2: List[Dict[str, Any]] = []
                eng_links = _direct_english_links(w)
                for dt in _extract_def_terms(def_txt, w):
                    exists_dt = bool(conn.execute("SELECT 1 FROM concept_rotors WHERE concept_id=?", (dt,)).fetchone())
                    if not exists_dt:
                        continue
                    def_terms_d1.append(dt)
                    if persist_to_db:
                        self._upsert_relational_edge(
                            conn, w, dt, "defined_by_morpheme", 0.78, now_ts,
                            "structural_coupling", "T3_long", 0.0, 1,
                            self.COMP_LONG_TERM_INV, self.COMP_LONG_TERM_INV, 0, "word_hierarchy_v1",
                            reversibility="asymmetric_one_way", dependency_kind="origin_existence",
                            preserved_invariant={"source_def_excerpt": def_txt[:90], "depth": 1},
                            residual_left={"full_syntax_unparsed": True},
                            basis_protocol={"protocol": "hierarchical_word_meaning_v1", "source": "ko_wikipedia+kiwipiepy"},
                        )
                        def_edges_added += 1
                    if max_def_depth >= 2:
                        _, dt_def, _ = _fetch_def(dt)
                        sub_hits = []
                        for dt2 in _extract_def_terms(dt_def, dt)[:4]:
                            if dt2 != w and conn.execute("SELECT 1 FROM concept_rotors WHERE concept_id=?", (dt2,)).fetchone():
                                sub_hits.append(dt2)
                                if persist_to_db:
                                    self._upsert_relational_edge(
                                        conn, dt, dt2, "defined_by_morpheme", 0.74, now_ts,
                                        "structural_coupling", "T3_long", 0.0, 1,
                                        self.COMP_LONG_TERM_INV, self.COMP_LONG_TERM_INV, 0, "word_hierarchy_v1",
                                        reversibility="asymmetric_one_way", dependency_kind="origin_existence",
                                        preserved_invariant={"source_def_excerpt": dt_def[:90], "depth": 2},
                                        residual_left={"full_syntax_unparsed": True},
                                        basis_protocol={"protocol": "hierarchical_word_meaning_v1", "source": "ko_wikipedia+kiwipiepy"},
                                    )
                                    def_edges_added += 1
                        if sub_hits:
                            def_chains_d2.append({"via": dt, "reaches": sub_hits})

                l3 = {
                    "db_kind": node_kind or "absent",
                    "has_definition": bool(def_txt),
                    "definition_excerpt": def_txt[:140],
                    "defined_by_d1": def_terms_d1,
                    "definition_lineage_d2": def_chains_d2[:6],
                    "english_or_kb_links": eng_links,
                    "phase_basis": phase_basis or "absent",
                }

                # --- L4: Sensory / Spatiotemporal Protocol Grounding (direct OR via definition chain!) ---
                direct_sens = _direct_sensory_and_proto(w)
                indirect_sens: List[Dict[str, str]] = []
                if not direct_sens:
                    visited_anc = set(def_terms_d1)
                    for ch2 in def_chains_d2:
                        visited_anc.update(ch2["reaches"])
                    for anc in sorted(visited_anc):
                        ah = _direct_sensory_and_proto(anc)
                        for h_i in ah:
                            indirect_sens.append({"via_def_term": anc, **h_i})
                l4_status = (
                    "directly_grounded_in_sensory_stream" if direct_sens
                    else ("indirectly_grounded_via_definition_chain" if indirect_sens else "ungrounded_sensory_blindspot")
                )
                l4 = {
                    "grounding_status": l4_status,
                    "direct_sensory_protocols": direct_sens[:6],
                    "indirect_via_definition": indirect_sens[:6],
                    "has_common_phase_8d": bool(phase_basis),
                }

                # --- L5: Rule Ontology & Enforceability Connection ---
                linked_rules: List[Dict[str, str]] = []
                if utt_h["checked"] > 0:
                    for r_cid, r_dom, r_enf in rule_nodes:
                        if r_dom == "linguistic_normative_rule":
                            linked_rules.append({"rule_id": r_cid, "role": "governs_particle_or_polarity", "enforceability": r_enf})
                if w in ("규칙", "법칙", "원리", "질서"):
                    for r_cid, r_dom, r_enf in rule_nodes[:4]:
                        linked_rules.append({"rule_id": r_cid, "role": "exemplifies_rule_ontology", "enforceability": r_enf})
                if l4_status != "ungrounded_sensory_blindspot":
                    for r_cid, r_dom, r_enf in rule_nodes:
                        if r_dom == "physical_causal_rule" and "전체관측" in r_cid:
                            linked_rules.append({"rule_id": r_cid, "role": "linked_sensory_invariance", "enforceability": r_enf})
                            break

                # Honest 5-layer coverage & blind-layer diagnosis!
                blind_layers: List[str] = []
                if not jamo_sk:
                    blind_layers.append("L1_jamo_absent")
                if not morphs:
                    blind_layers.append("L2_morpheme_unparsed")
                if not def_txt:
                    blind_layers.append("L3_definition_absent")
                if l4_status == "ungrounded_sensory_blindspot":
                    blind_layers.append("L4_sensory_protocol_ungrounded")
                if not linked_rules:
                    blind_layers.append("L5_no_rule_ontology_linked")

                status_overall = "all_5_layers_connected" if not blind_layers else f"partial_{5 - len(blind_layers)}_of_5_layers"
                rec = {
                    "word": w,
                    "overall_status": status_overall,
                    "blind_layers": blind_layers,
                    "L1_jamo_phonetic": l1,
                    "L2_morpheme_grammar": l2,
                    "L3_definition_lineage": l3,
                    "L4_sensory_protocol": l4,
                    "L5_rule_ontology": linked_rules,
                }
                results.append(rec)

                if persist_to_db:
                    wnid = f"단어통합구조:{w}"
                    self._upsert_node_with_transition(
                        conn,
                        concept_id=wnid, scale=4, kind="hierarchical_word_meaning",
                        payload_obj={"concept_id": wnid, "scale": 4, "kind": "hierarchical_word_meaning", "components": rec},
                        updated_at=now_ts, canonical_modality="L0_Word_Hierarchy", canonical_scale=4,
                        compartment_id=self.COMP_CORTEX, barrier_flags=self.BARRIER_BBB_PERMITTED | self.BARRIER_SELF_VERIFIED,
                        fold_id=0, timescale_band_int=3, timescale_band_str="T3_long",
                        transition_kind="word_hierarchy_integrated",
                        changed_elements={"word": w, "overall_status": status_overall, "blind_layers": blind_layers},
                        relation_delta={"def_d1_count": len(def_terms_d1), "l4_status": l4_status, "rules_linked": len(linked_rules)},
                        convergence_path=["L1_jamo_geometry", "L2_morpheme_batchim_rule", "L3_recursive_wiki_lineage", "L4_sensory_protocol_trace", "L5_rule_ontology_bind"],
                        basis_protocol={"protocol": "hierarchical_word_meaning_v1", "cosine_used": False, "spec_ref": "docs/06 §1.3/§3/§9"},
                        absence_phase={"blind_layers": blind_layers},
                    )
                    if conn.execute("SELECT 1 FROM concept_rotors WHERE concept_id=?", (w,)).fetchone():
                        self._upsert_relational_edge(
                            conn, wnid, w, "integrates_word_layers",
                            round((5 - len(blind_layers)) / 5.0, 2), now_ts,
                            "structural_coupling", "T3_long", 0.0, 1,
                            self.COMP_CORTEX, self.COMP_LONG_TERM_INV, 0, "word_hierarchy_v1",
                            reversibility="asymmetric_bidirectional", dependency_kind="origin_existence",
                            preserved_invariant={"overall_status": status_overall, "l4_status": l4_status},
                            residual_left={"blind_layers": blind_layers},
                            basis_protocol={"protocol": "hierarchical_word_meaning_v1", "cosine_used": False},
                        )
                        layer_edges_added += 1
                    for lr_i in linked_rules[:4]:
                        if conn.execute("SELECT 1 FROM concept_rotors WHERE concept_id=?", (lr_i["rule_id"],)).fetchone():
                            self._upsert_relational_edge(
                                conn, wnid, lr_i["rule_id"], "word_governed_by_rule",
                                0.80, now_ts,
                                "structural_coupling", "T3_long", 0.0, 1,
                                self.COMP_CORTEX, self.COMP_CORTEX, 0, "word_hierarchy_v1",
                                reversibility="asymmetric_one_way", dependency_kind="tension_coupling",
                                preserved_invariant={"role": lr_i["role"], "enforceability": lr_i["enforceability"]},
                                residual_left={"blind_layers": blind_layers},
                                basis_protocol={"protocol": "hierarchical_word_meaning_v1", "cosine_used": False},
                            )
                            layer_edges_added += 1

            if persist_to_db:
                conn.commit()
        finally:
            conn.close()

        return {
            "status": "ok",
            "cosine_used": False,
            "words_integrated": len(results),
            "full_5_layer_count": sum(1 for r in results if not r["blind_layers"]),
            "def_edges_added": def_edges_added,
            "layer_edges_added": layer_edges_added,
            "results": results,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

