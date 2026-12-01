#!/usr/bin/env python3
"""
Open-World Autonomous Explorer (Real Internet + Real OS Tool Discovery + Emergent Dial Growth)
==============================================================================================
Breaks out of pre-baked synthetic arrays and fixed test cages by giving Elysia an
actual **Open Autonomous Exploration Loop** against external reality:

  1. Real Host OS Tool Introspection & Trial-and-Error Discovery:
     - Probes the actual host environment (`PATH`, installed binaries) instead of
       relying solely on hardcoded tool wrappers.
     - Runs safe introspection (`--version` / `-version`), observes real stdout/stderr
       friction, and crystallizes verified executable tool protocols into persistent
       `SensoryNeuralAddressWeb` memory.

  2. Curiosity-Driven Live Internet Exploration (Multi-Hop, Zero Pre-Scripted Answers):
     - Queries real live external knowledge/media endpoints (Wikipedia REST / Search API,
       Wikimedia Commons) starting from an open curiosity seed.
     - Extracts real concepts, physical/SI units mentioned in real articles, and
       linked unknown concepts to autonomously choose the NEXT exploration hop!

  3. Real External Friction -> Dual-Rotor Dial Crystallization -> Persistent Growth:
     - Encodes each real external discovery into a multi-axis sensory/unit/structural
       observation vector and tests it against Elysia's ALREADY-KNOWN dials
       (`DualRotorDialLearner` + `DimensionalUnitRotor`).
     - When real external reality contradicts existing dials (`closure_err > tau`),
       crystallizes a BRAND-NEW emergent dial and persists all discovered tools,
       web knowledge addresses, synapses, and emergent dials to disk so Elysia
       genuinely accumulates experience across runs!
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[3]
L1_DIR = ROOT_DIR / "L1_causal_field"
if str(L1_DIR) not in sys.path:
    sys.path.insert(0, str(L1_DIR))

from core.physics.causal_fractal_rotor import expm_skew
from core.physics.dimensional_unit_rotor import DimensionalUnitRotor
from core.physics.dual_rotor_dial_learner import DualRotorDialLearner
from core.physics.sensory_neural_address_web import SensoryNeuralAddressWeb


OPEN_WORLD_LEDGER = ROOT_DIR / "data" / "open_sandbox" / "elysia_open_world_ledger.json"
OPEN_WORLD_DB = ROOT_DIR / "data" / "open_sandbox" / "elysia_open_world_web.db"

USER_AGENT = "ElysiaOpenWorldExplorer/1.0 (https://github.com/ioas0316-cloud/Elysia-studio)"


class OpenWorldAutonomousExplorer:
    """
    Autonomous explorer that discovers real OS tools, fetches real unseen external
    knowledge/media from the live internet, grounds discoveries in units & language,
    crystallizes emergent dials from real friction, and chooses its own next hop.
    """

    def __init__(
        self,
        ledger_path: Path = OPEN_WORLD_LEDGER,
        db_path: Path = OPEN_WORLD_DB,
        dim: int = 8,
    ) -> None:
        self.ledger_path = Path(ledger_path)
        self.db_path = Path(db_path)
        self.dim = dim
        self.unit_rotor = DimensionalUnitRotor()
        self.dial_learner = DualRotorDialLearner(dim=dim, prefer_cuda=True)
        self.dial_learner.register_plane_dial("PRIOR_CONSERVATION", "보존 기저 (0^1)", 0, 1)
        self.dial_learner.register_plane_dial("PRIOR_FLOW", "흐름 기저 (1^2)", 1, 2)
        self.web = SensoryNeuralAddressWeb(db_path=self.db_path, dim=dim)
        self.ledger = self._load_ledger()

    def _load_ledger(self) -> Dict[str, Any]:
        if self.ledger_path.exists():
            try:
                return json.loads(self.ledger_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "discovered_tools": {},
            "visited_topics": [],
            "emergent_dials": [],
            "exploration_history": [],
        }

    def _save_ledger(self) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.ledger["updated_ts"] = time.time()
        self.ledger_path.write_text(json.dumps(self.ledger, indent=2, ensure_ascii=False), encoding="utf-8")

    def close(self) -> None:
        self.web.close()

    # =========================================================================
    # 1. REAL HOST OS TOOL AUTONOMOUS DISCOVERY & TRIAL-AND-ERROR INTROSPECTION
    # =========================================================================
    def discover_host_tools(
        self,
        candidates: Sequence[str] = ("python", "node", "git", "ffmpeg", "ffprobe", "blender", "curl", "tar"),
    ) -> Dict[str, Any]:
        """
        Probes the live host OS to discover what real executables exist, tests them
        with safe version introspection, records real friction (missing/failed vs
        verified), and persists them as callable tool addresses in `SensoryNeuralAddressWeb`.
        """
        discovered: Dict[str, Any] = {}
        extra_paths = [
            Path("C:/Program Files/Blender Foundation/Blender 5.3/blender.exe"),
        ]
        for tool in candidates:
            exe = shutil.which(tool)
            if not exe and tool == "blender":
                for ep in extra_paths:
                    if ep.exists():
                        exe = str(ep)
                        break
            if not exe:
                discovered[tool] = {"available": False, "path": None, "version_line": ""}
                continue

            flag = "-version" if tool in ("ffmpeg", "ffprobe") else "--version"
            try:
                res = subprocess.run(
                    [exe, flag],
                    capture_output=True,
                    text=True,
                    timeout=6,
                    check=False,
                )
                first_line = ((res.stdout or "") + "\n" + (res.stderr or "")).strip().splitlines()
                ver = first_line[0][:140] if first_line else ""
                ok = res.returncode == 0
            except Exception as exc:
                ver = f"error: {exc}"
                ok = False

            discovered[tool] = {"available": ok, "path": exe, "version_line": ver}
            if ok:
                self.ledger["discovered_tools"][tool] = discovered[tool]
                self.web.conn.execute(
                    """
                    INSERT OR REPLACE INTO address_nodes
                    (uri, name, modality, scale_depth, byte_offset, byte_length, timestamp_s, spatial_x, spatial_y, organ_group, angles_json)
                    VALUES (?, ?, 'OS_TOOL_PROTOCOL', 1, 0, ?, ?, 0.0, 0.0, 'host_os_tools', ?)
                    """,
                    (
                        f"tool://host/{tool}",
                        f"{tool}: {ver[:60]}",
                        len(ver),
                        time.time(),
                        json.dumps([0.1, 0.2, 0.3, 0.0, 0.0, 0.5, 0.0, 0.0]),
                    ),
                )
        self.web.conn.commit()
        self._save_ledger()
        avail_list = [k for k, v in discovered.items() if v["available"]]
        return {
            "probed_count": len(candidates),
            "verified_tools": avail_list,
            "details": discovered,
        }

    # =========================================================================
    # 2. LIVE INTERNET EXPLORATION (REAL WIKIPEDIA API — ZERO PRE-BAKED TEXT)
    # =========================================================================
    def _http_get_json(self, url: str, timeout: float = 10.0) -> Dict[str, Any]:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="ignore"))

    def fetch_live_external_topic(self, topic: str, lang: str = "en") -> Dict[str, Any]:
        """Fetches a real live summary & outgoing concept links from Wikipedia REST + Action API."""
        enc = urllib.parse.quote(topic.replace(" ", "_"))
        summary_url = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{enc}"
        data = self._http_get_json(summary_url)
        title = str(data.get("title") or topic)
        extract = str(data.get("extract") or "")
        page_url = str(data.get("content_urls", {}).get("desktop", {}).get("page") or summary_url)

        # Also fetch real linked concepts from the article so Elysia can autonomously choose her NEXT hop!
        links_url = (
            f"https://{lang}.wikipedia.org/w/api.php?action=query&titles={urllib.parse.quote(title)}"
            f"&prop=links&pllimit=20&plnamespace=0&format=json"
        )
        linked_titles: List[str] = []
        try:
            ldata = self._http_get_json(links_url)
            pages = ldata.get("query", {}).get("pages", {})
            for pinfo in pages.values():
                for lk in pinfo.get("links", []):
                    lt = str(lk.get("title") or "").strip()
                    if lt and len(lt) >= 4 and not lt.lower().startswith("list of"):
                        linked_titles.append(lt)
        except Exception:
            pass

        return {
            "title": title,
            "url": page_url,
            "extract": extract,
            "linked_titles": linked_titles,
        }

    def _encode_real_discovery_to_rotor_pair(
        self,
        title: str,
        extract: str,
    ) -> Tuple[np.ndarray, np.ndarray, List[str], List[float]]:
        """
        Extracts real physical/information unit mentions and structural features from
        the unseen live external text, constructing a real (X -> Y) causal transition
        pair to test against Elysia's known dials!
        """
        low = extract.lower()
        # Detect real physical/information unit concepts present in the real article
        unit_signals = {
            "L": len(re.findall(r"\b(meter|metre|length|distance|radius|wave|space|spatial|velocity|speed)\b", low)),
            "M": len(re.findall(r"\b(mass|kilogram|force|gravity|momentum|energy|inertia|density|fluid)\b", low)),
            "T": len(re.findall(r"\b(time|second|frequency|rate|oscillat|cycle|period|dynamic|velocity)\b", low)),
            "I": len(re.findall(r"\b(electric|current|magnetic|charge|field|volt|electromagnetic)\b", low)),
            "Theta": len(re.findall(r"\b(temperature|heat|thermal|entropy|thermodynamic|kelvin)\b", low)),
            "Bit": len(re.findall(r"\b(information|bit|entropy|data|signal|compute|algorithm|code|neural)\b", low)),
            "Px": len(re.findall(r"\b(light|optic|visual|image|spectrum|color|wavelength|photon|eye)\b", low)),
        }
        detected_axes = [ax for ax, cnt in unit_signals.items() if cnt > 0]
        raw_profile = [
            math.tanh(unit_signals["L"] * 0.45),
            math.tanh(unit_signals["M"] * 0.45),
            math.tanh(unit_signals["T"] * 0.45),
            math.tanh(unit_signals["I"] * 0.45),
            math.tanh(unit_signals["Theta"] * 0.45),
            math.tanh(unit_signals["Bit"] * 0.45),
            math.tanh(unit_signals["Px"] * 0.45),
        ]

        # Construct a real skew-symmetric generator from pairwise co-occurrence of detected physical/info axes!
        w_real = np.zeros((self.dim, self.dim), dtype=np.float64)
        for i in range(7):
            for j in range(i + 1, 7):
                if raw_profile[i] > 0.05 and raw_profile[j] > 0.05:
                    coup = 0.55 * raw_profile[i] * raw_profile[j]
                    w_real[i, j] -= coup
                    w_real[j, i] += coup
        # Add title/text structural entropy coupling on axis 7
        text_ent = min(1.0, len(set(low.split())) / max(1.0, len(low.split())))
        w_real[0, 7] -= 0.35 * text_ent
        w_real[7, 0] += 0.35 * text_ent

        rng = np.random.default_rng(abs(hash(title)) % (2**31))
        X = rng.normal(0.0, 1.0, size=(self.dim, 16))
        Y = expm_skew(w_real) @ X
        return X, Y, detected_axes, raw_profile

    def _choose_next_curiosity_topic(self, linked_titles: Sequence[str], visited: Sequence[str]) -> Optional[str]:
        """Autonomously selects the next unvisited external concept to explore (curiosity frontier)."""
        vset = {v.lower() for v in visited}
        for cand in linked_titles:
            if cand.lower() not in vset:
                return cand
        return None

    def run_autonomous_exploration(
        self,
        seed_topic: str = "Turbulence",
        max_hops: int = 3,
        lang: str = "en",
        offline_mock_pages: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Executes a real multi-hop autonomous exploration loop:
          1. Discovers real host OS tools.
          2. Fetches real unseen external knowledge from live internet (or injected pages for offline CI).
          3. Grounds in units + language cognitive units.
          4. Tests against known dials -> crystallizes NEW emergent dials on real external friction!
          5. Persists nodes + synapses into `SensoryNeuralAddressWeb` & autonomously picks next hop!
        """
        t0 = time.perf_counter()
        tools_rep = self.discover_host_tools()

        hops_log: List[Dict[str, Any]] = []
        current_topic: Optional[str] = seed_topic
        visited_run: List[str] = list(self.ledger.get("visited_topics", []))
        prev_addr_id: Optional[int] = None

        for hop_idx in range(1, max_hops + 1):
            if not current_topic:
                break

            if offline_mock_pages is not None and current_topic in offline_mock_pages:
                page = offline_mock_pages[current_topic]
                source_mode = "offline_fixture"
            else:
                page = self.fetch_live_external_topic(current_topic, lang=lang)
                source_mode = "live_internet_https"

            title = page["title"]
            extract = page["extract"]
            url = page["url"]
            links = page.get("linked_titles", [])

            X, Y, detected_axes, raw_profile = self._encode_real_discovery_to_rotor_pair(title, extract)
            lang_ground = self.unit_rotor.ground_observation_to_language(raw_profile, top_k=2)

            # Test real external phenomenon against KNOWN dials -> crystallize new dial if novel!
            learn_rep = self.dial_learner.tune_dials_and_learn(
                X,
                Y,
                closure_threshold=0.05,
                batch_probes=128,
                auto_crystallize=True,
                novel_name_ko=f"자율탐구 발견 원리: {title}",
            )

            # Persist real external discovery into SensoryNeuralAddressWeb
            self.web.conn.execute(
                """
                INSERT OR REPLACE INTO address_nodes
                (uri, name, modality, scale_depth, byte_offset, byte_length, timestamp_s, spatial_x, spatial_y, organ_group, angles_json)
                VALUES (?, ?, 'LIVE_WEB_KNOWLEDGE', 1, 0, ?, ?, ?, ?, 'open_world_web', ?)
                """,
                (
                    url,
                    title,
                    len(extract.encode("utf-8")),
                    time.time(),
                    float(hop_idx),
                    float(len(detected_axes)),
                    json.dumps([round(x, 4) for x in raw_profile] + [0.0]),
                ),
            )
            cur_addr_id = int(
                self.web.conn.execute("SELECT addr_id FROM address_nodes WHERE uri = ?", (url,)).fetchone()[0]
            )
            if prev_addr_id is not None and prev_addr_id != cur_addr_id:
                self.web.conn.execute(
                    """
                    INSERT OR IGNORE INTO address_synapses
                    (src_addr_id, dst_addr_id, relation_type, weight, delta_t)
                    VALUES (?, ?, 'CURIOSITY_HOP', 1.0, 1.0)
                    """,
                    (prev_addr_id, cur_addr_id),
                )
            self.web.conn.commit()
            prev_addr_id = cur_addr_id

            if title not in visited_run:
                visited_run.append(title)
            next_topic = self._choose_next_curiosity_topic(links, visited_run)

            hop_entry = {
                "hop": hop_idx,
                "source_mode": source_mode,
                "topic": title,
                "url": url,
                "extract_chars": len(extract),
                "extract_preview": extract[:140],
                "detected_unit_axes": detected_axes,
                "grounded_language_unit": lang_ground["best_word"],
                "dial_status": learn_rep["status"],
                "pre_closure_err": learn_rep["pre_dual_closure_error"],
                "post_closure_err": learn_rep["post_dual_closure_error"],
                "crystallized_dial_id": learn_rep["crystallized_dial_id"],
                "total_dials_now": learn_rep["total_known_dials"],
                "autonomous_next_topic": next_topic,
            }
            hops_log.append(hop_entry)
            if learn_rep["crystallized_dial_id"]:
                self.ledger["emergent_dials"].append(
                    {
                        "dial_id": learn_rep["crystallized_dial_id"],
                        "source_topic": title,
                        "url": url,
                        "unit_axes": detected_axes,
                    }
                )
            current_topic = next_topic

        self.ledger["visited_topics"] = visited_run[-100:]
        self.ledger["exploration_history"].append(
            {"seed": seed_topic, "hops": len(hops_log), "ts": time.time()}
        )
        self._save_ledger()

        total_web_nodes = int(self.web.conn.execute("SELECT COUNT(*) FROM address_nodes").fetchone()[0])
        total_web_syn = int(self.web.conn.execute("SELECT COUNT(*) FROM address_synapses").fetchone()[0])
        return {
            "status": "ok",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "host_tools_verified": tools_rep["verified_tools"],
            "hops_completed": len(hops_log),
            "hops": hops_log,
            "total_known_dials": len(self.dial_learner.dials),
            "sensory_web_nodes": total_web_nodes,
            "sensory_web_synapses": total_web_syn,
        }


if __name__ == "__main__":
    seed = sys.argv[1] if len(sys.argv) > 1 else "Turbulence"
    exp = OpenWorldAutonomousExplorer()
    try:
        print(json.dumps(exp.run_autonomous_exploration(seed_topic=seed, max_hops=3), indent=2, ensure_ascii=False))
    finally:
        exp.close()
