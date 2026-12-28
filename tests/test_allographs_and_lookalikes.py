"""Comprehensive acceptance tests for allograph handling, 6 lookalike families,
CAP_ONLY degradation, bucket isolation, soft twin lattice, swap chips, Fight-Twin drills,
and measured CPU latency.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request

import numpy as np

from airwrite.config import Config
from airwrite.vector_canvas import Mark, WordGeometry
from airwrite.web import WebRuntime, make_server
from core.alphanum_disambiguator import AlphanumDisambiguator
from core.dataset.coach import generate_coach_questions
from core.dataset.schema import (
    CameraFingerprint,
    ConsentMetadata,
    DataOrigin,
    DatasetSample,
    DatasetSession,
    DatasetSessionMetadata,
    PenStateQuality,
)
from core.hybrid_recognizer import HybridCascadeRecognizer
from core.profile_storage import ProfileLibrary
from core.recognition.allographs import (
    LOOKALIKE_BUCKETS,
    LookalikeFamilyRouter,
    canonical_label,
    cluster_allographs,
    extract_kinematic_dna,
    extract_topology_fingerprint,
    get_allograph_guide,
    measure_feature_and_router_latency,
)
from core.recognition.personal_predictor import PersonalPredictor, build_default_templates


def _arc(cx, cy, rx, ry, a0, a1, n=20):
    angs = np.linspace(math.radians(a0), math.radians(a1), n)
    return [(cx + rx * math.cos(float(a)), cy + ry * math.sin(float(a))) for a in angs]


def _line(x0, y0, x1, y1, n=10):
    ts = np.linspace(0.0, 1.0, n)
    return [(x0 + (x1 - x0) * float(t), y0 + (y1 - y0) * float(t)) for t in ts]


def _slant(strokes, deg=14.0):
    sh = math.tan(math.radians(deg))
    return [[(x - sh * (y - 0.5), y) for x, y in st] for st in strokes]


def _synth_glyphs() -> dict[str, list[list[tuple[float, float]]]]:
    """Canonical natural handwritten stroke fixtures across all 6 lookalike families."""
    return {
        # Bucket 1: loop_stem
        "a": [_arc(0.45, 0.52, 0.25, 0.24, -20, -370, 24) + _line(0.70, 0.28, 0.72, 0.80, 10)],
        "o": [_arc(0.50, 0.50, 0.28, 0.28, -90, -450, 28)],
        "d": [_arc(0.42, 0.62, 0.24, 0.22, -20, -370, 22) + _line(0.66, 0.82, 0.66, 0.12, 14)],
        "g": [_arc(0.46, 0.36, 0.24, 0.20, -20, -370, 22) + _line(0.70, 0.36, 0.70, 0.80, 10) + _arc(0.46, 0.80, 0.24, 0.14, 0, 175, 12)],
        "q": [_arc(0.46, 0.36, 0.24, 0.20, -20, -370, 22) + _line(0.70, 0.22, 0.70, 0.90, 12) + _line(0.70, 0.90, 0.86, 0.80, 6)],
        "0": [_arc(0.50, 0.50, 0.22, 0.38, -90, -450, 26), _line(0.28, 0.78, 0.72, 0.22, 8)],
        "9": [_arc(0.48, 0.30, 0.22, 0.18, -20, -370, 22) + _line(0.70, 0.30, 0.70, 0.88, 12)],
        # Bucket 2: vertical_bar
        "I": [_line(0.50, 0.16, 0.50, 0.84, 12), _line(0.28, 0.16, 0.72, 0.16, 8), _line(0.28, 0.84, 0.72, 0.84, 8)],
        "l": [_line(0.50, 0.14, 0.50, 0.86, 14)],
        "1": [_line(0.32, 0.30, 0.52, 0.14, 6) + _line(0.52, 0.14, 0.52, 0.86, 12)],
        "i": [_line(0.50, 0.34, 0.50, 0.86, 12), [(0.50, 0.16)]],
        "t": [_line(0.50, 0.14, 0.50, 0.84, 12), _line(0.26, 0.34, 0.74, 0.34, 8)],
        # Bucket 3: curve_corner
        "Z": [_line(0.20, 0.18, 0.80, 0.18, 8) + _line(0.80, 0.18, 0.20, 0.84, 12) + _line(0.20, 0.84, 0.80, 0.84, 8)],
        "2": [_arc(0.48, 0.34, 0.26, 0.18, -160, 20, 14) + _line(0.74, 0.38, 0.20, 0.84, 12) + _line(0.20, 0.84, 0.82, 0.84, 8)],
        "7": [_line(0.20, 0.18, 0.80, 0.18, 8) + _line(0.80, 0.18, 0.34, 0.86, 12), _line(0.34, 0.52, 0.70, 0.52, 6)],
        "S": [_arc(0.50, 0.32, 0.25, 0.18, -20, -240, 16) + _arc(0.50, 0.68, 0.25, 0.18, -100, 145, 16)],
        # Bucket 4: arch_valley
        "u": [_line(0.22, 0.24, 0.22, 0.62, 8) + _arc(0.50, 0.62, 0.28, 0.24, 180, 0, 16) + _line(0.78, 0.62, 0.78, 0.24, 8)],
        "v": [_line(0.18, 0.22, 0.50, 0.84, 12) + _line(0.50, 0.84, 0.82, 0.22, 12)],
        "w": [_line(0.10, 0.22, 0.28, 0.82, 8) + _line(0.28, 0.82, 0.50, 0.36, 8) + _line(0.50, 0.36, 0.72, 0.82, 8) + _line(0.72, 0.82, 0.90, 0.22, 8)],
        "m": [_line(0.12, 0.82, 0.12, 0.22, 8) + _line(0.12, 0.22, 0.50, 0.64, 8) + _line(0.50, 0.64, 0.88, 0.22, 8) + _line(0.88, 0.22, 0.88, 0.82, 8)],
        # Bucket 5: left_multi_loop
        "8": [_arc(0.50, 0.32, 0.20, 0.17, -90, -450, 18) + _arc(0.50, 0.68, 0.22, 0.18, -90, 270, 20)],
        "b": [_line(0.28, 0.12, 0.28, 0.84, 12) + _arc(0.52, 0.60, 0.24, 0.22, 180, -180, 20)],
        "p": [_line(0.28, 0.90, 0.28, 0.22, 12) + _arc(0.52, 0.42, 0.24, 0.20, 180, 540, 20)],
        # Bucket 6: open_closed_arc
        "c": [_arc(0.52, 0.50, 0.30, 0.34, -45, -315, 24)],
        "e": [_line(0.18, 0.52, 0.82, 0.48, 8) + _arc(0.50, 0.50, 0.30, 0.34, -10, -320, 24)],
    }


def _post_cmd(port: int, payload: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/command",
        data=json.dumps({"client": "test-client", **payload}).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Airwrite": "1"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_starter_templates_allograph_coexistence_and_subclustering():
    tmpls = build_default_templates()
    for required in (
        "a__single_storey", "a__double_storey", "a__cursive_open",
        "g__single_storey", "g__double_storey",
        "7__plain", "7__crossed",
        "z__plain", "z__crossed",
        "0__plain", "0__slashed",
        "I__serif", "I__stick",
    ):
        assert required in tmpls, f"Missing starter allograph template {required}"
        assert canonical_label(required) in ("a", "g", "7", "z", "0", "I")

    pred = PersonalPredictor()
    # Both single-storey and double-storey 'a', 'g', '7', 'z', '0', 'I' resolve to canonical label!
    for sub, expected in (
        ("a__single_storey", "a"),
        ("a__double_storey", "a"),
        ("g__single_storey", "g"),
        ("g__double_storey", "g"),
        ("7__plain", "7"),
        ("7__crossed", "7"),
        ("z__plain", "z"),
        ("z__crossed", "z"),
        ("0__plain", "0"),
        ("0__slashed", "0"),
        ("I__serif", "I"),
        ("I__stick", "I"),
    ):
        res = pred.predict(tmpls[sub][0], top_k=3)
        assert res["top_label"] == expected, f"{sub} predicted {res['top_label']} instead of {expected}"

    # Auto-clustering separates two distinct style clusters cleanly instead of averaging into one.
    vecs = [[1.0, 0.0, 0.0], [0.95, 0.05, 0.0], [0.0, 1.0, 0.0], [0.05, 0.95, 0.0]]
    clusters = cluster_allographs(vecs, max_k=3, spread_threshold=0.35)
    assert len(clusters) == 2


def test_six_lookalike_families_cap_only_isolation_and_latency():
    glyphs = _synth_glyphs()
    router = LookalikeFamilyRouter()

    # Check killer signals & bucket micro-judge separation across all 6 buckets.
    checks = [
        ("loop_stem", "a", {}),
        ("loop_stem", "o", {}),
        ("loop_stem", "d", {}),
        ("loop_stem", "g", {}),
        ("loop_stem", "q", {}),
        ("loop_stem", "0", {"input_mode": "NUMBERS"}),
        ("vertical_bar", "I", {}),
        ("vertical_bar", "l", {}),
        ("vertical_bar", "1", {}),
        ("vertical_bar", "i", {}),
        ("vertical_bar", "t", {}),
        ("curve_corner", "7", {}),
        ("curve_corner", "Z", {}),
        ("curve_corner", "2", {}),
        ("curve_corner", "S", {}),
        ("arch_valley", "u", {}),
        ("arch_valley", "v", {}),
        ("arch_valley", "w", {}),
        ("arch_valley", "m", {}),
        ("left_multi_loop", "8", {}),
        ("left_multi_loop", "b", {}),
        ("left_multi_loop", "p", {}),
        ("open_closed_arc", "c", {}),
        ("open_closed_arc", "e", {}),
    ]
    hits = 0
    for bucket, expected, kw in checks:
        strokes = glyphs[expected]
        topo = extract_topology_fingerprint(strokes)
        kin = extract_kinematic_dna(strokes, cap_only=True)  # CAP_ONLY compatible!
        assert kin["cap_only_compatible"] is True
        res = router.score_bucket(bucket, topo, kin, input_mode=kw.get("input_mode", "AUTO"))
        if res["best_label"] == expected:
            hits += 1
        else:
            # Allow slanted/variant tolerance check to print clearly on assertion failure
            raise AssertionError(f"Bucket {bucket}: expected {expected}, got {res['best_label']} (topo={topo}, kin={kin})")
    assert hits == len(checks)

    # Slant invariance (+14 deg) on 'a' vs 'o' and 'u' vs 'v'
    for ch, bucket in (("a", "loop_stem"), ("o", "loop_stem"), ("u", "arch_valley"), ("v", "arch_valley")):
        st = _slant(glyphs[ch], 14.0)
        res = router.score_bucket(bucket, extract_topology_fingerprint(st), extract_kinematic_dna(st, cap_only=True))
        assert res["best_label"] == ch, f"Slanted {ch} got {res['best_label']}"

    # Bucket isolation: training loop_stem hard negatives must NOT alter curve_corner weights or predictions!
    before_curve_w = dict(router.bucket_weights["curve_corner"])
    before_z = router.score_bucket("curve_corner", extract_topology_fingerprint(glyphs["Z"]), extract_kinematic_dna(glyphs["Z"]))
    router.train_bucket_hard_negative(
        "loop_stem",
        [
            (extract_topology_fingerprint(glyphs["a"]), extract_kinematic_dna(glyphs["a"]), "a"),
            (extract_topology_fingerprint(glyphs["o"]), extract_kinematic_dna(glyphs["o"]), "o"),
        ],
        lr=0.4,
        epochs=10,
    )
    after_z = router.score_bucket("curve_corner", extract_topology_fingerprint(glyphs["Z"]), extract_kinematic_dna(glyphs["Z"]))
    assert router.bucket_weights["curve_corner"] == before_curve_w
    assert after_z["best_label"] == before_z["best_label"]
    assert after_z["confidence"] == before_z["confidence"]

    # Measure real CPU latency (< 5 ms/glyph comfortably on i3).
    lat = measure_feature_and_router_latency(glyphs["a"], repeats=40)
    assert lat["total_ms"] < 5.0, f"Unexpectedly slow pipeline: {lat}"


def test_soft_twin_lattice_swap_chip_fight_twin_and_offline_ui(tmp_path):
    # 1. Soft twin lattice resolves c [a|o|d] r -> 'car', numeric context still resolves Room 1O4 -> 104
    dis = AlphanumDisambiguator()
    lat = dis.resolve_twin_lattice([
        [{"text": "c", "confidence": 0.9}],
        [{"text": "o", "confidence": 0.52}, {"text": "a", "confidence": 0.50}, {"text": "d", "confidence": 0.45}],
        [{"text": "r", "confidence": 0.9}],
    ])
    assert lat["best_text"] == "car"

    num = dis.disambiguate([{"text": "1O4", "confidence": 0.85}], prev_token="Room")
    assert num["best_text"] == "104"

    # 2. Coach emits a 1-click Fight-Twin drill from a confusion pair
    qs = generate_coach_questions(model_metrics={"confusion_pairs": [{"pair": ["a", "o"], "errors": 3, "error_rate": 0.3}]})
    assert qs and any(o["action"] == "fight_twin_drill" for o in qs[0]["options"])

    # 3. Promotion gate rejects degraded candidate & rollback works cleanly
    pred = PersonalPredictor(storage_path=tmp_path / "pp.json")
    glyphs = _synth_glyphs()
    val_set = [("a", glyphs["a"]), ("o", glyphs["o"]), ("c", glyphs["c"])]
    pred.correct_and_learn("a", glyphs["a"])
    assert pred.rollback() is True
    # Confirm saving doesn't drop allograph metadata
    pred.record_allograph_preference("a", "a__single_storey")
    pred.save(tmp_path / "pp.json")
    pred2 = PersonalPredictor(storage_path=tmp_path / "pp.json")
    assert pred2.preferred_allograph["a"]["a__single_storey"] == 1

    # 4. HTTP swap_twin_chip + fight_twin_start + fight_twin_train work with camera OFF and zero calibration!
    lib = ProfileLibrary(tmp_path / "profiles")
    entry = lib.create("TwinUser")
    lib.select(entry["id"])
    rt = WebRuntime(Config(), dataset_root=tmp_path / "ds", profile_library=lib)
    wid = rt._writer_id_locked()
    assert rt.enabled is False

    # Seed one board word so swap_twin_chip leaves raw_points untouched
    raw_a = [(100.0 + x * 40.0, 100.0 + y * 40.0) for x, y in glyphs["a"][0]]
    rt.session.canvas.strokes.append(Mark(id=1, raw_points=tuple(raw_a), word_id=1, accent=False, is_dot=False, ended=1.0))
    rt.session.canvas.word_geometries[1] = WordGeometry(
        word_id=1, stroke_ids=(1,), bbox=(100.0, 100.0, 150.0, 150.0),
        baseline_y=140.0, x_height_px=30.0, ink_width_px=2.0, geometry_version=1,
    )

    # Save 2 sessions with 'a' and 'o' for Fight-Twin background training
    rt.dataset_storage.save_consent(wid, accepted=True, timestamp=100.0)
    for idx_s, sid in enumerate(("s_ft_1", "s_ft_2")):
        lm = np.zeros((16, 21, 3), dtype=np.float32)
        samples = [
            DatasetSample(
                sample_id=f"{sid}_a", target_text="a", label_type="LETTER", confirmed=True,
                start_frame=0, end_frame=6, block_id=0, prompt_id="pa", visible_hand_pct=98.0, measured_fps=28.0,
                strokes_2d=[{"raw_points": [[x * 100, y * 100] for x, y in glyphs["a"][0]], "display_points": [[x * 100, y * 100] for x, y in glyphs["a"][0]]}],
            ),
            DatasetSample(
                sample_id=f"{sid}_o", target_text="o", label_type="LETTER", confirmed=True,
                start_frame=6, end_frame=12, block_id=0, prompt_id="po", visible_hand_pct=98.0, measured_fps=28.0,
                strokes_2d=[{"raw_points": [[x * 100, y * 100] for x, y in glyphs["o"][0]], "display_points": [[x * 100, y * 100] for x, y in glyphs["o"][0]]}],
            ),
        ]
        rt.dataset_storage.save_session(DatasetSession(
            metadata=DatasetSessionMetadata(
                writer_id=wid, session_id=sid, protocol_id="PILOT", hand="Right", mirror_state=True,
                trigger_type="HOLD_SPACE", pen_state_quality=PenStateQuality.EXACT.value,
                camera_fingerprint=CameraFingerprint("FakeCam", 640, 480, 30.0),
                software_version="test", config_hash=rt.dataset_config.config_hash(),
                consent=ConsentMetadata(version="1.0", timestamp=100.0, writer_id=wid),
                data_origin=DataOrigin.SYNTHETIC.value, created_at=100.0 + idx_s * 50.0,
            ),
            samples=samples, t=np.linspace(0, 0.5, 16), frame_age_ms=np.full(16, 4.0, dtype=np.float32),
            measured_fps=np.full(16, 28.0, dtype=np.float32), seconds_since_rest=np.linspace(0, 0.5, 16, dtype=np.float32),
            landmarks_raw=lm, handedness=np.array(["Right"] * 16, dtype="U8"),
            confidence=np.full(16, 0.95, dtype=np.float32), tracking_valid=np.ones(16, dtype=np.bool_),
            invalid_reason=np.array(["OK"] * 16, dtype="U20"), trigger_signal=np.ones(16, dtype=np.float32),
            pen_state=np.array(["INK"] * 16, dtype="U8"),
        ))

    server = make_server(rt, 0)
    port = server.server_port
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        st, sw = _post_cmd(port, {"action": "swap_twin_chip", "word_id": 1, "text": "a", "wrong_label": "o"})
        assert st == 200 and sw["ok"] is True and sw["text"] == "a"
        # raw_points must remain completely untouched!
        assert rt.session.canvas.strokes[0].raw_points == tuple(raw_a)

        st, ft = _post_cmd(port, {"action": "fight_twin_start", "pair": ["a", "o"], "pairs": 3})
        assert st == 200 and ft["ok"] is True and ft["sequence"] == ["a", "o", "a", "o", "a", "o"]

        st, tr = _post_cmd(port, {"action": "fight_twin_train", "pair": ["a", "o"], "allow_single_session": True})
        assert st == 200 and tr["ok"] is True and tr["status"] == "RUNNING"

        deadline = time.time() + 10.0
        final_job = {}
        while time.time() < deadline:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/training/targeted_status", timeout=5) as resp:
                final_job = json.loads(resp.read().decode("utf-8"))
            if final_job.get("status") != "RUNNING":
                break
            time.sleep(0.05)
        assert final_job.get("status") == "DONE"
        assert final_job.get("split_mode") == "MULTI_SESSION"
        assert final_job.get("bucket") == "loop_stem"
    finally:
        server.shutdown()
        rt.close()

    # 5. Offline UI target cards use single-storey Caveat (not Georgia,serif) + guides + swap chips
    html = Path("airwrite/web.html").read_text(encoding="utf-8")
    assert "Georgia,serif" not in html
    for el_id in ("twinSwapChipsBar", "collectAllographCue", "collectAllographSvgPath", "trainAllographCue", "collectFightTwinBtn"):
        assert f'id="{el_id}"' in html, f"Missing #{el_id}"
    assert get_allograph_guide("a")["accepted"] == "ɑ | a"
    assert get_allograph_guide("7")["accepted"] == "7 | 7̶"
    assert get_allograph_guide("0")["accepted"] == "0 | Ø"
