"""Tests for per-letter training status persistence, color tiers, readiness/accuracy honesty, and DOM."""
from __future__ import annotations

import json
from pathlib import Path
import threading
import urllib.request

import numpy as np

from airwrite.config import Config
import airwrite.web as web_mod
from airwrite.web import WebRuntime, make_server
from core.dataset.combined_model import (
    DualStreamLetterModel,
    ModelCheckpointStore,
    train_and_evaluate_writer_model,
)
from core.dataset.schema import (
    CameraFingerprint,
    ConsentMetadata,
    DataOrigin,
    DatasetSample,
    DatasetSession,
    DatasetSessionMetadata,
    PenStateQuality,
)
from core.dataset.training_studio import compute_letter_training_status
from core.profile_storage import ProfileLibrary


def _save_session(rt: WebRuntime, writer_id: str, session_id: str, created_at: float, targets: list[str]) -> None:
    rt.dataset_storage.save_consent(writer_id, accepted=True, timestamp=100.0)
    n = len(targets) * 6 + 2
    lm = np.zeros((n, 21, 3), dtype=np.float32)
    samples: list[DatasetSample] = []
    for i, t in enumerate(targets):
        sf, ef = i * 6, (i + 1) * 6
        for k, fi in enumerate(range(sf, ef)):
            u = k / 5.0
            if t == "a":
                x, y = 0.5 + 0.14 * np.cos(2 * np.pi * u), 0.5 + 0.14 * np.sin(2 * np.pi * u)
            elif t == "c":
                x, y = 0.3 + 0.25 * u, 0.3 + 0.3 * u
            else:
                x, y = 0.25 + 0.4 * u, 0.6 - 0.3 * u
            lm[fi, 0, :2] = (0.5, 0.85)
            lm[fi, 9, :2] = (0.5, 0.60)
            lm[fi, 8, :2] = (float(x), float(y))
        samples.append(
            DatasetSample(
                sample_id=f"{session_id}_{i+1}",
                target_text=t,
                label_type="LETTER",
                confirmed=True,
                start_frame=sf,
                end_frame=ef,
                block_id=0,
                prompt_id=f"p{i+1}",
                visible_hand_pct=98.0,
                measured_fps=28.0,
                attempt_index=i + 1,
                finger="index",
                strokes_2d=[
                    {
                        "raw_points": [[float(lm[fi, 8, 0] * 640), float(lm[fi, 8, 1] * 480)] for fi in range(sf, ef)],
                        "display_points": [[float(lm[fi, 8, 0] * 640), float(lm[fi, 8, 1] * 480)] for fi in range(sf, ef)],
                    }
                ],
            )
        )
    sess = DatasetSession(
        metadata=DatasetSessionMetadata(
            writer_id=writer_id,
            session_id=session_id,
            protocol_id="PILOT",
            hand="Right",
            mirror_state=True,
            trigger_type="HOLD_SPACE",
            pen_state_quality=PenStateQuality.EXACT.value,
            camera_fingerprint=CameraFingerprint("FakeCam", 640, 480, 30.0),
            software_version="test",
            config_hash=rt.dataset_config.config_hash(),
            consent=ConsentMetadata(version="1.0", timestamp=100.0, writer_id=writer_id),
            data_origin=DataOrigin.SYNTHETIC.value,
            created_at=created_at,
        ),
        samples=samples,
        t=np.linspace(0.0, n * 0.033, n, dtype=np.float64),
        frame_age_ms=np.full(n, 5.0, dtype=np.float32),
        measured_fps=np.full(n, 28.0, dtype=np.float32),
        seconds_since_rest=np.linspace(0.0, n * 0.033, n, dtype=np.float32),
        landmarks_raw=lm,
        handedness=np.array(["Right"] * n, dtype="U8"),
        confidence=np.full(n, 0.95, dtype=np.float32),
        tracking_valid=np.ones(n, dtype=np.bool_),
        invalid_reason=np.array(["OK"] * n, dtype="U20"),
        trigger_signal=np.ones(n, dtype="float32"),
        pen_state=np.array(["INK"] * n, dtype="U8"),
    )
    rt.dataset_storage.save_session(sess)


def test_letter_status_untrained_tiers_stale_checkpoint_and_zero_poll_scan(tmp_path, monkeypatch):
    lib = ProfileLibrary(tmp_path / "profiles")
    entry = lib.create("StatusUser")
    lib.select(entry["id"])
    rt = WebRuntime(Config(), dataset_root=tmp_path / "ds", profile_library=lib)
    wid = rt._writer_id_locked()
    assert rt.enabled is False  # camera OFF, uncalibrated

    _save_session(rt, wid, "s_st_1", created_at=100.0, targets=["a", "a", "a", "c", "c", "d", "d", "e", "e"])

    server = make_server(rt, 0)
    port = server.server_port
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # 1. Untrained & empty state before any model checkpoint exists
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/dataset/letter_status", timeout=10) as resp:
            assert resp.status == 200
            d0 = json.loads(resp.read().decode("utf-8"))
        assert d0["ok"] is True and d0["has_trained_model"] is False
        assert d0["letters"]["a"]["tier"] == "untrained"
        assert d0["letters"]["a"]["trained"] is False
        assert d0["letters"]["a"]["accuracy_pct"] is None
        assert d0["letters"]["a"]["readiness_pct"] == 30
        assert d0["letters"]["b"]["tier"] == "empty"
        assert d0["letters"]["b"]["readiness_pct"] == 0
        assert d0["summaries"]["lower"]["trained_pct"] == 0

        # 2. Explicitly test strong (90%), fair (72%), weak (40%), in_model_unscored (None)
        model = DualStreamLetterModel(
            version=1,
            classes=["a", "c", "d", "e"],
            trained_targets=["a", "c", "d", "e"],
            train_sample_counts={"a": 3, "c": 2, "d": 2, "e": 2},
            per_target_metrics={
                "a": {"accuracy": 0.90, "eval_correct": 9, "eval_total": 10, "split_mode": "MULTI_SESSION", "confused_with": [{"target": "o", "count": 1}]},
                "c": {"accuracy": 0.72, "eval_correct": 18, "eval_total": 25, "split_mode": "SINGLE_SESSION_ESTIMATE", "confused_with": []},
                "d": {"accuracy": 0.40, "eval_correct": 2, "eval_total": 5, "split_mode": "SINGLE_SESSION_ESTIMATE", "confused_with": [{"target": "a", "count": 3}]},
                "e": {"accuracy": None, "eval_correct": 0, "eval_total": 0, "split_mode": "NONE", "confused_with": []},
            },
            trained_at="2026-12-26T00:00:00+00:00",
            created_at=100.0,
        )
        store = ModelCheckpointStore(rt.dataset_storage.root)
        store.save_checkpoint(wid, model, promote=True)

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/dataset/letter_status", timeout=10) as resp:
            assert resp.status == 200
            d1 = json.loads(resp.read().decode("utf-8"))
        assert d1["has_trained_model"] is True
        assert d1["letters"]["a"]["tier"] == "strong" and d1["letters"]["a"]["accuracy_pct"] == 90
        assert d1["letters"]["a"]["confused_with"] == ["o"]
        assert d1["letters"]["c"]["tier"] == "fair" and d1["letters"]["c"]["accuracy_pct"] == 72
        assert d1["letters"]["d"]["tier"] == "weak" and d1["letters"]["d"]["accuracy_pct"] == 40
        assert d1["letters"]["e"]["tier"] == "in_model_unscored" and d1["letters"]["e"]["accuracy_pct"] is None
        assert d1["summaries"]["lower"]["trained_pct"] > 0

        # 3. Discard one 'a' sample -> 'a' becomes stale (clean_samples 2 != train_sample_counts['a'] 3)
        rt.dataset_storage.revise_sample_label(wid, "s_st_1", "s_st_1_1", action="DISCARD")
        d2 = compute_letter_training_status(rt.dataset_storage, wid)
        assert d2["letters"]["a"]["stale"] is True
        assert d2["letters"]["a"]["tier"] == "stale"
        assert d2["letters"]["a"]["accuracy_pct"] == 90

        # 4. Real training persists trained_targets, train_sample_counts, per_target_metrics, trained_at
        res = train_and_evaluate_writer_model(rt.dataset_storage, wid, target_filter=["a", "c"], subset_only=True)
        assert res["status"] == "OK"
        loaded = store.load_active(wid)
        assert loaded is not None
        assert loaded.trained_targets == ["a", "c"]
        assert loaded.train_sample_counts == {"a": 2, "c": 2}
        assert loaded.trained_at
        assert "eval_total" in loaded.per_target_metrics["a"]
        assert "accuracy" in loaded.per_target_metrics["a"]

        # 5. Legacy checkpoint lacking top-level fields still loads cleanly
        legacy = DualStreamLetterModel.from_dict({"version": 9, "classes": ["x", "y"], "metrics": {}})
        assert legacy.trained_targets == ["x", "y"]
        assert legacy.train_sample_counts == {}

        # 6. /api/state polling must NEVER invoke compute_letter_training_status
        calls = 0
        orig_fn = web_mod.compute_letter_training_status

        def _counting(*a, **kw):
            nonlocal calls
            calls += 1
            return orig_fn(*a, **kw)

        monkeypatch.setattr(web_mod, "compute_letter_training_status", _counting)
        for _ in range(3):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=10) as resp:
                assert resp.status == 200
                resp.read()
        assert calls == 0
    finally:
        server.shutdown()
        rt.close()


def test_web_html_contains_letter_status_and_focus_ids():
    html = Path("airwrite/web.html").read_text(encoding="utf-8")
    start = html.index('id="stageCollect"')
    end = html.index('id="stageTrain"')
    block = html[start:end]
    for el_id in (
        "collectTrainProgressSummary",
        "collectColorLegend",
        "collectFocusBar",
        "collectFocusWeakRecordBtn",
        "collectFocusTrainPendingBtn",
    ):
        assert f'id="{el_id}"' in block, f"Missing #{el_id} inside #stageCollect"
