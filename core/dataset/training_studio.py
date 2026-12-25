"""Backend orchestration for the 'Train My Model' letter-by-letter studio.

Coordinates:
- Per-writer training & cleaner settings (<data_root>/models/<writer_id>/studio_config.json)
- Reversible stroke cleaning + Keep/Restore feedback counters
- Non-blocking background daemon training + honest Before/After evaluation + rollback
- Live prediction (Hand Kinematics DTW + Whiteboard Ink Geometry fusion)
- Evidence-driven Coach Q&A cards + coach_feedback.jsonl persistence
"""
from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from core.dataset.coach import (
    append_coach_feedback,
    generate_coach_questions,
    read_coach_feedback,
)
from core.dataset.combined_model import (
    DEFAULT_FUSION_ALPHA,
    DualStreamLetterModel,
    ModelCheckpointStore,
    collect_writer_training_features,
    extract_ink_features,
    extract_kinematic_sequence,
    train_and_evaluate_writer_model,
)
from core.dataset.schema import validate_safe_id
from core.dataset.storage import DatasetStorage
from core.dataset.stroke_cleaner import (
    STRENGTH_PRESETS,
    StrokeCleanerConfig,
    clean_strokes,
    cleaner_config_for_strength,
)


DEFAULT_STUDIO_CONFIG: dict[str, Any] = {
    "noise_filter_strength": "balanced",  # off | gentle | balanced | strong
    "protect_diacritics": True,
    "diacritic_x_margin_ratio": 0.55,
    "alpha": DEFAULT_FUSION_ALPHA,
    "exclude_flagged": False,
    "cleaner_keep_count": 0,
    "cleaner_restore_count": 0,
}


class TrainingStudioManager:
    """Thread-safe backend manager for the Train My Model studio (zero locks, non-blocking)."""

    def __init__(self, storage: DatasetStorage) -> None:
        self.storage = storage
        self.checkpoints = ModelCheckpointStore(storage.root)
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._targeted_jobs: dict[str, dict[str, Any]] = {}
        self._model_cache: dict[str, tuple[int, DualStreamLetterModel]] = {}

    def _config_path(self, writer_id: str) -> Path:
        wid = validate_safe_id(writer_id, "writer_id")
        return Path(self.storage.root) / "models" / wid / "studio_config.json"

    def load_studio_config(self, writer_id: str) -> dict[str, Any]:
        cpath = self._config_path(writer_id)
        cfg = dict(DEFAULT_STUDIO_CONFIG)
        if cpath.is_file():
            try:
                raw = json.loads(cpath.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    cfg.update(raw)
            except (OSError, ValueError):
                pass
        return cfg

    def update_studio_config(self, writer_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            cfg = self.load_studio_config(writer_id)
            if "noise_filter_strength" in updates:
                s = str(updates["noise_filter_strength"]).strip().lower()
                if s not in STRENGTH_PRESETS:
                    raise ValueError(f"Unsupported noise_filter_strength: {s!r}")
                cfg["noise_filter_strength"] = s
            if "protect_diacritics" in updates:
                cfg["protect_diacritics"] = bool(updates["protect_diacritics"])
            if "diacritic_x_margin_ratio" in updates:
                cfg["diacritic_x_margin_ratio"] = max(0.1, min(1.5, float(updates["diacritic_x_margin_ratio"])))
            if "alpha" in updates:
                cfg["alpha"] = max(0.0, min(1.0, float(updates["alpha"])))
            if "exclude_flagged" in updates:
                cfg["exclude_flagged"] = bool(updates["exclude_flagged"])
            for cnt_key in ("cleaner_keep_count", "cleaner_restore_count"):
                if cnt_key in updates:
                    cfg[cnt_key] = max(0, int(updates[cnt_key]))

            cpath = self._config_path(writer_id)
            cpath.parent.mkdir(parents=True, exist_ok=True)
            tmp = cpath.with_suffix(".tmp")
            tmp.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
            tmp.replace(cpath)
            return cfg

    def cleaner_config(self, writer_id: str) -> StrokeCleanerConfig:
        cfg = self.load_studio_config(writer_id)
        return cleaner_config_for_strength(
            cfg.get("noise_filter_strength", "balanced"),
            protect_diacritics=bool(cfg.get("protect_diacritics", True)),
            diacritic_x_margin_ratio=float(cfg.get("diacritic_x_margin_ratio", 0.55)),
        )

    def clean_preview(
        self,
        writer_id: str,
        raw_strokes: list[Any],
        *,
        timestamps: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        return clean_strokes(raw_strokes, timestamps=timestamps, config=self.cleaner_config(writer_id))

    def log_cleaner_feedback(
        self,
        writer_id: str,
        *,
        action: str,
        sample_id: str | None = None,
        removed_count: int = 0,
    ) -> dict[str, Any]:
        act = str(action or "").strip().lower()
        if act not in ("keep", "restore"):
            raise ValueError("action must be 'keep' or 'restore'")
        with self._lock:
            cfg = self.load_studio_config(writer_id)
            if act == "restore":
                cfg = self.update_studio_config(
                    writer_id,
                    {"cleaner_restore_count": int(cfg.get("cleaner_restore_count", 0)) + 1},
                )
            else:
                cfg = self.update_studio_config(
                    writer_id,
                    {"cleaner_keep_count": int(cfg.get("cleaner_keep_count", 0)) + 1},
                )
            append_coach_feedback(
                self.storage.root,
                writer_id,
                {
                    "kind": "cleaner_action",
                    "action": act,
                    "sample_id": sample_id,
                    "removed_count": int(removed_count),
                    "noise_filter_strength": cfg["noise_filter_strength"],
                },
            )
            return cfg

    def active_model(self, writer_id: str) -> DualStreamLetterModel | None:
        reg = self.checkpoints.load_registry(writer_id)
        ver = reg.get("active_version")
        if ver is None:
            return None
        ver_int = int(ver)
        with self._lock:
            cached = self._model_cache.get(writer_id)
            if cached is not None and cached[0] == ver_int:
                return cached[1]
        loaded = self.checkpoints.load_version(writer_id, ver_int)
        if loaded is not None:
            with self._lock:
                self._model_cache[writer_id] = (ver_int, loaded)
        return loaded

    def predict_live(
        self,
        writer_id: str,
        *,
        raw_strokes: list[Any] | None = None,
        landmarks: np.ndarray | None = None,
        tracking_valid: np.ndarray | None = None,
        pen_state: np.ndarray | None = None,
        cap_xy: np.ndarray | None = None,
        finger: str = "index",
        restore_raw: bool = False,
    ) -> dict[str, Any]:
        clean_res = self.clean_preview(writer_id, raw_strokes or [])
        strokes_for_pred = clean_res["raw_strokes"] if restore_raw else clean_res["cleaned_strokes"]
        ink_vec = extract_ink_features(strokes_for_pred)
        kin_seq = (
            extract_kinematic_sequence(landmarks, tracking_valid, pen_state, cap_xy, finger=finger)
            if landmarks is not None or cap_xy is not None
            else []
        )
        model = self.active_model(writer_id)
        cfg = self.load_studio_config(writer_id)
        if model is None:
            return {
                "cleaner": clean_res,
                "prediction": {
                    "status": "NOT_ENOUGH_DATA",
                    "reason": "No trained model yet. Record at least 2 characters (>= 2 attempts each) and click Train / Improve Model.",
                    "predictions": [],
                    "margin": 0.0,
                },
            }
        pred = model.predict(
            kin_seq,
            ink_vec,
            alpha_override=float(cfg.get("alpha", DEFAULT_FUSION_ALPHA)),
            top_k=3,
        )
        return {"cleaner": clean_res, "prediction": pred}

    def train_sync(self, writer_id: str, *, force_promote: bool = False) -> dict[str, Any]:
        """Run training/evaluation synchronously and update studio job status."""
        cfg = self.load_studio_config(writer_id)
        with self._lock:
            self._jobs[writer_id] = {"status": "TRAINING", "started_at": time.time(), "error": None, "result": None}
        try:
            res = train_and_evaluate_writer_model(
                self.storage,
                writer_id,
                alpha=float(cfg.get("alpha", DEFAULT_FUSION_ALPHA)),
                cleaner_strength=str(cfg.get("noise_filter_strength", "balanced")),
                exclude_flagged=bool(cfg.get("exclude_flagged", False)),
                force_promote=force_promote,
            )
            with self._lock:
                self._model_cache.pop(writer_id, None)
                self._jobs[writer_id] = {
                    "status": "NOT_ENOUGH_DATA" if res.get("status") == "NOT_ENOUGH_DATA" else "READY",
                    "finished_at": time.time(),
                    "error": None,
                    "result": res,
                }
            return res
        except Exception as exc:
            with self._lock:
                self._jobs[writer_id] = {"status": "ERROR", "finished_at": time.time(), "error": str(exc), "result": None}
            raise

    def start_training_async(self, writer_id: str, *, force_promote: bool = False) -> dict[str, Any]:
        with self._lock:
            cur = self._jobs.get(writer_id)
            if cur and cur.get("status") == "TRAINING":
                return {"status": "TRAINING", "already_running": True}
            self._jobs[writer_id] = {"status": "TRAINING", "started_at": time.time(), "error": None, "result": None}

        def _worker() -> None:
            try:
                self.train_sync(writer_id, force_promote=force_promote)
            except Exception:
                pass

        t = threading.Thread(target=_worker, daemon=True, name=f"airwrite-train-{writer_id[:8]}")
        t.start()
        return {"status": "TRAINING", "already_running": False}

    def start_targeted_training_async(
        self,
        writer_id: str,
        *,
        targets: list[str] | None = None,
        focus_target: str | None = None,
        subset_only: bool | None = None,
        include_flagged: bool = False,
        allow_single_session: bool = True,
        force_promote: bool = False,
    ) -> dict[str, Any]:
        clean_targets: list[str] = []
        for t in (targets or []):
            s = str(t or "").strip()
            if s and s not in clean_targets:
                clean_targets.append(s)
        eff_focus = str(focus_target or "").strip() or (clean_targets[0] if len(clean_targets) == 1 else None)
        if subset_only is None:
            eff_subset = len(clean_targets) >= 2
        else:
            eff_subset = bool(subset_only)

        job_id = f"tj_{int(time.time() * 1000)}"
        with self._lock:
            cur = self._targeted_jobs.get(writer_id)
            if cur and cur.get("status") == "RUNNING":
                return {
                    "ok": True,
                    "status": "RUNNING",
                    "already_running": True,
                    "job_id": cur.get("job_id"),
                    "targets": list(cur.get("targets") or []),
                }
            self._targeted_jobs[writer_id] = {
                "status": "RUNNING",
                "job_id": job_id,
                "targets": list(clean_targets),
                "focus_target": eff_focus,
                "subset_only": eff_subset,
                "include_flagged": bool(include_flagged),
                "started_at": time.time(),
            }
            self._jobs[writer_id] = {
                "status": "TRAINING",
                "started_at": time.time(),
                "error": None,
                "result": None,
            }

        cfg = self.load_studio_config(writer_id)
        alpha = float(cfg.get("alpha", DEFAULT_FUSION_ALPHA))
        cleaner_strength = str(cfg.get("noise_filter_strength", "balanced"))

        def _worker() -> None:
            try:
                res = train_and_evaluate_writer_model(
                    self.storage,
                    writer_id,
                    alpha=alpha,
                    cleaner_strength=cleaner_strength,
                    exclude_flagged=not bool(include_flagged),
                    force_promote=bool(force_promote),
                    target_filter=clean_targets or None,
                    focus_target=eff_focus,
                    subset_only=eff_subset,
                    allow_single_session=bool(allow_single_session),
                )
                norm_status = "DONE" if res.get("status") == "OK" else str(res.get("status") or "ERROR")
                job_out = {
                    "status": norm_status,
                    "job_id": job_id,
                    "finished_at": time.time(),
                    "targets": list(clean_targets),
                    "focus_target": eff_focus,
                    "subset_only": eff_subset,
                    "include_flagged": bool(include_flagged),
                    "split_mode": res.get("split_mode"),
                    "targets_trained": list(res.get("targets_trained") or []),
                    "samples_used": int(res.get("samples_used", 0) or 0),
                    "samples_discarded_excluded": int(res.get("samples_discarded_excluded", 0) or 0),
                    "before_acc": res.get("before_acc"),
                    "after_acc": res.get("after_acc"),
                    "promoted": bool(res.get("promoted", False)),
                    "promotion_status": res.get("promotion_status"),
                    "version": res.get("version"),
                    "active_version": res.get("active_version"),
                    "focus_metrics": res.get("focus_metrics"),
                    "per_target_metrics": res.get("per_target_metrics") or {},
                    "reason": res.get("reason") or "",
                }
                with self._lock:
                    self._model_cache.pop(writer_id, None)
                    self._targeted_jobs[writer_id] = job_out
                    self._jobs[writer_id] = {
                        "status": "NOT_ENOUGH_DATA" if norm_status == "NOT_ENOUGH_DATA" else "READY",
                        "finished_at": job_out["finished_at"],
                        "error": None,
                        "result": res,
                    }
            except Exception as exc:
                err_out = {
                    "status": "ERROR",
                    "job_id": job_id,
                    "finished_at": time.time(),
                    "targets": list(clean_targets),
                    "focus_target": eff_focus,
                    "subset_only": eff_subset,
                    "include_flagged": bool(include_flagged),
                    "reason": str(exc),
                }
                with self._lock:
                    self._targeted_jobs[writer_id] = err_out
                    self._jobs[writer_id] = {
                        "status": "ERROR",
                        "finished_at": err_out["finished_at"],
                        "error": str(exc),
                        "result": None,
                    }

        th = threading.Thread(target=_worker, daemon=True, name=f"airwrite-target-train-{writer_id[:8]}")
        th.start()
        return {
            "ok": True,
            "status": "RUNNING",
            "already_running": False,
            "job_id": job_id,
            "targets": list(clean_targets),
            "focus_target": eff_focus,
            "subset_only": eff_subset,
            "include_flagged": bool(include_flagged),
        }

    def targeted_status(self, writer_id: str | None) -> dict[str, Any]:
        if not writer_id:
            return {
                "ok": True,
                "status": "IDLE",
                "can_rollback": False,
                "active_version": None,
                "history_count": 0,
            }
        reg = self.checkpoints.load_registry(writer_id)
        cur = reg.get("active_version")
        promoted_versions = [int(h["version"]) for h in reg.get("history", []) if h.get("promoted") or int(h["version"]) == cur]
        can_rollback = any(v != cur for v in promoted_versions)
        with self._lock:
            job = dict(self._targeted_jobs.get(writer_id) or {"status": "IDLE"})
        return {
            "ok": True,
            **job,
            "active_version": cur,
            "history_count": len(reg.get("history", [])),
            "can_rollback": can_rollback,
        }

    def rollback_model(self, writer_id: str, target_version: int | None = None) -> dict[str, Any]:
        reg = self.checkpoints.rollback(writer_id, target_version=target_version)
        with self._lock:
            self._model_cache.pop(writer_id, None)
        return reg

    def promote_model(self, writer_id: str, target_version: int) -> dict[str, Any]:
        reg = self.checkpoints.rollback(writer_id, target_version=int(target_version))
        for h in reg["history"]:
            if int(h.get("version", -1)) == int(target_version):
                h["promoted"] = True
        self.checkpoints.save_registry(writer_id, reg)
        with self._lock:
            self._model_cache.pop(writer_id, None)
        return reg

    def answer_coach(
        self,
        writer_id: str,
        *,
        question_id: str,
        choice_id: str,
        option: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        opt = option or {}
        delta = opt.get("delta") or {}
        action = str(opt.get("action") or "ack")
        if isinstance(delta, dict) and delta:
            self.update_studio_config(writer_id, delta)
        rec = append_coach_feedback(
            self.storage.root,
            writer_id,
            {
                "kind": "coach_answer",
                "question_id": str(question_id),
                "choice_id": str(choice_id),
                "action": action,
                "applied_delta": delta,
                "targets": opt.get("targets"),
                "reps": opt.get("reps"),
            },
        )
        return {
            "ok": True,
            "action": action,
            "applied_delta": delta,
            "targets": opt.get("targets"),
            "reps": opt.get("reps"),
            "record": rec,
            "studio_config": self.load_studio_config(writer_id),
        }

    def storage_bytes_for_writer(self, writer_id: str) -> int:
        wid = validate_safe_id(writer_id, "writer_id")
        total = 0
        for base in (Path(self.storage.writers_dir) / wid, Path(self.storage.root) / "models" / wid):
            if base.is_dir():
                for f in base.rglob("*"):
                    if f.is_file():
                        try:
                            total += f.stat().st_size
                        except OSError:
                            pass
        return total

    def state(self, writer_id: str | None, *, counts_by_target: dict[str, int] | None = None) -> dict[str, Any]:
        if not writer_id:
            return {
                "unlocked": True,
                "calibration_required": False,
                "writer_id": None,
                "studio_config": dict(DEFAULT_STUDIO_CONFIG),
                "training_job": {"status": "IDLE"},
                "active_model": None,
                "registry": {"active_version": None, "history": []},
                "coach_questions": [],
                "coach_feedback_count": 0,
                "storage_kb": 0.0,
            }
        cfg = self.load_studio_config(writer_id)
        reg = self.checkpoints.load_registry(writer_id)
        active = self.active_model(writer_id)
        with self._lock:
            job = dict(self._jobs.get(writer_id) or {"status": "READY" if active else "IDLE"})
        last_res = job.get("result")
        metrics = (
            last_res
            if isinstance(last_res, dict) and last_res.get("status") == "OK"
            else (active.metrics if active is not None else {})
        )
        stats = metrics.get("dataset_stats") or {}
        if not stats and counts_by_target:
            _, stats = collect_writer_training_features(
                self.storage,
                writer_id,
                cleaner_strength=str(cfg.get("noise_filter_strength", "balanced")),
                exclude_flagged=bool(cfg.get("exclude_flagged", False)),
            )
        fb_hist = read_coach_feedback(self.storage.root, writer_id)
        questions = generate_coach_questions(
            model_metrics=metrics,
            dataset_stats=stats,
            counts_by_target=counts_by_target,
            studio_config=cfg,
            feedback_history=fb_hist,
        )
        storage_kb = round(self.storage_bytes_for_writer(writer_id) / 1024.0, 2)
        return {
            "unlocked": True,
            "calibration_required": False,
            "writer_id": writer_id,
            "studio_config": cfg,
            "training_job": job,
            "active_model": (
                {
                    "version": active.version,
                    "classes": list(active.classes),
                    "alpha": active.alpha,
                    "metrics": active.metrics,
                    "created_at": active.created_at,
                }
                if active is not None else None
            ),
            "registry": reg,
            "coach_questions": questions,
            "coach_feedback_count": len(fb_hist),
            "storage_kb": storage_kb,
        }
