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
    train_fight_twin_bucket,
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

LOWERCASE_AZ = tuple("abcdefghijklmnopqrstuvwxyz")
UPPERCASE_AZ = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
DIGITS_09 = tuple("0123456789")
SYMBOLS_COMMON = (".", ",", "?", "!", "-", "+", "=", "*", "/", "(", ")", "@", "#", "&")


def _effective_manifest_label(smp: dict[str, Any]) -> str:
    vt = str(smp.get("verified_text") or "").strip()
    if vt:
        return vt
    revs = smp.get("label_revisions")
    if isinstance(revs, list) and revs:
        for rev in reversed(revs):
            if isinstance(rev, dict):
                nt = str(rev.get("new_text") or rev.get("corrected_text") or rev.get("target_text") or "").strip()
                if nt:
                    return nt
    return str(smp.get("target_text") or "").strip()


def _letter_group(target: str) -> str:
    if target in LOWERCASE_AZ:
        return "lower"
    if target in UPPERCASE_AZ:
        return "upper"
    if target in DIGITS_09:
        return "digits"
    if target in SYMBOLS_COMMON:
        return "symbols"
    return "custom"


def _summarize_status_group(entries: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(entries)
    collected = sum(1 for e in entries if e["clean_samples"] > 0)
    trained = sum(1 for e in entries if e["trained"])
    strong = sum(1 for e in entries if e["tier"] == "strong")
    fair = sum(1 for e in entries if e["tier"] == "fair")
    weak = sum(1 for e in entries if e["tier"] == "weak")
    untrained = sum(1 for e in entries if e["tier"] == "untrained")
    empty = sum(1 for e in entries if e["tier"] == "empty")
    stale = sum(1 for e in entries if e["tier"] == "stale")
    in_model_unscored = sum(1 for e in entries if e["tier"] == "in_model_unscored")
    scored_accs = [e["accuracy_pct"] for e in entries if e["accuracy_pct"] is not None]
    avg_acc = round(sum(scored_accs) / len(scored_accs)) if scored_accs else None
    return {
        "total_letters": total,
        "collected_count": collected,
        "trained_count": trained,
        "trained_pct": round(trained / total * 100) if total > 0 else 0,
        "strong_count": strong,
        "fair_count": fair,
        "weak_count": weak,
        "untrained_count": untrained,
        "empty_count": empty,
        "stale_count": stale,
        "in_model_unscored_count": in_model_unscored,
        "avg_accuracy_pct": avg_acc,
    }


def compute_letter_training_status(
    storage: DatasetStorage,
    writer_id: str | None,
    *,
    target_goal: int = 10,
    model: DualStreamLetterModel | None = None,
) -> dict[str, Any]:
    """Compute honest per-letter training/readiness status from JSON manifests + active checkpoint."""
    goal = max(1, int(target_goal or 10))
    clean_counts: dict[str, int] = {}
    flagged_counts: dict[str, int] = {}
    discarded_counts: dict[str, int] = {}
    sessions_by_target: dict[str, set[str]] = {}

    if writer_id:
        wid = validate_safe_id(writer_id, "writer_id")
        sparent = Path(storage.writers_dir) / wid / "sessions"
        if sparent.is_dir():
            for sdir in sorted(sparent.iterdir(), key=lambda p: p.name):
                mpath = sdir / "manifest.json"
                if not (sdir.is_dir() and mpath.is_file()):
                    continue
                try:
                    man = json.loads(mpath.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                sid = str(man.get("session_id") or sdir.name)
                for smp in man.get("samples", []):
                    if not isinstance(smp, dict):
                        continue
                    lbl = _effective_manifest_label(smp)
                    if not lbl:
                        continue
                    if bool(smp.get("discarded", False)):
                        discarded_counts[lbl] = discarded_counts.get(lbl, 0) + 1
                    elif bool(smp.get("fps_flag", False)) or bool(smp.get("visibility_flag", False)):
                        flagged_counts[lbl] = flagged_counts.get(lbl, 0) + 1
                    else:
                        clean_counts[lbl] = clean_counts.get(lbl, 0) + 1
                        sessions_by_target.setdefault(lbl, set()).add(sid)
        active = model if model is not None else ModelCheckpointStore(storage.root).load_active(wid)
    else:
        wid = None
        active = model

    has_model = active is not None
    trained_set = set(getattr(active, "trained_targets", None) or getattr(active, "classes", None) or []) if active else set()
    train_counts = (
        getattr(active, "train_sample_counts", None)
        or ((active.metrics or {}).get("train_sample_counts") or (active.metrics or {}).get("class_counts") or {})
        if active else {}
    )
    ptm = (
        getattr(active, "per_target_metrics", None)
        or ((active.metrics or {}).get("per_target_metrics") or {})
        if active else {}
    )
    cm = ((active.metrics or {}).get("confusion_matrix") or {}) if active else {}
    default_split = (
        str(
            (active.metrics or {}).get("split_mode")
            or ("MULTI_SESSION" if (active.metrics or {}).get("evaluation_mode") == "CROSS_SESSION" else "SINGLE_SESSION_ESTIMATE")
        )
        if active else "NONE"
    )
    trained_at = str(getattr(active, "trained_at", "") or (active.metrics or {}).get("trained_at") or "") if active else ""

    all_targets: list[str] = list(LOWERCASE_AZ) + list(UPPERCASE_AZ) + list(DIGITS_09) + list(SYMBOLS_COMMON)
    seen = set(all_targets)
    extras = sorted(
        (set(clean_counts) | set(flagged_counts) | set(discarded_counts) | trained_set) - seen
    )
    all_targets.extend(extras)

    letters: dict[str, dict[str, Any]] = {}
    for ch in all_targets:
        clean_n = int(clean_counts.get(ch, 0))
        flagged_n = int(flagged_counts.get(ch, 0))
        disc_n = int(discarded_counts.get(ch, 0))
        sess_n = len(sessions_by_target.get(ch, ()))
        readiness_pct = min(100, round(clean_n / goal * 100))
        trained = ch in trained_set
        stale = bool(trained and (ch in train_counts) and clean_n != int(train_counts[ch]))

        tm = ptm.get(ch) if isinstance(ptm, dict) else None
        eval_total = 0
        eval_correct = 0
        acc_val: float | None = None
        split_mode = "NONE"
        confused_with: list[str] = []

        if isinstance(tm, dict):
            eval_total = int(tm.get("eval_total", tm.get("val_count", 0)) or 0)
            row_cm = cm.get(ch) if isinstance(cm, dict) else None
            if tm.get("eval_correct") is not None:
                eval_correct = int(tm["eval_correct"])
            elif isinstance(row_cm, dict) and eval_total > 0:
                eval_correct = int(row_cm.get(ch, 0))
            raw_acc = tm.get("accuracy") if tm.get("accuracy") is not None else tm.get("acc")
            if eval_total > 0:
                if raw_acc is not None:
                    acc_val = float(raw_acc)
                else:
                    acc_val = eval_correct / eval_total
                split_mode = str(tm.get("split_mode") or default_split)
            for item in tm.get("confused_with") or []:
                if isinstance(item, dict):
                    nm = str(item.get("target") or item.get("label") or "").strip()
                    if nm:
                        confused_with.append(nm)
                elif isinstance(item, str) and item.strip():
                    confused_with.append(item.strip())
        elif trained and isinstance(cm, dict) and isinstance(cm.get(ch), dict):
            row_cm = cm[ch]
            eval_total = sum(int(v) for v in row_cm.values())
            if eval_total > 0:
                eval_correct = int(row_cm.get(ch, 0))
                acc_val = eval_correct / eval_total
                split_mode = default_split
                c_pairs = sorted(
                    ((p_lbl, int(cnt)) for p_lbl, cnt in row_cm.items() if p_lbl and p_lbl != ch and int(cnt) > 0),
                    key=lambda r: (-r[1], r[0]),
                )
                confused_with = [p_lbl for p_lbl, _ in c_pairs[:5]]

        accuracy_pct = round(acc_val * 100) if (eval_total > 0 and acc_val is not None) else None

        if not trained and clean_n == 0:
            tier = "empty"
            display_pct: int | None = 0
            display_label = "0%"
        elif not trained and clean_n > 0:
            tier = "untrained"
            display_pct = readiness_pct
            display_label = f"{readiness_pct}% raw"
        elif trained and stale and clean_n > 0:
            tier = "stale"
            display_pct = accuracy_pct if accuracy_pct is not None else readiness_pct
            display_label = "Retrain"
        elif trained and accuracy_pct is not None:
            if accuracy_pct < 60:
                tier = "weak"
            elif accuracy_pct < 85:
                tier = "fair"
            else:
                tier = "strong"
            display_pct = accuracy_pct
            display_label = f"{accuracy_pct}%"
        else:
            tier = "in_model_unscored"
            display_pct = None
            display_label = "In Model"

        letters[ch] = {
            "target": ch,
            "group": _letter_group(ch),
            "clean_samples": clean_n,
            "flagged_samples": flagged_n,
            "discarded_samples": disc_n,
            "session_count": sess_n,
            "target_goal": goal,
            "readiness_pct": readiness_pct,
            "trained": trained,
            "stale": stale,
            "accuracy_pct": accuracy_pct,
            "eval_correct": eval_correct,
            "eval_total": eval_total,
            "split_mode": split_mode,
            "confused_with": confused_with[:5],
            "tier": tier,
            "display_pct": display_pct,
            "display_label": display_label,
            "needs_focus": tier in ("empty", "untrained", "stale", "weak", "fair"),
        }

    all_list = list(letters.values())
    summaries = {
        "overall": _summarize_status_group(all_list),
        "lower": _summarize_status_group([e for e in all_list if e["group"] == "lower"]),
        "upper": _summarize_status_group([e for e in all_list if e["group"] == "upper"]),
        "digits": _summarize_status_group([e for e in all_list if e["group"] == "digits"]),
        "symbols": _summarize_status_group([e for e in all_list if e["group"] == "symbols"]),
    }

    return {
        "ok": True,
        "writer_id": wid,
        "model_version": active.version if active is not None else None,
        "has_trained_model": has_model,
        "trained_at": trained_at,
        "target_goal": goal,
        "summaries": summaries,
        "letters": letters,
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

    def start_fight_twin_training_async(
        self,
        writer_id: str,
        target_a: str,
        target_b: str,
        *,
        exclude_flagged: bool = True,
        allow_single_session: bool = True,
    ) -> dict[str, Any]:
        """Run isolated contrastive Fight-Twin micro-judge training on a daemon thread."""
        a, b = str(target_a or "").strip(), str(target_b or "").strip()
        job_id = f"ft_{int(time.time() * 1000)}"
        with self._lock:
            self._targeted_jobs[writer_id] = {
                "status": "RUNNING",
                "job_id": job_id,
                "targets": [a, b],
                "pair": [a, b],
                "kind": "fight_twin",
                "started_at": time.time(),
            }

        def _worker() -> None:
            try:
                res = train_fight_twin_bucket(
                    self.storage,
                    writer_id,
                    a,
                    b,
                    exclude_flagged=exclude_flagged,
                    allow_single_session=allow_single_session,
                )
                norm_status = "DONE" if res.get("status") == "OK" else str(res.get("status") or "ERROR")
                out = {
                    "status": norm_status,
                    "job_id": job_id,
                    "kind": "fight_twin",
                    "pair": [a, b],
                    "targets": [a, b],
                    "targets_trained": [a, b],
                    "bucket": res.get("bucket"),
                    "split_mode": res.get("split_mode"),
                    "samples_used": int(res.get("samples_used", 0) or 0),
                    "before_acc": res.get("pair_accuracy_before"),
                    "after_acc": res.get("pair_accuracy_after"),
                    "pair_accuracy_before": res.get("pair_accuracy_before"),
                    "pair_accuracy_after": res.get("pair_accuracy_after"),
                    "confusion_count_before": res.get("confusion_count_before"),
                    "confusion_count_after": res.get("confusion_count_after"),
                    "promoted": bool(res.get("promoted", False)),
                    "promotion_status": res.get("promotion_status"),
                    "reason": res.get("reason") or "",
                    "finished_at": time.time(),
                }
                with self._lock:
                    self._model_cache.pop(writer_id, None)
                    self._targeted_jobs[writer_id] = out
            except Exception as exc:
                with self._lock:
                    self._targeted_jobs[writer_id] = {
                        "status": "ERROR",
                        "job_id": job_id,
                        "kind": "fight_twin",
                        "pair": [a, b],
                        "reason": str(exc),
                        "finished_at": time.time(),
                    }

        th = threading.Thread(target=_worker, daemon=True, name=f"airwrite-ft-{writer_id[:8]}")
        th.start()
        return {"ok": True, "status": "RUNNING", "job_id": job_id, "pair": [a, b], "kind": "fight_twin"}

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
