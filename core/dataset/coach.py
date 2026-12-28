"""Evidence-driven 'Ask Me How to Make It Better' Coach & feedback logger.

Every Coach question is generated strictly from real measured validation metrics,
quality flag rates, and user cleaner Keep/Restore counts. Every user choice and
applied config delta is appended atomically to <data_root>/models/<writer_id>/coach_feedback.jsonl.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from core.dataset.schema import validate_safe_id


def coach_feedback_path(data_root: str | Path, writer_id: str) -> Path:
    wid = validate_safe_id(writer_id, "writer_id")
    return Path(data_root) / "models" / wid / "coach_feedback.jsonl"


def read_coach_feedback(data_root: str | Path, writer_id: str) -> list[dict[str, Any]]:
    fpath = coach_feedback_path(data_root, writer_id)
    if not fpath.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in fpath.read_text(encoding="utf-8").splitlines():
        txt = line.strip()
        if not txt:
            continue
        try:
            obj = json.loads(txt)
            if isinstance(obj, dict):
                rows.append(obj)
        except ValueError:
            continue
    return rows


def append_coach_feedback(data_root: str | Path, writer_id: str, entry: dict[str, Any]) -> dict[str, Any]:
    fpath = coach_feedback_path(data_root, writer_id)
    fpath.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": float(entry.get("timestamp", time.time())),
        "writer_id": validate_safe_id(writer_id, "writer_id"),
        **entry,
    }
    with fpath.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, allow_nan=False) + "\n")
    return record


def generate_coach_questions(
    *,
    model_metrics: dict[str, Any] | None = None,
    dataset_stats: dict[str, Any] | None = None,
    counts_by_target: dict[str, int] | None = None,
    studio_config: dict[str, Any] | None = None,
    feedback_history: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build actionable Coach Q&A cards strictly grounded in measured metrics."""
    questions: list[dict[str, Any]] = []
    metrics = model_metrics or {}
    stats = dataset_stats or {}
    counts = counts_by_target or {}
    cfg = studio_config or {}
    dismissed = {
        str(r.get("question_id"))
        for r in (feedback_history or [])[-12:]
        if r.get("question_id") and r.get("choice_id") in ("keep", "skip", "keep_all")
    }

    # 1) Confusion pairs from measured validation confusion matrix
    for row in metrics.get("confusion_pairs", [])[:2]:
        pair = row.get("pair") or []
        if len(pair) != 2:
            continue
        a, b = str(pair[0]), str(pair[1])
        qid = f"confusion_{a}_{b}"
        if qid in dismissed:
            continue
        err_cnt = int(row.get("errors", 0))
        err_pct = round(float(row.get("error_rate", 0.0)) * 100.0, 1)
        if err_cnt <= 0:
            continue
        questions.append({
            "id": qid,
            "kind": "confusion_pair",
            "title": f"Confused '{a}' and '{b}'",
            "question": f"Confused '{a}' and '{b}' on {err_pct}% of held-out attempts ({err_cnt} mismatch(es)). How should we improve separation?",
            "evidence": {"pair": [a, b], "errors": err_cnt, "error_rate_pct": err_pct},
            "options": [
                {"id": "fight_twin", "label": f"Fight Twin: '{a}' vs '{b}'", "action": "fight_twin_drill", "pair": [a, b], "targets": [a, b], "reps": 4},
                {"id": "record_both", "label": f"Record 5 More of '{a}' & '{b}'", "action": "drill_targets", "targets": [a, b], "reps": 5},
                {"id": "prioritize_finger", "label": "Prioritize Finger Direction", "action": "tune_config", "delta": {"alpha": 0.75}},
                {"id": "keep", "label": "Keep as Is", "action": "ack", "delta": {}},
            ],
        })

    # 2) Auto-eraser / noise filter feedback check
    keep_cnt = int(cfg.get("cleaner_keep_count", 0))
    rest_cnt = int(cfg.get("cleaner_restore_count", 0))
    cur_strength = str(cfg.get("noise_filter_strength", "balanced"))
    if (rest_cnt >= 1 or keep_cnt >= 3) and "cleaner_check" not in dismissed:
        questions.append({
            "id": "cleaner_check",
            "kind": "cleaner_feedback",
            "title": "Auto-Eraser Sensitivity Check",
            "question": (
                f"You restored removed strokes {rest_cnt} time(s) vs kept clean {keep_cnt} time(s) "
                f"(current filter: {cur_strength}). Adjust noise filtering?"
            ),
            "evidence": {"restore_count": rest_cnt, "keep_count": keep_cnt, "noise_filter_strength": cur_strength},
            "options": [
                {"id": "gentler", "label": "Make Gentler", "action": "tune_config", "delta": {"noise_filter_strength": "gentle"}},
                {"id": "keep", "label": "Keep Current", "action": "ack", "delta": {}},
                {"id": "stronger", "label": "Make Stronger", "action": "tune_config", "delta": {"noise_filter_strength": "strong"}},
                {
                    "id": "protect_dots",
                    "label": "Protect Dots More",
                    "action": "tune_config",
                    "delta": {"protect_diacritics": True, "diacritic_x_margin_ratio": 0.90, "noise_filter_strength": "gentle"},
                },
            ],
        })

    # 3) Weak accuracy or under-sampled (< 5 attempts) letters
    weak_acc = [str(ch) for ch in metrics.get("weak_letters", [])]
    low_cov = [str(ch) for ch, cnt in sorted(counts.items()) if 1 <= int(cnt) < 5 and ch not in weak_acc]
    drill_candidates = (weak_acc + low_cov)[:8]
    if drill_candidates and "weak_letters" not in dismissed:
        parts = []
        if weak_acc:
            parts.append(f"low accuracy on {', '.join(weak_acc[:5])}")
        if low_cov:
            parts.append(f"< 5 attempts on {', '.join(low_cov[:6])}")
        questions.append({
            "id": "weak_letters",
            "kind": "coverage_or_weak",
            "title": "Boost Under-Sampled / Weak Targets",
            "question": f"Measured {' and '.join(parts)}. Start a focused 5-rep drill for these characters?",
            "evidence": {"weak_letters": weak_acc, "low_coverage": low_cov},
            "options": [
                {"id": "drill_weak", "label": "Start Targeted Drill", "action": "drill_targets", "targets": drill_candidates, "reps": 5},
                {"id": "skip", "label": "Skip", "action": "ack", "delta": {}},
            ],
        })

    # 4) Capture quality alert when >15% of samples are LOW_FPS or LOW_VISIBILITY flagged
    flagged_pct = float(stats.get("flagged_pct", 0.0))
    flagged_n = int(stats.get("flagged_samples", 0))
    total_n = int(stats.get("total_non_discarded", 0))
    if total_n > 0 and flagged_pct > 15.0 and "quality_alert" not in dismissed:
        questions.append({
            "id": "quality_alert",
            "kind": "quality_alert",
            "title": "Data Quality Flag Alert",
            "question": (
                f"{flagged_pct:.1f}% of saved attempts ({flagged_n}/{total_n}) have LOW_FPS or LOW_VISIBILITY flags. "
                "Exclude flagged attempts when training?"
            ),
            "evidence": {"flagged_pct": flagged_pct, "flagged_samples": flagged_n, "total_samples": total_n},
            "options": [
                {"id": "exclude_flagged", "label": "Exclude Flagged Samples", "action": "tune_config", "delta": {"exclude_flagged": True}},
                {"id": "keep_all", "label": "Keep All Samples", "action": "tune_config", "delta": {"exclude_flagged": False}},
            ],
        })

    return questions
