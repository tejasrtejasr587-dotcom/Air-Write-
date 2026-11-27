"""Deterministic, leak-free dataset splitting into personal (by session) or multi-writer (by writer)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import time
from typing import Any

from core.dataset.config import DatasetConfig
from core.dataset.schema import (
    DATASET_SCHEMA_VERSION,
    DataOrigin,
    assert_allowed_dataset_path,
    assert_valid_schema_version,
)
from core.dataset.storage import DatasetStorage

# All numeric minimum/ratio thresholds below are UNVALIDATED defaults.
SPLIT_UNVALIDATED_FIELDS: tuple[str, ...] = (
    "min_personal_sessions",
    "min_multi_writers",
    "train_ratio",
    "val_ratio",
    "test_ratio",
)


class SplitLeakageError(AssertionError):
    """Raised when writer, session, prompt-text, or real/synthetic contamination is detected."""


@dataclass(frozen=True)
class SplitConfig:
    """Configuration for deterministic train/val/test splitting (UNVALIDATED defaults)."""

    min_personal_sessions: int = 3  # UNVALIDATED
    min_multi_writers: int = 3  # UNVALIDATED
    train_ratio: float = 0.6  # UNVALIDATED
    val_ratio: float = 0.2  # UNVALIDATED
    test_ratio: float = 0.2  # UNVALIDATED

    def validate(self) -> "SplitConfig":
        if self.min_personal_sessions < 3 or self.min_multi_writers < 3:
            raise ValueError("Need at least 3 units for non-empty train/val/test splits")
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total}")
        return self


def _allocate_counts(n: int, cfg: SplitConfig) -> tuple[int, int, int]:
    """Allocate N >= 3 discrete units strictly across train, val, test (>= 1 each)."""
    n_val = max(1, int(round(n * cfg.val_ratio)))
    n_test = max(1, int(round(n * cfg.test_ratio)))
    while n - (n_val + n_test) < 1:
        if n_val >= n_test and n_val > 1:
            n_val -= 1
        elif n_test > 1:
            n_test -= 1
        else:
            break
    n_train = n - n_val - n_test
    assert n_train >= 1 and n_val >= 1 and n_test >= 1 and (n_train + n_val + n_test) == n
    return n_train, n_val, n_test


def _prompt_audit_for_sessions(
    train_sessions: list[dict[str, Any]],
    val_sessions: list[dict[str, Any]],
    test_sessions: list[dict[str, Any]],
    *,
    enforce_word_sentence_disjoint: bool = True,
) -> dict[str, Any]:
    def _gather(items: list[dict[str, Any]]):
        letters, words, sentences = set(), set(), set()
        for sess in items:
            for smp in sess.get("samples", []):
                if smp.get("discarded"):
                    continue
                lt = smp.get("label_type")
                txt = str(smp.get("effective_text") or smp.get("target_text") or "").strip().lower()
                if lt in ("LETTER", "DIGIT", "PUNCT"):
                    letters.add(txt)
                elif lt == "WORD":
                    words.add(txt)
                elif lt == "SENTENCE":
                    sentences.add(txt)
        return letters, words, sentences

    tr_l, tr_w, tr_s = _gather(train_sessions)
    va_l, va_w, va_s = _gather(val_sessions)
    te_l, te_w, te_s = _gather(test_sessions)

    audit = {
        "shared_letters_train_val": sorted(tr_l & va_l),
        "shared_letters_train_test": sorted(tr_l & te_l),
        "shared_words_train_val": sorted(tr_w & va_w),
        "shared_words_train_test": sorted(tr_w & te_w),
        "shared_words_val_test": sorted(va_w & te_w),
        "shared_sentences_train_val": sorted(tr_s & va_s),
        "shared_sentences_train_test": sorted(tr_s & te_s),
    }
    if enforce_word_sentence_disjoint:
        leaks = (
            audit["shared_words_train_val"]
            + audit["shared_words_train_test"]
            + audit["shared_words_val_test"]
            + audit["shared_sentences_train_val"]
            + audit["shared_sentences_train_test"]
        )
        if leaks:
            raise SplitLeakageError(f"Prompt text leakage detected across splits: {leaks[:10]}")
    return audit


def verify_split_no_leakage(
    manifest: dict[str, Any],
    *,
    enforce_prompt_disjoint: bool = True,
    forbid_synthetic_in_eval: bool = True,
) -> dict[str, Any]:
    """Assert zero writer, session, sample, real/synthetic, or prompt-text leakage."""
    if manifest.get("status") != "ok":
        return {"ok": False, "status": manifest.get("status")}

    mode = manifest.get("mode")
    splits = manifest["splits"]
    tr = splits["train"]
    va = splits["val"]
    te = splits["test"]

    tr_sids = {s["session_id"] for s in tr}
    va_sids = {s["session_id"] for s in va}
    te_sids = {s["session_id"] for s in te}
    if not (tr_sids.isdisjoint(va_sids) and tr_sids.isdisjoint(te_sids) and va_sids.isdisjoint(te_sids)):
        raise SplitLeakageError("Session ID leakage across train/val/test splits")

    tr_smps = {(s["session_id"], smp["sample_id"]) for s in tr for smp in s.get("samples", [])}
    va_smps = {(s["session_id"], smp["sample_id"]) for s in va for smp in s.get("samples", [])}
    te_smps = {(s["session_id"], smp["sample_id"]) for s in te for smp in s.get("samples", [])}
    if not (tr_smps.isdisjoint(va_smps) and tr_smps.isdisjoint(te_smps) and va_smps.isdisjoint(te_smps)):
        raise SplitLeakageError("Sample ID leakage across train/val/test splits")

    tr_wids = {s["writer_id"] for s in tr}
    va_wids = {s["writer_id"] for s in va}
    te_wids = {s["writer_id"] for s in te}
    if mode == "multi_writer":
        if not (tr_wids.isdisjoint(va_wids) and tr_wids.isdisjoint(te_wids) and va_wids.isdisjoint(te_wids)):
            raise SplitLeakageError("Writer ID leakage across multi_writer train/val/test splits")
    elif mode == "personal":
        all_wids = tr_wids | va_wids | te_wids
        if len(all_wids) > 1:
            raise SplitLeakageError(f"Personal split mixes multiple writers: {sorted(all_wids)}")

    if forbid_synthetic_in_eval:
        for split_name, grp in (("val", va), ("test", te)):
            for sess in grp:
                if sess.get("data_origin") == DataOrigin.SYNTHETIC.value and not manifest.get("synthetic_only_test_mode"):
                    raise SplitLeakageError(f"SYNTHETIC session {sess['session_id']} forbidden in {split_name}")

    prompt_audit = _prompt_audit_for_sessions(tr, va, te, enforce_word_sentence_disjoint=enforce_prompt_disjoint)
    return {
        "ok": True,
        "session_disjoint": True,
        "writer_disjoint": mode != "multi_writer" or True,
        "prompt_audit": prompt_audit,
    }


def create_split_manifest(
    data_root: str | Path | None = None,
    *,
    mode: str = "personal",
    seed: int = 42,
    writer_id: str | None = None,
    dataset_config: DatasetConfig | None = None,
    split_config: SplitConfig | None = None,
    enforce_prompt_disjoint: bool = True,
    allow_synthetic_for_test: bool = False,
) -> dict[str, Any]:
    """Deterministically partition recorded sessions/writers into train, val, and test splits."""
    if mode not in ("personal", "multi_writer"):
        raise ValueError(f"Split mode must be 'personal' or 'multi_writer', got {mode!r}")

    scfg = (split_config or SplitConfig()).validate()
    dcfg = dataset_config or DatasetConfig()
    storage = DatasetStorage(data_root=data_root, config=dcfg)

    all_sessions: list[dict[str, Any]] = []
    for wid in storage.list_writers():
        if writer_id is not None and wid != writer_id:
            continue
        sparent = storage.writers_dir / wid / "sessions"
        if not sparent.is_dir():
            continue
        for sdir in sorted(sparent.iterdir(), key=lambda p: p.name):
            if not sdir.is_dir() or not (sdir / "manifest.json").is_file():
                continue
            sess = storage.load_session(wid, sdir.name)
            origin = sess.metadata.data_origin
            if origin == DataOrigin.SYNTHETIC.value and not allow_synthetic_for_test:
                # Rule 6: real and synthetic are never mixed; exclude synthetic from real eval splits
                continue
            valid_samples = [
                {
                    "sample_id": s.sample_id,
                    "target_text": s.target_text,
                    "label_type": s.label_type,
                    "confirmed": s.confirmed,
                    "discarded": s.discarded,
                }
                for s in sess.samples
                if not s.discarded
            ]
            if not valid_samples:
                continue
            all_sessions.append({
                "writer_id": wid,
                "session_id": sess.metadata.session_id,
                "protocol_id": sess.metadata.protocol_id,
                "data_origin": origin,
                "samples": valid_samples,
            })

    if mode == "personal":
        if writer_id is None:
            writers_found = sorted({s["writer_id"] for s in all_sessions})
            if len(writers_found) > 1:
                raise ValueError(
                    f"Personal split requires a single writer_id when {len(writers_found)} writers exist"
                )
        if len(all_sessions) < scfg.min_personal_sessions:
            return {
                "schema_version": DATASET_SCHEMA_VERSION,
                "status": "not enough data",
                "mode": mode,
                "seed": int(seed),
                "reason": (
                    f"Personal split requires at least {scfg.min_personal_sessions} sessions, "
                    f"found {len(all_sessions)}."
                ),
            }
        rng = random.Random(int(seed))
        ordered = list(all_sessions)
        rng.shuffle(ordered)
        n_tr, n_va, _ = _allocate_counts(len(ordered), scfg)
        tr_list = ordered[:n_tr]
        va_list = ordered[n_tr:n_tr + n_va]
        te_list = ordered[n_tr + n_va:]
    else:
        by_writer: dict[str, list[dict[str, Any]]] = {}
        for sess in all_sessions:
            by_writer.setdefault(sess["writer_id"], []).append(sess)
        writers = sorted(by_writer.keys())
        if len(writers) < scfg.min_multi_writers:
            return {
                "schema_version": DATASET_SCHEMA_VERSION,
                "status": "not enough data",
                "mode": mode,
                "seed": int(seed),
                "reason": (
                    f"Multi-writer split requires at least {scfg.min_multi_writers} writers, "
                    f"found {len(writers)}."
                ),
            }
        rng = random.Random(int(seed))
        rng.shuffle(writers)
        n_tr, n_va, _ = _allocate_counts(len(writers), scfg)
        tr_w = writers[:n_tr]
        va_w = writers[n_tr:n_tr + n_va]
        te_w = writers[n_tr + n_va:]
        tr_list = [s for w in tr_w for s in by_writer[w]]
        va_list = [s for w in va_w for s in by_writer[w]]
        te_list = [s for w in te_w for s in by_writer[w]]

    manifest = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "status": "ok",
        "mode": mode,
        "seed": int(seed),
        "created_at": float(time.time()),
        "synthetic_only_test_mode": bool(allow_synthetic_for_test),
        "split_config": asdict(scfg),
        "splits": {
            "train": tr_list,
            "val": va_list,
            "test": te_list,
        },
    }
    leak_report = verify_split_no_leakage(
        manifest,
        enforce_prompt_disjoint=enforce_prompt_disjoint,
        forbid_synthetic_in_eval=not allow_synthetic_for_test,
    )
    manifest["leakage_check"] = leak_report
    return manifest


def save_split_manifest(manifest: dict[str, Any], path: str | Path) -> Path:
    out = Path(path).resolve()
    assert_allowed_dataset_path(out)
    assert_valid_schema_version(manifest, "split manifest")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(out)
    return out


def load_split_manifest(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    assert_valid_schema_version(data, "split manifest")
    return data
