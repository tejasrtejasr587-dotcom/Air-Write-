"""Data-driven collection protocols (PILOT & CORE) with seeded counterbalancing."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import random
from typing import Any

from core.dataset.config import DatasetConfig, load_dataset_config
from core.dataset.prompts import TARGET_PRESET_CATALOGUES
from core.dataset.schema import LabelType
from core.dataset.wordlist import WordListBundle, load_word_list
from core.practice_curriculum import LETTER_EXERCISES

DEFAULT_PROTOCOLS_PATH = Path(__file__).resolve().parent / "data" / "protocols.json"

BLOCK_CONDITION_GRID: tuple[tuple[str, str], ...] = (
    ("normal", "normal"),
    ("slow", "small"),
    ("fast", "large"),
    ("slow", "large"),
    ("fast", "small"),
    ("normal", "large"),
)


def step9d_drills_available() -> bool:
    """Explicitly check whether optional Step 9D transit drills exist in core.transit."""
    try:
        from core import transit
        return hasattr(transit, "get_transit_drills") or hasattr(transit, "TransitDrill")
    except Exception:
        return False


@dataclass(frozen=True)
class ProtocolPrompt:
    prompt_id: str
    task_id: str
    target_text: str
    label_type: str
    repetition: int
    style: str = "isolated"
    instruction: str = ""
    guide_strokes: tuple[tuple[tuple[float, float], ...], ...] = ()
    drill_kind: str | None = None
    speed_tag: str = "normal"
    size_tag: str = "normal"
    distance_tag: str = "normal"
    lighting_tag: str = "normal"

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_id": self.prompt_id,
            "task_id": self.task_id,
            "target_text": self.target_text,
            "label_type": self.label_type,
            "repetition": self.repetition,
            "style": self.style,
            "instruction": self.instruction,
            "guide_strokes": [[list(pt) for pt in st] for st in self.guide_strokes],
            "drill_kind": self.drill_kind,
            "speed_tag": self.speed_tag,
            "size_tag": self.size_tag,
            "distance_tag": self.distance_tag,
            "lighting_tag": self.lighting_tag,
        }


@dataclass(frozen=True)
class CollectionProtocolPlan:
    protocol_id: str
    seed: int
    session_index: int
    description: str
    prompts: tuple[ProtocolPrompt, ...]
    rest_rules: dict[str, Any] = field(default_factory=dict)
    step9d_reused: bool = False
    word_list_license: str = "not verified"

    @property
    def words_used(self) -> tuple[str, ...]:
        return tuple(p.target_text for p in self.prompts if p.label_type == LabelType.WORD.value)


def load_protocols_spec(path: str | Path | None = None) -> dict[str, Any]:
    target = Path(path) if path is not None else DEFAULT_PROTOCOLS_PATH
    if not target.is_file():
        raise FileNotFoundError(f"Protocols data file not found: {target}")
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "protocols" not in data:
        raise ValueError("Protocols JSON must contain a 'protocols' mapping")
    return data


def _dot_to_dot_guide(span: float, y_offset: float) -> tuple[tuple[tuple[float, float], ...], ...]:
    cx = 0.5
    cy = 0.5 + y_offset
    x0 = max(0.12, cx - span / 2.0)
    x1 = min(0.88, cx + span / 2.0)
    return (((x0, cy), (x1, cy)),)


def _word_gap_guide(left_ch: str, right_ch: str) -> tuple[tuple[tuple[float, float], ...], ...]:
    strokes: list[tuple[tuple[float, float], ...]] = []
    for ch, x_shift in ((left_ch, -0.18), (right_ch, 0.18)):
        for g in LETTER_EXERCISES.get(ch.lower(), ()):
            strokes.append(tuple((min(0.92, max(0.08, x + x_shift)), y) for x, y in g.points))
    return tuple(strokes)


def _build_t6_drills(spec: dict[str, Any]) -> list[ProtocolPrompt]:
    t6_cfg = spec.get("t6_drills", {})
    distances = t6_cfg.get("dot_to_dot_distances", [])
    speeds = t6_cfg.get("dot_to_dot_speeds", [])
    pairs = t6_cfg.get("word_gap_pairs", [])
    drills: list[ProtocolPrompt] = []

    for d_item in distances:
        did = str(d_item["id"])
        span = float(d_item["span"])
        y_off = float(d_item.get("y_offset", 0.0))
        guide = _dot_to_dot_guide(span, y_off)
        for spd in speeds:
            drills.append(ProtocolPrompt(
                prompt_id=f"T6:d2d:{did}:{spd}",
                task_id="T6",
                target_text=f"d2d_{did}_{spd}",
                label_type=LabelType.TRANSIT.value,
                repetition=1,
                style="dot_to_dot",
                instruction=f"Hold trigger continuously from start dot to end dot ({did} span, {spd} speed).",
                guide_strokes=guide,
                drill_kind="dot_to_dot",
                speed_tag=spd if spd in ("slow", "normal", "fast") else "normal",
                size_tag="large" if did == "long" else ("small" if did == "short" else "normal"),
            ))

    for a, b in pairs:
        drills.append(ProtocolPrompt(
            prompt_id=f"T6:wordgap:{a}_{b}",
            task_id="T6",
            target_text=f"{a} {b}",
            label_type=LabelType.TRANSIT.value,
            repetition=1,
            style="word_gap",
            instruction=f"Write '{a}', release & transit across the gap, then write '{b}'.",
            guide_strokes=_word_gap_guide(a, b),
            drill_kind="word_gap",
        ))
    return drills


def _counterbalanced_reps(items: list[ProtocolPrompt], repetitions: int, rng: random.Random) -> list[ProtocolPrompt]:
    """Repeat items across R passes with seeded permutation and no adjacent identical target."""
    ordered: list[ProtocolPrompt] = []
    for rep in range(1, repetitions + 1):
        round_items = [
            ProtocolPrompt(
                prompt_id=f"{item.prompt_id}:r{rep}",
                task_id=item.task_id,
                target_text=item.target_text,
                label_type=item.label_type,
                repetition=rep,
                style=item.style,
                instruction=item.instruction,
                guide_strokes=item.guide_strokes,
                drill_kind=item.drill_kind,
                speed_tag=item.speed_tag,
                size_tag=item.size_tag,
                distance_tag=item.distance_tag,
                lighting_tag=item.lighting_tag,
            )
            for item in items
        ]
        rng.shuffle(round_items)
        if ordered and len(round_items) > 1 and ordered[-1].target_text == round_items[0].target_text:
            round_items[0], round_items[-1] = round_items[-1], round_items[0]
        ordered.extend(round_items)
    return ordered


def build_session_plan(
    protocol_id: str = "PILOT",
    *,
    seed: int = 0,
    session_index: int = 0,
    config: DatasetConfig | None = None,
    protocols_path: str | Path | None = None,
    word_list_path: str | Path | None = None,
    word_bundle: WordListBundle | None = None,
    distance_tag: str = "normal",
    lighting_tag: str = "normal",
) -> CollectionProtocolPlan:
    """Build a deterministic, seeded, counterbalanced prompt plan from data files."""
    cfg = config.validate() if config is not None else load_dataset_config()
    pid = protocol_id.upper()
    if pid in TARGET_PRESET_CATALOGUES:
        entry = TARGET_PRESET_CATALOGUES[pid]
        chars = list(entry["targets"])
        prompts_list: list[ProtocolPrompt] = []
        for idx, ch in enumerate(chars, start=1):
            guides = LETTER_EXERCISES.get(ch.lower(), ())
            if "a" <= ch <= "z" or "A" <= ch <= "Z":
                lt = LabelType.LETTER.value
            elif "0" <= ch <= "9":
                lt = LabelType.DIGIT.value
            else:
                lt = LabelType.PUNCT.value
            prompts_list.append(
                ProtocolPrompt(
                    prompt_id=f"{pid}:{idx:03d}:{ch}",
                    task_id=pid,
                    target_text=ch,
                    label_type=lt,
                    repetition=1,
                    style="isolated",
                    instruction=f"Write {lt.lower()} '{ch}' cleanly at your natural pace",
                    guide_strokes=tuple(tuple(tuple(pt) for pt in g.points) for g in guides),
                    distance_tag=distance_tag,
                    lighting_tag=lighting_tag,
                )
            )
        return CollectionProtocolPlan(
            protocol_id=pid,
            seed=int(seed),
            session_index=int(session_index),
            description=str(entry["label"]),
            prompts=tuple(prompts_list),
            rest_rules={"use_config_block_length": True, "use_config_rest_seconds": True},
            step9d_reused=False,
            word_list_license="not applicable (character set)",
        )

    spec = load_protocols_spec(protocols_path)
    protocols = spec["protocols"]
    wb = word_bundle if word_bundle is not None else load_word_list(word_list_path)
    if pid == "WORDS":
        rng_w = random.Random(int(seed) + 100003 * int(session_index))
        wpool = list(wb.words)
        rng_w.shuffle(wpool)
        chosen = wpool[:20]
        return CollectionProtocolPlan(
            protocol_id="WORDS",
            seed=int(seed),
            session_index=int(session_index),
            description="20-word collection set",
            prompts=tuple(
                ProtocolPrompt(
                    prompt_id=f"WORDS:{i:03d}:{w}",
                    task_id="WORDS",
                    target_text=w,
                    label_type=LabelType.WORD.value,
                    repetition=1,
                    style="lifted",
                    instruction=f"Write the word '{w}' cleanly.",
                    distance_tag=distance_tag,
                    lighting_tag=lighting_tag,
                )
                for i, w in enumerate(chosen, start=1)
            ),
            rest_rules={"use_config_block_length": True, "use_config_rest_seconds": True},
            step9d_reused=False,
            word_list_license=getattr(wb, "license_status", "not verified"),
        )
    if pid == "TRANSIT_DRILLS":
        drills = _build_t6_drills(spec)
        return CollectionProtocolPlan(
            protocol_id="TRANSIT_DRILLS",
            seed=int(seed),
            session_index=int(session_index),
            description="Transit & pen-lift drills",
            prompts=tuple(drills),
            rest_rules={"use_config_block_length": True, "use_config_rest_seconds": True},
            step9d_reused=step9d_drills_available(),
            word_list_license="not applicable (transit drills)",
        )
    if pid not in protocols:
        raise ValueError(
            f"Unknown protocol {protocol_id!r}; available: {sorted({*protocols, *TARGET_PRESET_CATALOGUES, 'WORDS', 'TRANSIT_DRILLS'})}"
        )

    pdef = protocols[pid]
    rng = random.Random(int(seed) + 100003 * int(session_index))

    # Build seeded session word permutation so each session picks different word windows
    pool = list(wb.words)
    rng.shuffle(pool)
    word_cursor = 0
    if len(pool) >= 80:
        # Advance start offset deterministically with session_index across the shuffled pool
        base_rng = random.Random(int(seed))
        shared_pool = list(wb.words)
        base_rng.shuffle(shared_pool)
        shift = (session_index * 80) % len(shared_pool)
        pool = shared_pool[shift:] + shared_pool[:shift]

    def _take_words(count: int) -> list[str]:
        nonlocal word_cursor
        out: list[str] = []
        while len(out) < count:
            need = count - len(out)
            chunk = pool[word_cursor:word_cursor + need]
            out.extend(chunk)
            word_cursor += len(chunk)
            if word_cursor >= len(pool):
                word_cursor = 0
                rng.shuffle(pool)
        return out

    sentences_pool = list(spec.get("sentences", []))
    chars_spec = spec.get("characters", {})

    reused_9d = step9d_drills_available()
    all_prompts: list[ProtocolPrompt] = []

    for task in pdef["tasks"]:
        tid = str(task["task_id"])
        kind = str(task["kind"])
        reps = int(task.get("repetitions", 1))
        label_type = str(task["label_type"])
        style = str(task.get("style", "isolated"))

        if kind == "charset":
            charset_name = str(task["charset"])
            chars = list(str(chars_spec[charset_name]))
            base_items = []
            for ch in chars:
                guides = LETTER_EXERCISES.get(ch.lower(), ())
                guide_strokes = tuple(tuple(g.points) for g in guides) if ch.islower() else ()
                base_items.append(ProtocolPrompt(
                    prompt_id=f"{tid}:{ord(ch)}",
                    task_id=tid,
                    target_text=ch,
                    label_type=label_type,
                    repetition=1,
                    style=style,
                    instruction=f"Write '{ch}' ({label_type.lower()}).",
                    guide_strokes=guide_strokes,
                ))
            all_prompts.extend(_counterbalanced_reps(base_items, reps, rng))

        elif kind == "words":
            count = int(task["count"])
            words = _take_words(count)
            base_items = [
                ProtocolPrompt(
                    prompt_id=f"{tid}:{w}",
                    task_id=tid,
                    target_text=w,
                    label_type=LabelType.WORD.value,
                    repetition=1,
                    style=style,
                    instruction=f"Write the word '{w}' ({style} handwriting).",
                )
                for w in words
            ]
            all_prompts.extend(_counterbalanced_reps(base_items, reps, rng))

        elif kind == "sentences":
            count = int(task["count"])
            if not sentences_pool:
                raise ValueError("No sentences defined in protocols spec")
            s_rng = random.Random(int(seed) + 7919 * int(session_index))
            shuffled_sents = list(sentences_pool)
            s_rng.shuffle(shuffled_sents)
            if len(shuffled_sents) >= count:
                offset = (session_index * count) % len(shuffled_sents)
                chosen = (shuffled_sents + shuffled_sents)[offset:offset + count]
            else:
                chosen = [shuffled_sents[i % len(shuffled_sents)] for i in range(count)]
            base_items = [
                ProtocolPrompt(
                    prompt_id=f"{tid}:s{idx}",
                    task_id=tid,
                    target_text=sent,
                    label_type=LabelType.SENTENCE.value,
                    repetition=1,
                    style=style,
                    instruction="Write the full sentence naturally.",
                )
                for idx, sent in enumerate(chosen)
            ]
            all_prompts.extend(_counterbalanced_reps(base_items, reps, rng))

        elif kind == "transit_drills":
            drills = _build_t6_drills(spec)
            all_prompts.extend(_counterbalanced_reps(drills, reps, rng))

        else:
            raise ValueError(f"Unknown task kind in protocol: {kind!r}")

    # Assign counterbalanced speed & size tags across chunks/blocks cleanly
    cond_pairs = list(BLOCK_CONDITION_GRID)
    cond_rng = random.Random(int(seed) + 31337 * int(session_index))
    cond_rng.shuffle(cond_pairs)
    chunk_size = max(1, len(all_prompts) // len(cond_pairs))
    tagged_prompts: list[ProtocolPrompt] = []
    for idx, p in enumerate(all_prompts):
        # Preserve explicit speed/size already set on T6 dot-to-dot drills
        if p.drill_kind == "dot_to_dot":
            spd, sz = p.speed_tag, p.size_tag
        else:
            c_idx = min(len(cond_pairs) - 1, idx // chunk_size)
            spd, sz = cond_pairs[c_idx]
        tagged_prompts.append(ProtocolPrompt(
            prompt_id=p.prompt_id,
            task_id=p.task_id,
            target_text=p.target_text,
            label_type=p.label_type,
            repetition=p.repetition,
            style=p.style,
            instruction=p.instruction,
            guide_strokes=p.guide_strokes,
            drill_kind=p.drill_kind,
            speed_tag=spd,
            size_tag=sz,
            distance_tag=distance_tag,
            lighting_tag=lighting_tag,
        ))

    rest_rules = dict(pdef.get("rest_rules", {}))
    rest_rules["block_length_s"] = cfg.block_length_s
    rest_rules["rest_s"] = cfg.rest_s

    return CollectionProtocolPlan(
        protocol_id=pid,
        seed=int(seed),
        session_index=int(session_index),
        description=str(pdef.get("description", "")),
        prompts=tuple(tagged_prompts),
        rest_rules=rest_rules,
        step9d_reused=reused_9d,
        word_list_license=wb.license,
    )
