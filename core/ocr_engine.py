"""Visual Stream B OCR Engine: clean black-on-white bitmap rendering + lazy TrOCR / VLM adapters.

Zero PyTorch or Transformers imports at startup. Honestly reports ``LOCAL_ONLY`` /
``TROCR_NOT_DOWNLOADED`` when neither cached TrOCR weights nor a VLM API key is configured.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np


def render_clean_word_bitmap(
    strokes: Sequence[Sequence[Sequence[float]]],
    *,
    target_height: int = 64,
    pad: int = 12,
    thickness: int = 3,
) -> np.ndarray:
    """Render strokes (incl. i/j dots & t bars) to aspect-padded B&W uint8 grayscale (zero UI)."""
    pts_list: list[np.ndarray] = []
    for st in strokes or []:
        pts = [(float(p[0]), float(p[1])) for p in st if len(p) >= 2 and math.isfinite(float(p[0])) and math.isfinite(float(p[1]))]
        if pts:
            pts_list.append(np.asarray(pts, dtype=np.float64))
    if not pts_list:
        return np.full((target_height, target_height), 255, dtype=np.uint8)

    all_pts = np.vstack(pts_list)
    lo = all_pts.min(axis=0)
    hi = all_pts.max(axis=0)
    bw = max(1.0, float(hi[0] - lo[0]))
    bh = max(1.0, float(hi[1] - lo[1]))

    inner_h = max(16, int(target_height) - 2 * int(pad))
    scale = inner_h / bh
    inner_w = max(16, min(1024, int(math.ceil(bw * scale))))
    out_w = inner_w + 2 * int(pad)
    out_h = int(target_height)

    img = np.full((out_h, out_w), 255, dtype=np.uint8)
    r = max(1, int(thickness) // 2)

    def _stamp_disk(cx: int, cy: int) -> None:
        y0, y1 = max(0, cy - r), min(out_h, cy + r + 1)
        x0, x1 = max(0, cx - r), min(out_w, cx + r + 1)
        if y0 < y1 and x0 < x1:
            yy, xx = np.ogrid[y0:y1, x0:x1]
            mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r + 1
            img[y0:y1, x0:x1][mask] = 0

    for arr in pts_list:
        mapped = np.column_stack((
            (arr[:, 0] - lo[0]) * scale + pad,
            (arr[:, 1] - lo[1]) * scale + pad,
        ))
        if len(mapped) == 1:
            _stamp_disk(int(round(mapped[0, 0])), int(round(mapped[0, 1])))
            continue
        for i in range(len(mapped) - 1):
            x0, y0 = mapped[i]
            x1, y1 = mapped[i + 1]
            steps = max(2, int(math.ceil(math.hypot(x1 - x0, y1 - y0))))
            for k in range(steps + 1):
                t = k / steps
                _stamp_disk(int(round(x0 + (x1 - x0) * t)), int(round(y0 + (y1 - y0) * t)))
    return img


class OCREngine:
    """Lazy dual-backend visual OCR adapter (B1: offline TrOCR-small, B2: optional few-shot VLM)."""

    def __init__(
        self,
        *,
        trocr_model_id: str = "microsoft/trocr-small-handwritten",
        enable_trocr: bool = False,
        vlm_provider: Callable[[np.ndarray, Sequence[dict[str, Any]]], list[dict[str, Any]]] | None = None,
        vlm_api_key: str | None = None,
    ) -> None:
        self.trocr_model_id = trocr_model_id
        self.enable_trocr = bool(enable_trocr)
        self.vlm_provider = vlm_provider
        self.vlm_api_key = vlm_api_key
        self._trocr_loaded = False
        self._trocr_error: str | None = None
        self._processor: Any = None
        self._model: Any = None

    def _try_load_trocr(self) -> bool:
        if not self.enable_trocr:
            self._trocr_error = "TrOCR weights not downloaded; using local kinematic/shape recognizer"
            return False
        if self._trocr_loaded:
            return self._model is not None and self._processor is not None
        self._trocr_loaded = True
        try:
            # Strict local-files-only lazy load so app never hangs downloading weights.
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel  # type: ignore

            self._processor = TrOCRProcessor.from_pretrained(self.trocr_model_id, local_files_only=True)
            self._model = VisionEncoderDecoderModel.from_pretrained(self.trocr_model_id, local_files_only=True)
            self._model.eval()
            return True
        except Exception as exc:
            self._trocr_error = f"TROCR_NOT_DOWNLOADED: {exc}"
            self._processor = None
            self._model = None
            return False

    def status(self) -> dict[str, str]:
        if self.vlm_provider is not None and self.vlm_api_key:
            return {"status": "READY", "backend": "few_shot_vlm", "trocr_status": "OPTIONAL_BYPASSED"}
        if self.enable_trocr and self._model is not None:
            return {"status": "READY", "backend": "trocr_small", "trocr_status": "READY"}
        return {
            "status": "LOCAL_ONLY",
            "backend": "none",
            "trocr_status": "TROCR_NOT_DOWNLOADED",
            "reason": self._trocr_error or "TrOCR weights not downloaded; using local kinematic/shape recognizer",
        }

    def recognize(
        self,
        strokes: Sequence[Sequence[Sequence[float]]],
        *,
        few_shot_examples: Sequence[dict[str, Any]] | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        bitmap = render_clean_word_bitmap(strokes)

        # Backend B2: optional online few-shot VLM (only when explicit API key + provider configured).
        if self.vlm_provider is not None and self.vlm_api_key:
            try:
                raw_cands = list(self.vlm_provider(bitmap, list(few_shot_examples or [])[:5]))[:top_k]
                cands = [
                    {"text": str(c.get("text") or "").strip(), "confidence": max(0.0, min(1.0, float(c.get("confidence", 0.5))))}
                    for c in raw_cands
                    if str(c.get("text") or "").strip()
                ]
                return {"status": "READY", "backend": "few_shot_vlm", "reason": "OK", "candidates": cands}
            except Exception as exc:
                return {"status": "LOCAL_ONLY", "backend": "few_shot_vlm", "reason": f"VLM error: {exc}", "candidates": []}

        # Backend B1: lazy offline TrOCR-small (Top-5 beam candidates).
        if self._try_load_trocr():
            try:
                from PIL import Image
                import torch

                rgb = np.stack([bitmap, bitmap, bitmap], axis=-1)
                pil_img = Image.fromarray(rgb)
                pixel_values = self._processor(images=pil_img, return_tensors="pt").pixel_values
                with torch.no_grad():
                    out = self._model.generate(
                        pixel_values,
                        num_beams=top_k,
                        num_return_sequences=top_k,
                        output_scores=True,
                        return_dict_in_generate=True,
                    )
                texts = self._processor.batch_decode(out.sequences, skip_special_tokens=True)
                seq_scores = getattr(out, "sequences_scores", None)
                if seq_scores is not None:
                    scores = [float(s) for s in seq_scores.tolist()]
                    mx = max(scores)
                    exps = [math.exp(max(-40.0, s - mx)) for s in scores]
                    denom = max(sum(exps), 1e-12)
                    confs = [e / denom for e in exps]
                else:
                    confs = [max(0.1, 1.0 - 0.15 * idx) for idx in range(len(texts))]
                cands = [
                    {"text": t.strip(), "confidence": round(c, 4)}
                    for t, c in zip(texts, confs)
                    if t and t.strip()
                ]
                return {"status": "READY", "backend": "trocr_small", "reason": "OK", "candidates": cands}
            except Exception as exc:
                return {"status": "LOCAL_ONLY", "backend": "trocr_small", "reason": f"TrOCR inference failed: {exc}", "candidates": []}

        return {
            "status": "LOCAL_ONLY",
            "backend": "none",
            "reason": self._trocr_error or "TrOCR weights not downloaded; using local kinematic/shape recognizer",
            "candidates": [],
        }
