"""PARSeq OCR backend with true logit-level digit-constrained autoregressive decoding."""

from __future__ import annotations

import math
import time
from typing import Any, Optional, Sequence

import numpy as np

from vision.ocr.base import (
    BibOCRBackend,
    clean_bib_digits,
    format_exception,
    get_cuda_peak_vram_mb,
    get_process_rss_mb,
    module_installed,
    reset_cuda_peak_vram,
)
from vision.types import (
    BackendStatus,
    ComputeDevice,
    OCRResult,
    normalize_compute_device,
    select_torch_device,
)

_SUPPORTED_VARIANTS = ("parseq_tiny", "parseq")


def build_digit_logit_mask(itos: Sequence[str], eos_id: int) -> np.ndarray:
    """Build a boolean vocabulary mask permitting ONLY ASCII digits ``'0'..'9'`` and ``eos_id``.

    Pure NumPy helper (no ``torch`` import required).
    """
    vocab_size = len(itos)
    mask = np.zeros(vocab_size, dtype=bool)
    for idx, token in enumerate(itos):
        if isinstance(token, str) and len(token) == 1 and "0" <= token <= "9":
            mask[idx] = True
    if 0 <= eos_id < vocab_size:
        mask[eos_id] = True
    return mask


def apply_digit_logit_mask(logits: Any, allowed_mask: Any) -> Any:
    """Set every disallowed vocabulary logit to ``-inf`` before softmax/argmax.

    Supports both ``np.ndarray`` and ``torch.Tensor`` without importing ``torch``
    at module import time.
    """
    if isinstance(logits, np.ndarray):
        mask_arr = np.asarray(allowed_mask, dtype=bool)
        if mask_arr.ndim != 1 or logits.shape[-1] != mask_arr.shape[0]:
            raise ValueError(
                f"Incompatible shapes: logits {logits.shape} vs mask {mask_arr.shape}"
            )
        float_dtype = logits.dtype if np.issubdtype(logits.dtype, np.floating) else np.float32
        masked = logits.astype(float_dtype, copy=True)
        masked[..., ~mask_arr] = -np.inf
        return masked

    if hasattr(logits, "masked_fill") and hasattr(logits, "shape"):
        import torch  # noqa: PLC0415

        if isinstance(allowed_mask, torch.Tensor):
            mask_t = allowed_mask.to(device=logits.device, dtype=torch.bool)
        else:
            mask_t = torch.as_tensor(allowed_mask, dtype=torch.bool, device=logits.device)
        if mask_t.ndim != 1 or logits.shape[-1] != mask_t.shape[0]:
            raise ValueError(
                f"Incompatible shapes: logits {tuple(logits.shape)} vs mask {tuple(mask_t.shape)}"
            )
        work = logits if logits.is_floating_point() else logits.float()
        return work.masked_fill(~mask_t, float("-inf"))

    raise TypeError(
        f"Unsupported logits type {type(logits).__name__}; expected np.ndarray or torch.Tensor."
    )


class PARSeqBackend(BibOCRBackend):
    """PARSeq / PARSeq-Tiny backend enforcing digit-only decoding via logit masking."""

    runtime = "pytorch"
    license = "Apache-2.0"

    def __init__(
        self,
        variant: str = "parseq_tiny",
        max_digits: int = 4,
        device: ComputeDevice = "auto",
    ) -> None:
        if variant not in _SUPPORTED_VARIANTS:
            raise ValueError(
                f"Unsupported PARSeq variant '{variant}'. Expected one of {_SUPPORTED_VARIANTS}."
            )
        self.variant = variant
        self.name = variant
        self.max_digits = max_digits
        self.requested_device: ComputeDevice = normalize_compute_device(device)
        self._model: Any = None
        self._core_model: Any = None
        self._transform: Any = None
        self._device: str = "cpu"
        self._itos: list[str] = []
        self._eos_id: int = 0
        self._bos_id: int = 0
        self._allowed_mask_np: Optional[np.ndarray] = None
        self._allowed_mask_t: Any = None
        self._status: Optional[BackendStatus] = None

    def is_available(self) -> tuple[bool, Optional[str]]:
        missing = [
            pkg
            for pkg in ("torch", "torchvision", "PIL", "timm", "pytorch_lightning", "einops")
            if not module_installed(pkg)
        ]
        if missing:
            return False, f"Missing required packages: {', '.join(missing)}."
        return True, None

    def load(self) -> BackendStatus:
        ok, reason = self.is_available()
        if not ok:
            self._status = BackendStatus(
                name=self.name,
                kind="ocr",
                status="unavailable",
                device="none",
                runtime=self.runtime,
                license=self.license,
                reason=reason,
            )
            return self._status

        rss_before = get_process_rss_mb()
        t0 = time.perf_counter()
        device = "cpu"
        try:
            import torch  # noqa: PLC0415
            from torchvision import transforms  # noqa: PLC0415

            device = select_torch_device(self.requested_device)
            self._device = device
            reset_cuda_peak_vram(device)

            model = torch.hub.load(
                "baudm/parseq",
                self.variant,
                pretrained=True,
                trust_repo=True,
            )
            model = model.eval().to(device)
            core = (
                model.model
                if hasattr(model, "model") and hasattr(model.model, "encode")
                else model
            )

            img_size = getattr(getattr(model, "hparams", None), "img_size", (32, 128))
            img_h, img_w = int(img_size[0]), int(img_size[1])
            self._transform = transforms.Compose(
                [
                    transforms.Resize((img_h, img_w), transforms.InterpolationMode.BICUBIC),
                    transforms.ToTensor(),
                    transforms.Normalize(0.5, 0.5),
                ]
            )

            tokenizer = getattr(model, "tokenizer", None) or getattr(core, "tokenizer")
            raw_itos = getattr(tokenizer, "itos", None)
            if raw_itos is None:
                raw_itos = tokenizer._itos
            self._itos = list(raw_itos)
            self._eos_id = int(tokenizer.eos_id)
            self._bos_id = int(getattr(tokenizer, "bos_id", self._eos_id))
            full_mask_np = build_digit_logit_mask(self._itos, self._eos_id)
            head = getattr(core, "head", None)
            n_head_cls = int(getattr(head, "out_features", len(self._itos)))
            self._allowed_mask_np = full_mask_np[:n_head_cls]
            self._allowed_mask_t = torch.as_tensor(
                self._allowed_mask_np, dtype=torch.bool, device=device
            )
            self._model = model
            self._core_model = core

            cold_start_ms = (time.perf_counter() - t0) * 1000.0
            rss_after = get_process_rss_mb()
            ram_delta = (
                max(0.0, rss_after - rss_before)
                if rss_before is not None and rss_after is not None
                else None
            )
            self._status = BackendStatus(
                name=self.name,
                kind="ocr",
                status="available",
                device=device,
                runtime=self.runtime,
                license=self.license,
                cold_start_ms=cold_start_ms,
                ram_delta_mb=ram_delta,
                vram_peak_mb=get_cuda_peak_vram_mb(device),
            )
        except Exception as exc:
            self._model = None
            self._core_model = None
            self._transform = None
            self._allowed_mask_t = None
            self._status = BackendStatus(
                name=self.name,
                kind="ocr",
                status="unavailable",
                device=device,
                runtime=self.runtime,
                license=self.license,
                reason=format_exception(exc),
                cold_start_ms=(time.perf_counter() - t0) * 1000.0,
            )
        return self._status

    def _constrained_step_logits(self, memory: Any, tgt_in: Any, step_idx: int) -> Any:
        """Compute vocabulary logits for ``step_idx`` using PARSeq's encoder-decoder."""
        core = self._core_model if self._core_model is not None else self._model
        if hasattr(core, "decode") and hasattr(core, "head") and hasattr(core, "pos_queries"):
            import torch  # noqa: PLC0415

            bs, seq_len = tgt_in.shape
            tgt_query = core.pos_queries[:, step_idx : step_idx + 1].expand(bs, -1, -1)
            tgt_mask = torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=tgt_in.device),
                diagonal=1,
            )
            tgt_query_mask = torch.zeros((1, seq_len), dtype=torch.float32, device=tgt_in.device)
            dec_out = core.decode(
                tgt_in,
                memory,
                tgt_mask=tgt_mask,
                tgt_query=tgt_query,
                tgt_query_mask=tgt_query_mask,
            )
            step_logits = core.head(dec_out)
            return step_logits[:, -1, :]

        logits = core.decode(tgt_in, memory)
        if hasattr(core, "head") and logits.shape[-1] != len(self._allowed_mask_np or self._itos):
            logits = core.head(logits)
        return logits[:, -1, :]

    def read(self, crop_bgr: np.ndarray) -> OCRResult:
        if self._model is None or self._transform is None or self._allowed_mask_t is None:
            raise RuntimeError(f"PARSeqBackend('{self.variant}') is not loaded. Call load() first.")
        if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.ndim < 2:
            return OCRResult(
                text="",
                raw_text="",
                confidence=0.0,
                latency_ms=0.0,
                char_confidences=None,
                metadata={"empty_crop": True},
            )

        import torch  # noqa: PLC0415
        from PIL import Image  # noqa: PLC0415

        if crop_bgr.ndim == 2:
            rgb = np.stack([crop_bgr, crop_bgr, crop_bgr], axis=-1)
        elif crop_bgr.shape[2] == 4:
            rgb = crop_bgr[:, :, :3][:, :, ::-1]
        else:
            rgb = crop_bgr[:, :, ::-1]
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        pil_img = Image.fromarray(rgb)

        core = self._core_model if self._core_model is not None else self._model
        t0 = time.perf_counter()
        with torch.inference_mode():
            x = self._transform(pil_img).unsqueeze(0).to(self._device)
            memory = core.encode(x)

            max_steps = self.max_digits + 1
            tgt_in = torch.full((1, 1), self._bos_id, dtype=torch.long, device=self._device)
            chars: list[str] = []
            char_confs: list[float] = []
            eos_stopped = False
            steps_run = 0

            pos_limit = (
                int(core.pos_queries.shape[1])
                if hasattr(core, "pos_queries")
                else max_steps
            )
            num_steps = min(max_steps, pos_limit)

            for step_idx in range(num_steps):
                steps_run += 1
                raw_step_logits = self._constrained_step_logits(memory, tgt_in, step_idx)
                n_cls = int(raw_step_logits.shape[-1])
                step_mask = (
                    self._allowed_mask_t[:n_cls]
                    if self._allowed_mask_t.shape[0] != n_cls
                    else self._allowed_mask_t
                )
                masked_logits = apply_digit_logit_mask(raw_step_logits, step_mask)
                probs = torch.softmax(masked_logits, dim=-1)
                pred_id = int(torch.argmax(probs[0]).item())
                pred_prob = float(probs[0, pred_id].item())

                if pred_id == self._eos_id:
                    eos_stopped = True
                    break

                token = self._itos[pred_id] if 0 <= pred_id < len(self._itos) else ""
                if token and len(token) == 1 and "0" <= token <= "9":
                    chars.append(token)
                    char_confs.append(pred_prob)

                next_tok = torch.full((1, 1), pred_id, dtype=torch.long, device=self._device)
                tgt_in = torch.cat([tgt_in, next_tok], dim=1)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        raw_text = "".join(chars)
        cleaned = clean_bib_digits(raw_text, max_digits=self.max_digits)

        if char_confs:
            log_sum = sum(math.log(max(c, 1e-12)) for c in char_confs)
            confidence = float(math.exp(log_sum / len(char_confs)))
        else:
            confidence = 0.0

        return OCRResult(
            text=cleaned,
            raw_text=raw_text,
            confidence=float(max(0.0, min(1.0, confidence))),
            latency_ms=latency_ms,
            char_confidences=char_confs if char_confs else None,
            metadata={
                "backend": self.name,
                "variant": self.variant,
                "device": self._device,
                "constrained_decoding": True,
                "eos_stopped": eos_stopped,
                "steps": steps_run,
            },
        )

    def close(self) -> None:
        self._model = None
        self._core_model = None
        self._transform = None
        self._allowed_mask_t = None
