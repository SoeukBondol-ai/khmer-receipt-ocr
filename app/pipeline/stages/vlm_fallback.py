from __future__ import annotations

from app.pipeline.base import PipelineContext, PipelineStage


class VlmFallbackStage(PipelineStage):

    def __init__(
        self,
        low_conf_threshold: float = 0.6,
        backend: str = "",
        enabled: bool = True,
    ) -> None:
        self.low_conf_threshold = low_conf_threshold
        self.backend = backend or ""
        self.enabled = enabled

    def process(self, context: PipelineContext) -> PipelineContext:
        if not self.enabled:
            return context

        needs_fallback, reasons = self._should_trigger_fallback(context)
        context.metadata["vlm_fallback_triggered"] = needs_fallback
        context.metadata["vlm_fallback_reasons"] = reasons

        if needs_fallback:
            context.warnings.append(
                f"VLM Fallback flagged for receipt (reasons: {', '.join(reasons)})"
            )
            if self.backend:
                self._invoke_backend(context)

        return context

    def _should_trigger_fallback(
        self, context: PipelineContext
    ) -> tuple[bool, list[str]]:
        reasons: list[str] = []

        # Condition 1: Mathematical total mismatch
        if context.totals.matches is False:
            reasons.append("total_mismatch")

        # Condition 2: Missing key fields
        if not context.total_value.value:
            reasons.append("missing_total_value")
        # Condition 3: Low confidence fields
        low_conf_fields = [
            d for d in context.detections if d.confidence < self.low_conf_threshold
        ]
        if low_conf_fields:
            reasons.append(f"low_conf_detections_count_{len(low_conf_fields)}")

        return len(reasons) > 0, reasons

    def _invoke_backend(self, context: PipelineContext) -> None:
        """Lazily import and invoke the configured backend, never raising.

        Heavy dependencies (torch/transformers, custom clients) are imported
        only here, at call time, so importing this module stays lightweight.
        """
        try:
            fn = self._resolve_callable(self.backend)
            result = fn(context)
            context.metadata["vlm_result"] = result
        except Exception as exc:  # noqa: BLE001 - the pipeline must not crash
            context.metadata["vlm_error"] = str(exc)
            context.warnings.append(
                f"VLM Fallback backend '{self.backend}' failed: {exc}"
            )

    @staticmethod
    def _resolve_callable(backend: str):
        import importlib

        if ":" in backend:
            module_path, attr_name = backend.rsplit(":", 1)
            module = importlib.import_module(module_path)
            fn = getattr(module, attr_name)
        else:
            module = importlib.import_module(backend)
            fn = getattr(module, "run", module)

        if not callable(fn):
            raise TypeError(f"VLM Fallback backend '{backend}' is not callable")

        return fn
