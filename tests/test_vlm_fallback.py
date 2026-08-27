"""Regression tests for VlmFallbackStage."""

from __future__ import annotations

import sys
import types

from app.pipeline.base import PipelineContext
from app.pipeline.stages.vlm_fallback import VlmFallbackStage
from app.schemas.receipt import ReceiptDetection, ReceiptField, ReceiptTotals


def _context_with_missing_fields() -> PipelineContext:
    """Return a context that *will* trigger fallback (missing total, date, inv)."""
    ctx = PipelineContext(image_path="dummy.jpg")
    ctx.detections = [
        ReceiptDetection(
            class_name="MerchantName",
            class_id=3,
            confidence=0.9,
            bbox=[0, 0, 10, 10],
            text="Shop",
        ),
    ]
    ctx.total_value = ReceiptField()
    ctx.invoice_number = ReceiptField()
    ctx.date = ReceiptField()
    ctx.totals = ReceiptTotals(matches=None)
    return ctx


def _context_clean() -> PipelineContext:
    """Return a context that does *not* trigger fallback."""
    ctx = PipelineContext(image_path="dummy.jpg")
    ctx.detections = [
        ReceiptDetection(
            class_name="TotalValue",
            class_id=6,
            confidence=0.95,
            bbox=[0, 0, 10, 10],
            text="10.00",
        ),
        ReceiptDetection(
            class_name="InvoiceNumber",
            class_id=1,
            confidence=0.9,
            bbox=[0, 0, 10, 10],
            text="INV-1",
        ),
        ReceiptDetection(
            class_name="Date",
            class_id=0,
            confidence=0.9,
            bbox=[0, 0, 10, 10],
            text="2024-01-01",
        ),
    ]
    ctx.total_value = ReceiptField(value="10.00", confidence=0.95)
    ctx.invoice_number = ReceiptField(value="INV-1", confidence=0.9)
    ctx.date = ReceiptField(value="2024-01-01", confidence=0.9)
    ctx.totals = ReceiptTotals(matches=True)
    return ctx


# ── Test (a): default no-op records trigger reasons ──────────────────────


def test_default_noop_records_trigger_and_reasons():
    stage = VlmFallbackStage()
    ctx = _context_with_missing_fields()

    result = stage.process(ctx)

    assert result.metadata["vlm_fallback_triggered"] is True
    reasons = result.metadata["vlm_fallback_reasons"]
    assert "missing_total_value" in reasons
    assert "missing_invoice_number" in reasons
    assert "missing_date" in reasons
    assert "vlm_result" not in result.metadata
    assert "vlm_error" not in result.metadata
    assert any("VLM Fallback flagged" in w for w in result.warnings)


def test_default_noop_does_not_trigger_on_clean_context():
    stage = VlmFallbackStage()
    ctx = _context_clean()

    result = stage.process(ctx)

    assert result.metadata["vlm_fallback_triggered"] is False
    assert result.metadata["vlm_fallback_reasons"] == []
    assert "vlm_result" not in result.metadata
    assert "vlm_error" not in result.metadata


def test_disabled_stage_returns_untouched():
    stage = VlmFallbackStage(enabled=False)
    ctx = _context_with_missing_fields()
    result = stage.process(ctx)

    assert result is ctx
    assert "vlm_fallback_triggered" not in result.metadata


# ── Test (b): configured backend stub is called and records result ─────


def test_configured_backend_is_called_and_records_result():
    stub_name = "_test_vlm_stub"
    stub = types.ModuleType(stub_name)
    results_store: list = []
    stub.run = lambda ctx: results_store.append(ctx) or {"verified": True}
    sys.modules[stub_name] = stub
    try:
        stage = VlmFallbackStage(backend=stub_name)
        ctx = _context_with_missing_fields()

        result = stage.process(ctx)

        assert result.metadata["vlm_fallback_triggered"] is True
        assert result.metadata.get("vlm_result") == {"verified": True}
        assert "vlm_error" not in result.metadata
        assert len(results_store) == 1
        assert results_store[0] is ctx
    finally:
        del sys.modules[stub_name]


def test_configured_backend_module_with_colon_syntax():
    stub_name = "_test_vlm_stub2"
    stub = types.ModuleType(stub_name)
    stub.my_fn = lambda ctx: {"from": "my_fn"}
    sys.modules[stub_name] = stub
    try:
        stage = VlmFallbackStage(backend=f"{stub_name}:my_fn")
        ctx = _context_with_missing_fields()

        result = stage.process(ctx)

        assert result.metadata["vlm_fallback_triggered"] is True
        assert result.metadata.get("vlm_result") == {"from": "my_fn"}
    finally:
        del sys.modules[stub_name]


# ── Test (c): configured-but-missing backkend records error, no crash ───


def test_missing_backend_records_error_and_does_not_raise():
    stage = VlmFallbackStage(backend="this.module.does.not.exist")
    ctx = _context_with_missing_fields()

    result = stage.process(ctx)  # must not raise

    assert result.metadata["vlm_fallback_triggered"] is True
    assert result.metadata.get("vlm_error") is not None
    assert "No module named" in result.metadata["vlm_error"]
    assert any(
        "VLM Fallback backend 'this.module.does.not.exist' failed" in w
        for w in result.warnings
    )
    assert "vlm_result" not in result.metadata


def test_backend_not_callable_records_error():
    """A backend module without 'run' and without ':attr' raises TypeError → caught."""
    stub_name = "_test_vlm_stub_nofn"
    stub = types.ModuleType(stub_name)
    sys.modules[stub_name] = stub
    try:
        stage = VlmFallbackStage(backend=stub_name)
        ctx = _context_with_missing_fields()

        result = stage.process(ctx)

        assert "vlm_error" in result.metadata
        assert "not callable" in result.metadata["vlm_error"]
    finally:
        del sys.modules[stub_name]
