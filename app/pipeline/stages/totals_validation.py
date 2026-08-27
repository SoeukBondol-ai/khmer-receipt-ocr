"""Totals Cross-Validation Pipeline Stage."""

from __future__ import annotations

from app.pipeline.base import PipelineContext, PipelineStage
from app.schemas.receipt import ReceiptTotals
from app.services.amounts import DEFAULT_TOLERANCE, parse_amount, validate_totals


class TotalsValidationStage(PipelineStage):
    """Normalizes TotalValue amount and cross-checks against line items sum."""

    def __init__(self, tolerance: float = DEFAULT_TOLERANCE) -> None:
        self.tolerance = tolerance

    def process(self, context: PipelineContext) -> PipelineContext:
        parsed_total = parse_amount(context.total_value.value)
        total_amount = parsed_total.amount if parsed_total else None
        total_currency = parsed_total.currency if parsed_total else None

        matches, line_sum, warnings = validate_totals(
            total_amount,
            [item.line_total for item in context.line_items],
            tolerance=self.tolerance,
        )

        line_currencies = {
            item.currency for item in context.line_items if item.currency
        }
        if line_currencies:
            line_currency = next(iter(line_currencies))
            if total_currency and total_currency != line_currency:
                warnings.append(
                    f"currency mismatch: total in {total_currency}, "
                    f"line items in {line_currency}"
                )
            elif not total_currency and line_currency != "KHR":
                warnings.append(
                    f"total has no currency but line items are in {line_currency}"
                )

        context.totals = ReceiptTotals(
            currency=total_currency,
            total_value_raw=context.total_value.value,
            total_value=total_amount,
            sum_line_items=line_sum,
            matches=matches,
            tolerance=self.tolerance,
            warnings=warnings,
        )
        return context
