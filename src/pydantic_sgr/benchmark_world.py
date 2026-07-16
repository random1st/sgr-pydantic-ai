"""Deterministic offline tools used by the LM Studio comparison."""

from __future__ import annotations

import json
from decimal import ROUND_HALF_UP, Decimal
from typing import Annotated

from pydantic import BaseModel, Field, field_validator

from .models import ToolSpec


class LookupArgs(BaseModel):
    """Arguments shared by every benchmark arm."""

    key: str = Field(description="Exact opaque key to retrieve")


class CalculateTotalArgs(BaseModel):
    """Decimal-only invoice calculation."""

    quantity: Annotated[int, Field(gt=0, le=100)]
    unit_price: str | float = Field(description="Exact decimal value returned by lookup")
    tax_rate: str | float = Field(description="Exact decimal value returned by lookup, e.g. 0.23")

    @field_validator("unit_price", "tax_rate")
    @classmethod
    def validate_decimal_value(cls, value: str | float) -> str:
        try:
            parsed = Decimal(value)
        except Exception as exc:
            raise ValueError("must be a decimal string") from exc
        if not parsed.is_finite():
            raise ValueError("must be a finite decimal string")
        return str(value)


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, object]
    result: str


class TaskCase(BaseModel):
    id: str
    prompt: str
    expected_answer: str
    quantity: int
    price_key: str
    tax_key: str


FIXTURE: dict[str, str] = {
    "price:AX-17": "17.40",
    "tax:R-PT9": "0.23",
    "price:BZ-04": "8.35",
    "tax:R-NO2": "0.15",
    "price:CK-91": "31.20",
    "tax:R-ZE7": "0.075",
    # Distractors make guessing or taking the first value observably wrong.
    "price:AX-71": "71.40",
    "tax:R-PT6": "0.06",
}


TASKS = (
    TaskCase(
        id="invoice_alpha",
        prompt=(
            "Use tools only. Retrieve exact keys price:AX-17 and tax:R-PT9, then call "
            "calculate_total for quantity 3. Return exactly FINAL_EUR=<amount with two decimals>."
        ),
        expected_answer="FINAL_EUR=64.21",
        quantity=3,
        price_key="price:AX-17",
        tax_key="tax:R-PT9",
    ),
    TaskCase(
        id="invoice_beta",
        prompt=(
            "Use tools only. Retrieve exact keys price:BZ-04 and tax:R-NO2, then call "
            "calculate_total for quantity 7. Return exactly FINAL_EUR=<amount with two decimals>."
        ),
        expected_answer="FINAL_EUR=67.22",
        quantity=7,
        price_key="price:BZ-04",
        tax_key="tax:R-NO2",
    ),
    TaskCase(
        id="invoice_gamma",
        prompt=(
            "Use tools only. Retrieve exact keys price:CK-91 and tax:R-ZE7, then call "
            "calculate_total for quantity 2. Return exactly FINAL_EUR=<amount with two decimals>."
        ),
        expected_answer="FINAL_EUR=67.08",
        quantity=2,
        price_key="price:CK-91",
        tax_key="tax:R-ZE7",
    ),
)


class BenchmarkWorld:
    """In-memory fixture plus an append-only tool trace."""

    def __init__(self) -> None:
        self.calls: list[ToolCall] = []

    def lookup(self, args: LookupArgs) -> str:
        value = FIXTURE.get(args.key)
        result = (
            json.dumps({"key": args.key, "value": value}, separators=(",", ":"))
            if value is not None
            else json.dumps({"error": "NOT_FOUND", "key": args.key}, separators=(",", ":"))
        )
        self.calls.append(ToolCall(name="lookup", arguments=args.model_dump(mode="json"), result=result))
        return result

    def calculate_total(self, args: CalculateTotalArgs) -> str:
        unit_price = Decimal(args.unit_price)
        tax_rate = Decimal(args.tax_rate)
        total = (Decimal(args.quantity) * unit_price * (Decimal(1) + tax_rate)).quantize(
            Decimal("0.01"),
            rounding=ROUND_HALF_UP,
        )
        result = json.dumps({"currency": "EUR", "total": format(total, ".2f")}, separators=(",", ":"))
        self.calls.append(ToolCall(name="calculate_total", arguments=args.model_dump(mode="json"), result=result))
        return result

    def tool_specs(self) -> tuple[ToolSpec, ToolSpec]:
        return (
            ToolSpec(
                name="lookup",
                description="Return the opaque value stored under an exact key. Never guess a value.",
                input_model=LookupArgs,
                handler=self.lookup,
                trusted_output=True,
            ),
            ToolSpec(
                name="calculate_total",
                description="Calculate quantity * unit_price * (1 + tax_rate) using exact Decimal arithmetic.",
                input_model=CalculateTotalArgs,
                handler=self.calculate_total,
                trusted_output=True,
            ),
        )


class Score(BaseModel):
    passed: bool
    answer_match: bool
    required_tools_used: bool
    detail: str


def score(case: TaskCase, answer: str | None, calls: list[ToolCall]) -> Score:
    normalized = (answer or "").strip()
    answer_match = normalized == case.expected_answer
    expected_total = case.expected_answer.removeprefix("FINAL_EUR=")
    expected_result = json.dumps({"currency": "EUR", "total": expected_total}, separators=(",", ":"))

    def calculation_matches(call: ToolCall) -> bool:
        if call.name != "calculate_total" or call.result != expected_result:
            return False
        try:
            return (
                int(call.arguments.get("quantity", -1)) == case.quantity
                and Decimal(str(call.arguments.get("unit_price"))) == Decimal(FIXTURE[case.price_key])
                and Decimal(str(call.arguments.get("tax_rate"))) == Decimal(FIXTURE[case.tax_key])
            )
        except (ArithmeticError, TypeError, ValueError):
            return False

    expected_lookups = {
        key: json.dumps({"key": key, "value": FIXTURE[key]}, separators=(",", ":"))
        for key in (case.price_key, case.tax_key)
    }

    def evidence_precedes_calculation(calculation_index: int) -> bool:
        prior_calls = calls[:calculation_index]
        return all(
            any(
                call.name == "lookup" and call.arguments.get("key") == key and call.result == expected_lookup_result
                for call in prior_calls
            )
            for key, expected_lookup_result in expected_lookups.items()
        )

    required_tools_used = any(
        calculation_matches(call) and evidence_precedes_calculation(index) for index, call in enumerate(calls)
    )
    passed = answer_match and required_tools_used
    detail = "ok" if passed else f"answer={normalized!r}; tools={[call.name for call in calls]!r}"
    return Score(
        passed=passed,
        answer_match=answer_match,
        required_tools_used=required_tools_used,
        detail=detail,
    )
