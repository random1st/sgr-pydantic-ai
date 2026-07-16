from pydantic_sgr.redaction import redact_text, redact_value


def test_common_credentials_are_redacted_from_nested_trace_values() -> None:
    token = "sk-" + "exampletoken" + "1234567890"
    value = {
        "authorization": f"Bearer {token}",
        "nested": [f"api_key={token}", "safe"],
    }

    redacted = redact_value(value)

    assert token not in str(redacted)
    assert redacted["authorization"] == "[REDACTED]"
    assert redacted["nested"] == ["api_key=[REDACTED]", "safe"]
    assert redact_text("password=hunter2") == "password=[REDACTED]"


def test_sensitive_mapping_keys_are_redacted_even_for_short_plain_values() -> None:
    redacted = redact_value(
        {
            "password": "hunter2",
            "access_token": "short",
            "lookup_key": "price:AX-17",
        }
    )

    assert redacted == {
        "password": "[REDACTED]",
        "access_token": "[REDACTED]",
        "lookup_key": "price:AX-17",
    }
    assert redact_text('{"password":"hunter2"}') == '{"password":"[REDACTED]"}'
