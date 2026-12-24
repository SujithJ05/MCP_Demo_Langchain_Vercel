from redaction import REDACTED, sanitize, scrub_obj


def test_known_token_formats():
    for secret in ["gsk_" + "a1B2c3D4e5F6g7H8i9J0k1L2", "sk-abcdef1234567890abcdef",
                   "Bearer abcdefghijklmnop12345", "AKIAABCDEFGHIJKLMNOP",
                   "eyJhbGciOiJIUzI1.eyJzdWIiOiIxMjM0NTY3.SflKxwRJSMeKKF2QT4"]:
        out = sanitize(f"here is {secret} ok")
        assert secret not in out and "ok" in out


def test_key_value_pairs():
    assert "hunter22" not in sanitize("password=hunter22&x=1")
    assert "hunter22" not in sanitize("{'password': 'hunter22', 'a': 2}")
    assert "abc123XYZ" not in sanitize("https://x.test/w?q=Paris&appid=abc123XYZ")
    assert "a': 2" in sanitize("{'password': 'hunter22', 'a': 2}")


def test_url_credentials():
    out = sanitize("postgresql://admin:s3cretpw@db.example.com:5432/hr")
    assert "s3cretpw" not in out and "admin" not in out and "db.example.com" in out


def test_pii():
    out = sanitize("mail jane.doe@example.com or call +1 415-555-0134, ssn 123-45-6789, card 4111 1111 1111 1111")
    for leaked in ["jane.doe", "415-555", "123-45-6789", "4111"]:
        assert leaked not in out


def test_ordinary_text_untouched():
    text = "What is 12 multiplied by 7? Weather in Paris on 2026-12-24 at 10:15"
    assert sanitize(text) == text


def test_env_secret_values(monkeypatch):
    monkeypatch.setenv("LOGS_API_KEY", "correct-horse-battery")
    assert "correct-horse" not in sanitize("connect failed using correct-horse-battery")


def test_scrub_obj_keys_but_not_usage_counts():
    obj = {"api_key": "zzz", "x-api-key": "k", "usage": {"total_tokens": 5, "input_tokens": 2},
           "nested": [{"Authorization": "Bearer abcdefghijkl"}], "author": "bob"}
    out = scrub_obj(obj)
    assert out["api_key"] == REDACTED and out["x-api-key"] == REDACTED
    assert out["nested"][0]["Authorization"] == REDACTED
    assert out["usage"] == {"total_tokens": 5, "input_tokens": 2}
    assert out["author"] == "bob"


def test_uuids_are_never_rewritten():
    """Regression: a UUID with a long digit run was once mangled as a card number,
    corrupting run_id in shipped logs (and making /logs/{run_id} lookups miss)."""
    import uuid
    from redaction import scrub_obj
    ids = [str(uuid.uuid4()) for _ in range(3000)] + ["12345678-1234-1234-1234-123456789012"]
    out = scrub_obj({"run_id": ids, "run": {"task_id": ids[0]}})
    assert out["run_id"] == ids and out["run"]["task_id"] == ids[0]


def test_client_supplied_ids_are_still_sanitized():
    from redaction import scrub_obj
    assert "jane@example.com" not in scrub_obj({"context_id": "ctx-jane@example.com"})["context_id"]


def test_card_numbers_need_a_valid_checksum():
    assert "4111" not in sanitize("card 4111 1111 1111 1111")          # valid test number
    assert sanitize("order 1234567890123456") == "order 1234567890123456"  # fails Luhn: not a card
