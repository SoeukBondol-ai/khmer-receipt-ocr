"""Tests for NextSpell credential resolution in ``OcrEngine``.

The ``nextocr`` SDK only auto-reads ``NEXTOCR_USERNAME``/``NEXTOCR_SECRETKEY``,
while this project's ``.env`` uses ``NEXTSPELL_USERNAME``/``NEXTSPELL_SECRET_KEY``.
``OcrEngine`` must fall back to the project env vars when no credentials are
passed explicitly.
"""

import sys
import types

from app.services.ocr import OcrEngine


def test_ocrencgoe_picks_up_env_credentials(monkeypatch):
    monkeypatch.setenv("NEXTSPELL_USERNAME", "env-user")
    monkeypatch.setenv("NEXTSPELL_SECRET_KEY", "env-secret")
    engine = OcrEngine()
    assert engine.nextspell_username == "env-user"
    assert engine.nextspell_secret_key == "env-secret"


def test_explicit_credentials_take_precedence(monkeypatch):
    monkeypatch.setenv("NEXTSPELL_USERNAME", "env-user")
    monkeypatch.setenv("NEXTSPELL_SECRET_KEY", "env-secret")
    engine = OcrEngine(nextspell_username="arg-user", nextspell_secret_key="arg-secret")
    assert engine.nextspell_username == "arg-user"
    assert engine.nextspell_secret_key == "arg-secret"


def test_nextspell_client_none_without_credentials(monkeypatch):
    monkeypatch.delenv("NEXTSPELL_USERNAME", raising=False)
    monkeypatch.delenv("NEXTSPELL_SECRET_KEY", raising=False)
    engine = OcrEngine()
    assert engine._nextspell_client is None
    assert engine.nextspell_client is None


def test_nextspell_client_object_with_credentials(monkeypatch):
    fake = types.ModuleType("nextocr")

    class FakeNextOCRClient:
        def __init__(self, username=None, secretkey=None):
            self.username = username
            self.secretkey = secretkey

    setattr(fake, "NextOCRClient", FakeNextOCRClient)
    monkeypatch.setitem(sys.modules, "nextocr", fake)

    engine = OcrEngine(nextspell_username="user", nextspell_secret_key="secret")
    client = engine.nextspell_client
    assert client is not None
    assert client.username == "user"
    assert client.secretkey == "secret"
