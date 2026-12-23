import hashlib

import pytest

from backend import settings


def test_only_reviewed_manual_is_accepted(tmp_path, monkeypatch):
    manual = tmp_path / "manual.pdf"
    monkeypatch.setattr(settings, "MANUAL", manual)
    edition = hashlib.sha256(b"approved").hexdigest()
    with pytest.raises(RuntimeError, match="Place"):
        settings.prepare(edition)
    manual.write_bytes(b"other")
    with pytest.raises(RuntimeError, match="edition"):
        settings.prepare(edition)
    manual.write_bytes(b"approved")
    settings.prepare(edition)
