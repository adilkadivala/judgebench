import os

import pytest

os.environ["LLM_MODE"] = "fake"
os.environ.pop("ANTHROPIC_API_KEY", None)


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Fresh data dir, settings, DB, judge override and rate limiter for every test."""
    monkeypatch.setenv("LLM_MODE", "fake")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "var"))
    monkeypatch.setenv("ADMIN_KEY", "admin-test")
    monkeypatch.setenv("DEMO_KEY", "demo-test")
    from app import db
    from app.config import get_settings
    from app.guard import limiter
    from app.llm import set_judge

    get_settings.cache_clear()
    db.reset_connection()
    limiter.reset()
    set_judge(None)
    yield
    set_judge(None)
    db.reset_connection()
    get_settings.cache_clear()


class ScriptedJudge:
    """Mock judge: returns canned verdicts per schema and records every call."""

    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def structured(self, *, model, system, user, schema, purpose, meter=None):
        self.calls.append({"model": model, "schema": schema.__name__, "purpose": purpose, "user": user})
        r = self.responses[schema.__name__]
        r = r(user) if callable(r) else r
        return schema.model_validate(r)


@pytest.fixture
def scripted():
    from app.llm import set_judge

    def make(responses):
        j = ScriptedJudge(responses)
        set_judge(j)
        return j

    return make
