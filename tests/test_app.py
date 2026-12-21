import pytest

gr = pytest.importorskip("gradio")

import app.app as demo  # noqa: E402


def test_rate_limit_per_user_and_window(monkeypatch):
    demo._user_hits.clear()
    demo._all_hits.clear()
    for _ in range(demo.PER_USER_PER_HOUR):
        assert demo.allowed("a", now=0)
    assert not demo.allowed("a", now=10)
    assert demo.allowed("b", now=10)  # other users unaffected
    assert demo.allowed("a", now=3601)  # window slides
