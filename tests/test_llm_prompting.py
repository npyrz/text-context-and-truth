from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from llm_prompting import cached_replies  # noqa: E402


def test_parallel_run_reuses_successes_after_failure(monkeypatch):
    client = SimpleNamespace(base_url="http://localhost/v1")
    options = {"model": "test", "temperature": 0}
    chats = [
        (str(index), [{"role": "user", "content": label}])
        for index, label in enumerate(("false", "true", "half-true"))
    ]
    calls = []
    fail_first = True

    def mock_reply(client, options, messages):
        label = messages[0]["content"]
        calls.append(label)
        if fail_first and label == "false":
            raise RuntimeError("temporary provider failure")
        return label

    monkeypatch.setattr("llm_prompting.request_reply", mock_reply)
    cache = sqlite3.connect(":memory:")
    try:
        cache.execute("CREATE TABLE replies (key TEXT PRIMARY KEY, reply TEXT NOT NULL)")
        with ThreadPoolExecutor(max_workers=3) as pool:
            with pytest.raises(RuntimeError, match="temporary provider failure"):
                list(cached_replies(cache, client, options, chats, "official", 0, "none", pool, 3))
            assert cache.execute("SELECT COUNT(*) FROM replies").fetchone()[0] == 2
            assert sorted(calls) == ["false", "half-true", "true"]

            fail_first = False
            calls.clear()
            assert list(cached_replies(cache, client, options, chats, "official", 0, "none", pool, 3)) == [
                "false", "true", "half-true",
            ]
            assert calls == ["false"]
    finally:
        cache.close()
