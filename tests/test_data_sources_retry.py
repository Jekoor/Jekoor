import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_sources as ds


class FakeResponse:
    def __init__(self, payload=None, error=None):
        self.payload = payload or {}
        self.error = error

    def raise_for_status(self):
        if self.error:
            raise self.error

    def json(self):
        return self.payload


def test_wikidata_retries_on_500(monkeypatch):
    calls = {"n": 0}

    def fake_get(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return FakeResponse(error=RuntimeError("500 Server Error"))
        return FakeResponse({
            "results": {"bindings": [{
                "item": {"value": "http://www.wikidata.org/entity/Q1"},
                "label": {"value": "Indonesia"},
                "p31": {"value": "http://www.wikidata.org/entity/Q30"},
                "p31Label": {"value": "negara"},
            }]}
        })

    monkeypatch.setattr(ds.requests, "get", fake_get)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    assert list(ds.iter_wikidata(limit=1)) == [
        "Indonesia adalah berjenis negara."
    ]
    assert calls["n"] == 2