"""Tracing-store tests: cost, aggregation, durability (no network, no model)."""

from docops.tracing import Trace, TraceStore, cost_usd


def test_cost_usd_known_and_unknown_models():
    # 1M in + 1M out at claude-opus-5-5 rates ($4 / $20 per 1M).
    assert cost_usd("claude-opus-5-5", 1_000_000, 1_000_000) == 24.0
    assert cost_usd("llama3.2", 1_000_000, 1_000_000) == 0.0  # local model, not priced


def test_store_aggregates_and_persists(tmp_path):
    path = tmp_path / "traces.jsonl"
    store = TraceStore(path, buffer=100)
    store.record(Trace(endpoint="ask", question="a", latency_s=1.0, cost_usd=0.01, refused=False))
    store.record(Trace(endpoint="ask", question="b", latency_s=3.0, cost_usd=0.03, refused=True))
    store.record(Trace(endpoint="agent", question="c", latency_s=2.0, escalated=True))

    m = store.metrics()
    assert m["requests"] == 3
    assert m["by_endpoint"] == {"ask": 2, "agent": 1}
    assert m["refusal_rate"] == 0.5  # 1 of 2 ask calls
    assert m["escalation_rate"] == 1.0
    assert m["total_cost_usd"] == 0.04
    assert m["latency_p50_s"] is not None
    assert m["recent"][0]["question"] == "c"  # newest first

    # Durable: a fresh store reads the tail back.
    assert TraceStore(path, buffer=100).metrics()["requests"] == 3


def test_errors_excluded_from_rates(tmp_path):
    store = TraceStore(tmp_path / "t.jsonl", buffer=100)
    store.record(Trace(endpoint="ask", question="ok", refused=False))
    store.record(Trace(endpoint="ask", question="boom", error="ConnectError: down"))
    m = store.metrics()
    assert m["requests"] == 2
    assert m["errors"] == 1
    assert m["refusal_rate"] == 0.0  # the errored call is not counted in the rate
