"""Agent guardrail tests with a scripted fake Ollama client (no model, no network)."""

from types import SimpleNamespace

from docops.agent import Agent
from docops.retrieval import Hit


class FakeRetriever:
    def __init__(self, relevance=7.0):
        self._relevance = relevance  # >0 means in-scope, <0 off-topic

    def search(self, query, k=5, **kw):
        return [
            Hit(
                0.9,
                "tutorial/cors.md",
                "CORS",
                "CORS > Use CORSMiddleware",
                "https://fastapi.tiangolo.com/tutorial/cors/#use-corsmiddleware",
                "Add CORSMiddleware.",
            ),
        ]

    def relevance(self, query, texts):
        return [self._relevance] * len(texts)


def tool_call(name, args):
    return SimpleNamespace(function=SimpleNamespace(name=name, arguments=args))


class FakeClient:
    """Returns scripted messages in order; records how often chat() was called."""

    def __init__(self, scripted):
        self.scripted = scripted
        self.calls = 0

    def chat(self, model, messages, tools, options):
        msg = self.scripted[min(self.calls, len(self.scripted) - 1)]
        self.calls += 1
        return SimpleNamespace(message=msg)


def msg(content="", tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls)


def test_forced_grounding_when_model_answers_without_searching():
    # Model answers immediately (no tool call) -> code must force search_docs,
    # then the model answers again, this time grounded with a [1] marker.
    client = FakeClient(
        [
            msg(content="CORS is easy, just allow everything."),  # premature answer
            msg(content="Use CORSMiddleware [1]."),  # after forced grounding
        ]
    )
    agent = Agent(FakeRetriever(), client=client)
    ans = agent.run("How do I enable CORS?")
    assert ans.searched_docs is True
    assert any(s.tool == "search_docs" for s in ans.trace)
    assert len(ans.citations) == 1
    assert ans.citations[0].url.endswith("#use-corsmiddleware")


def test_model_driven_tool_call_then_answer():
    client = FakeClient(
        [
            msg(tool_calls=[tool_call("search_docs", {"query": "cors"})]),
            msg(content="Use CORSMiddleware [1]."),
        ]
    )
    agent = Agent(FakeRetriever(), client=client)
    ans = agent.run("How do I enable CORS?")
    assert [s.tool for s in ans.trace] == ["search_docs"]
    assert ans.searched_docs is True
    assert len(ans.citations) == 1


def test_unwarranted_model_escalation_is_rejected():
    # In-scope question (relevance above the floor); the model tries to escalate
    # anyway. Code rejects it once and the model answers from the docs instead.
    client = FakeClient(
        [
            msg(tool_calls=[tool_call("search_docs", {"query": "cors"})]),
            msg(tool_calls=[tool_call("escalate_to_human", {"summary": "s", "reason": "unsure"})]),
            msg(content="Use CORSMiddleware [1]."),
        ]
    )
    agent = Agent(FakeRetriever(relevance=7.0), client=client)
    ans = agent.run("How do I enable CORS?")
    assert ans.escalated is False
    assert client.calls == 3  # search -> rejected escalation -> answer
    assert len(ans.citations) == 1


def test_off_topic_search_escalates_deterministically():
    # Model searches the docs but the best chunk scores below the relevance floor;
    # the agent must escalate itself, without the model calling escalate_to_human.
    client = FakeClient(
        [
            msg(tool_calls=[tool_call("search_docs", {"query": "kubernetes ingress"})]),
            msg(content="Use an nginx ingress controller."),  # would answer off-topic — must not run
        ]
    )
    agent = Agent(FakeRetriever(relevance=-6.0), client=client)
    ans = agent.run("Which Kubernetes ingress controller should I use?")
    assert ans.escalated is True
    assert client.calls == 1  # short-circuited before the model answered
    assert any(s.tool == "escalate_to_human" for s in ans.trace)


def test_in_scope_search_does_not_escalate():
    client = FakeClient(
        [
            msg(tool_calls=[tool_call("search_docs", {"query": "cors"})]),
            msg(content="Use CORSMiddleware [1]."),
        ]
    )
    ans = Agent(FakeRetriever(relevance=7.0), client=client).run("How do I enable CORS?")
    assert ans.escalated is False
    assert len(ans.citations) == 1


def test_step_cap_is_enforced():
    # Model never stops calling a tool; the loop must terminate at max_steps.
    client = FakeClient([msg(tool_calls=[tool_call("search_docs", {"query": "x"})])])
    agent = Agent(FakeRetriever(), client=client, max_steps=3)
    ans = agent.run("loop forever")
    assert client.calls == 3
    assert "step limit" in ans.text.lower()


def test_assistant_prefix_is_stripped():
    client = FakeClient(
        [
            msg(tool_calls=[tool_call("search_docs", {"query": "cors"})]),
            msg(content="assistant\nUse CORSMiddleware [1]."),
        ]
    )
    ans = Agent(FakeRetriever(), client=client).run("How do I enable CORS?")
    assert not ans.text.lower().startswith("assistant")
