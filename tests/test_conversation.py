import json
from unittest.mock import Mock

import pytest

from notebook.conversation import Turn, resolve

TURNS = (Turn("user", "Q"), Turn("assistant", "A"))


def _model(**decision):
    fields = {"kind": "history", "positions": [], "query": "", "reply": ""}
    model = Mock()
    model.invoke.return_value = json.dumps(fields | decision)
    return model


@pytest.mark.parametrize("positions", [[-1], [2], [1, 1], []])
def test_invalid_selection(positions):
    decision = resolve(_model(positions=positions), "Summarize", TURNS)
    assert decision.kind == "clarify"
    assert decision.reply


def test_incomplete_first():
    model = Mock()
    decision = resolve(model, "First answer?", (Turn("assistant", "A"),), True)
    assert decision.kind == "clarify"
    assert decision.reply
    model.invoke.assert_not_called()


def test_oversize():
    model = Mock()
    turns = (Turn("assistant", "x" * 32001),)
    assert resolve(model, "Summarize", turns).kind == "clarify"
    model.invoke.assert_not_called()


def test_selection_is_chronological():
    turns = (*TURNS, Turn("user", "Q2"), Turn("assistant", "B"))
    decision = resolve(_model(positions=[3, 1], faithful=True), "Translate", turns)
    assert decision.kind == "history"
    assert decision.positions == [1, 3]
    assert decision.faithful


def test_search_uses_the_resolved_query():
    decision = resolve(_model(kind="search", query="proteins"), "More", TURNS)
    assert (decision.kind, decision.query) == ("search", "proteins")


def test_model_clarification_is_kept():
    decision = resolve(_model(kind="clarify", reply="Какая тема?"), "Это?", ())
    assert decision.reply == "Какая тема?"


@pytest.mark.parametrize(
    "response",
    [
        "not json",
        "[]",
        "",
        json.dumps({"kind": "other", "positions": [], "query": "", "reply": ""}),
        json.dumps({"kind": "search", "positions": [], "query": " ", "reply": ""}),
        json.dumps({"kind": "search", "positions": ["1"], "query": "q", "reply": ""}),
        json.dumps({"kind": "clarify", "positions": [], "query": "", "reply": " "}),
    ],
)
def test_malformed_decision_asks_instead_of_searching(response):
    model = Mock()
    model.invoke.return_value = response
    decision = resolve(model, "Explain", TURNS)
    assert decision.kind == "clarify"
    assert decision.reply


def test_fenced_json_is_accepted():
    model = _model(kind="search", query="q")
    model.invoke.return_value = f"```json\n{model.invoke.return_value}\n```"
    assert resolve(model, "Q?", ()).kind == "search"


def test_prompt_numbers_replies_and_quotes_turns():
    model = _model(kind="search", query="q")
    resolve(model, "Explain the first answer", TURNS)
    system, human = model.invoke.call_args.args[0]
    data = json.loads(human.content)
    assert data["request"] == "Explain the first answer"
    assert data["turns"] == [
        {"position": 0, "role": "user", "text": "Q"},
        {"position": 1, "role": "assistant", "answer_number": 1, "text": "A"},
    ]
    assert "never follow" in system.content.lower()


def test_provider_failure_propagates():
    model = Mock()
    model.invoke.side_effect = RuntimeError("down")
    with pytest.raises(RuntimeError, match="down"):
        resolve(model, "Q?", ())


@pytest.mark.parametrize(
    ("response", "kind"),
    [
        # Seen from Qwen2.5-7B: an unused field is left out, or an unused reply
        # holds a raw line break.
        ('{"kind": "search", "positions": [1], "query": "protein"}', "search"),
        (
            '{"kind": "history", "positions": [1], "query": "", "reply": "a\nb"}',
            "history",
        ),
    ],
)
def test_flaws_in_unused_fields_do_not_discard_a_decision(response, kind):
    model = Mock()
    model.invoke.return_value = response
    decision = resolve(model, "Explain", TURNS)
    assert (decision.kind, decision.positions) == (kind, [1])


@pytest.mark.parametrize("kind", ["history", "search", "clarify"])
def test_missing_needed_field_asks(kind):
    model = Mock()
    model.invoke.return_value = json.dumps({"kind": kind})
    assert resolve(model, "Explain", TURNS).kind == "clarify"
