from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from techradar.agent.nodes import _parse_json, should_iterate
from techradar.agent.state import AgentState


def base_state(**kwargs) -> AgentState:
    state: AgentState = {
        "query": "What are recent advances in grid stability?",
        "subquestions": [],
        "retrieved_chunks": [],
        "intermediate_findings": [],
        "gaps": [],
        "iteration": 0,
        "brief": None,
        "messages": [],
    }
    state.update(kwargs)
    return state


def test_should_iterate_with_gaps():
    state = base_state(gaps=["Missing regulatory context"], iteration=0)
    assert should_iterate(state) == "iterate"


def test_should_iterate_no_gaps():
    state = base_state(gaps=[], iteration=0)
    assert should_iterate(state) == "synthesize"


def test_should_iterate_max_reached():
    state = base_state(gaps=["some gap"], iteration=3)
    assert should_iterate(state) == "synthesize"


def test_parse_json_clean():
    result = _parse_json('[{"question": "q", "bucket": "research"}]')
    assert result == [{"question": "q", "bucket": "research"}]


def test_parse_json_with_fences():
    text = '```json\n[{"question": "q", "bucket": "research"}]\n```'
    result = _parse_json(text)
    assert result == [{"question": "q", "bucket": "research"}]


def test_parse_json_invalid_raises():
    import json
    with pytest.raises(json.JSONDecodeError):
        _parse_json("not json at all")
