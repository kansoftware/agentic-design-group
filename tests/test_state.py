"""Тесты моделей состояния и LLM-схем."""

import json
from typing import Any

from agentic_design_group.core.schemas import AgentOutput, SynthesisOutput
from agentic_design_group.core.state import (
    AgentReport,
    ContentBlock,
    ProjectState,
    reset_or_extend,
)


def test_project_state_initialization() -> None:
    state = ProjectState(project_id="test", title="Test Project")
    assert state.project_id == "test"
    assert state.title == "Test Project"
    assert state.clarification_round == 0
    assert state.analysis_reports == []
    assert state.critique_reports == []
    assert state.user_inputs == []
    assert state.total_tokens_used == 0
    assert state.last_error is None
    assert state.ready_for_docgen is False


def test_removed_fields_are_gone() -> None:
    fields = ProjectState.model_fields
    for name in ("messages", "agent_outputs", "MAX_CLARIFICATION_ROUNDS"):
        assert name not in fields
    assert "TOKEN_BUDGET" not in fields


def test_reset_or_extend_concatenates() -> None:
    assert reset_or_extend([1], [2, 3]) == [1, 2, 3]


def test_reset_or_extend_none_resets() -> None:
    assert reset_or_extend([1, 2], None) == []


def test_reset_or_extend_does_not_mutate_left() -> None:
    left = [1]
    reset_or_extend(left, [2])
    assert left == [1]


def test_content_block_converts_dict_items_to_json_strings() -> None:
    block = ContentBlock(items=[{"название": "Вход"}, "строка"])  # type: ignore[list-item]
    assert block.items[1] == "строка"
    assert json.loads(block.items[0]) == {"название": "Вход"}
    # ensure_ascii=False: кириллица не экранируется
    assert "Вход" in block.items[0]


def test_agent_report_defaults() -> None:
    report = AgentReport(role="PM", phase="analysis")
    assert report.output is None
    assert report.error is None
    assert report.tokens == 0


def test_legacy_snapshot_loads() -> None:
    legacy: dict[str, Any] = {
        "project_id": "p1",
        "title": "Старый проект",
        "version": "0.1.0",
        "current_phase": "drafting",
        "clarification_round": 2,
        "MAX_CLARIFICATION_ROUNDS": 5,
        "TOKEN_BUDGET": 500000,
        "messages": [{"type": "human", "content": "привет"}],
        "agent_outputs": [{"role": "PM"}],
        "knowledge_graph": {
            "user_stories": {
                "text": "истории",
                "items": [{"as": "user", "want": "войти"}, "просто строка"],
                "status": "draft",
                "last_edited_by": "PM",
                "version": 3,
            }
        },
        "open_questions": [
            {
                "id": "Q-1",
                "question": "Кто пользователь?",
                "options": [],
                "asked_by": "PM",
                "status": "waiting_user",
                "user_answer": None,
            }
        ],
        "decision_log": [],
        "total_tokens_used": 1234,
        "generated_docs": {"a.md": "# A"},
    }
    state = ProjectState.model_validate_json(json.dumps(legacy))
    assert state.current_phase == "drafting"
    assert state.clarification_round == 2
    assert state.total_tokens_used == 1234
    assert state.generated_docs == {"a.md": "# A"}
    items = state.knowledge_graph.user_stories.items
    assert json.loads(items[0]) == {"as": "user", "want": "войти"}
    assert items[1] == "просто строка"
    assert state.knowledge_graph.user_stories.version == 3
    assert not hasattr(state, "messages")


def test_agent_output_validation() -> None:
    output = AgentOutput.model_validate(
        {
            "analysis": "Test",
            "knowledge_updates": {},
            "new_questions": [],
            "concerns": [],
        }
    )
    assert output.analysis == "Test"
    assert output.knowledge_updates.user_stories is None
    assert not hasattr(output, "role")


def _free_form_dicts(node: Any, path: str = "$") -> list[str]:
    """Рекурсивно ищет additionalProperties с непустой схемой (dict[str, X])."""
    found: list[str] = []
    if isinstance(node, dict):
        extra = node.get("additionalProperties")
        if isinstance(extra, dict) and extra:
            found.append(f"{path}.additionalProperties")
        if extra is True:
            found.append(f"{path}.additionalProperties")
        for key, value in node.items():
            found.extend(_free_form_dicts(value, f"{path}.{key}"))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            found.extend(_free_form_dicts(value, f"{path}[{index}]"))
    return found


def test_llm_schemas_have_no_free_form_dicts() -> None:
    for schema in (AgentOutput, SynthesisOutput):
        assert _free_form_dicts(schema.model_json_schema()) == []


def test_free_form_detector_catches_dict_schema() -> None:
    from pydantic import BaseModel

    class Bad(BaseModel):
        data: dict[str, str]

    assert _free_form_dicts(Bad.model_json_schema())
