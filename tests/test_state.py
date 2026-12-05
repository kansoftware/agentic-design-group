from agentic_design_group.core.state import AgentOutput, ProjectState, replace_list


def test_project_state_initialization():
    state = ProjectState(project_id="test", title="Test Project")
    assert state.project_id == "test"
    assert state.title == "Test Project"
    assert state.clarification_round == 0

def test_replace_list_reducer():
    # Тест конкатенации
    left = [{"role": "PM"}]
    right = [{"role": "UX"}]
    result = replace_list(left, right)
    assert len(result) == 2
    assert result[1]["role"] == "UX"

    # Тест сброса через None
    result_reset = replace_list(left, None)
    assert result_reset == []

def test_agent_output_validation():
    data = {
        "role": "PM",
        "analysis": "Test",
        "proposed_knowledge_updates": {},
        "new_questions": [],
        "concerns": []
    }
    output = AgentOutput.model_validate(data)
    assert output.role == "PM"
