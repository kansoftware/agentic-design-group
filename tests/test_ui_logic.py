"""Тесты чистой логики UI (без Streamlit и сети)."""

import pytest

from agentic_design_group.core.state import OpenQuestion, ProjectState
from agentic_design_group.graph.builder import build_graph
from agentic_design_group.ui.logic import (
    CUSTOM_OPTION,
    Answer,
    apply_answers,
    can_start_round,
    collect_answer,
    describe_node,
    prepare_round_input,
    run_round,
)
from tests.test_graph import make_client, make_config, make_state, synthesis


def question(qid: str, options: list[str] | None = None) -> OpenQuestion:
    """Вопрос в ожидании ответа."""
    return OpenQuestion(
        id=qid, question=f"Вопрос {qid}?", options=options or [], asked_by="PM"
    )


def state_with_questions(**fields: object) -> ProjectState:
    """Состояние второго раунда с двумя вопросами."""
    return ProjectState(
        project_id="p1",
        title="Проект",
        clarification_round=1,
        open_questions=[question("Q-1"), question("Q-2", ["да", "нет"])],
        **fields,  # type: ignore[arg-type]
    )


class TestCollectAnswer:
    def test_skip_has_priority(self) -> None:
        q = question("Q-1", ["да", "нет"])
        answer = collect_answer(q, "да", "текст", True)
        assert answer == Answer("Q-1", "", True)

    def test_option_selected_ignores_typed_text(self) -> None:
        q = question("Q-1", ["да", "нет"])
        answer = collect_answer(q, "нет", "лишний текст", False)
        assert answer == Answer("Q-1", "нет", False)

    def test_custom_option_uses_text(self) -> None:
        q = question("Q-1", ["да", "нет"])
        answer = collect_answer(q, CUSTOM_OPTION, "  мой ответ ", False)
        assert answer == Answer("Q-1", "мой ответ", False)

    def test_custom_option_with_empty_text_is_empty(self) -> None:
        q = question("Q-1", ["да"])
        assert collect_answer(q, CUSTOM_OPTION, "  ", False).text == ""

    def test_question_without_options_uses_text(self) -> None:
        answer = collect_answer(question("Q-1"), None, "ответ", False)
        assert answer == Answer("Q-1", "ответ", False)

    def test_no_choice_with_options_is_empty(self) -> None:
        q = question("Q-1", ["да"])
        assert collect_answer(q, None, "текст", False).text == ""


class TestApplyAnswers:
    def test_answer_and_skip_and_unanswered(self) -> None:
        state = ProjectState(
            project_id="p",
            title="t",
            open_questions=[question("Q-1"), question("Q-2"), question("Q-3")],
        )
        result = apply_answers(
            state,
            [Answer("Q-1", "ответ", False), Answer("Q-2", "", True)],
        )
        by_id = {q.id: q for q in result.open_questions}
        assert by_id["Q-1"].status == "answered"
        assert by_id["Q-1"].user_answer == "ответ"
        assert by_id["Q-2"].status == "skipped"
        assert by_id["Q-2"].user_answer is None
        assert by_id["Q-3"].status == "waiting_user"

    def test_empty_answer_leaves_question_waiting(self) -> None:
        result = apply_answers(state_with_questions(), [Answer("Q-1", "   ", False)])
        assert result.open_questions[0].status == "waiting_user"

    def test_does_not_mutate_source(self) -> None:
        state = state_with_questions()
        apply_answers(state, [Answer("Q-1", "ответ", False)])
        assert state.open_questions[0].status == "waiting_user"
        assert state.open_questions[0].user_answer is None

    def test_already_answered_question_is_kept(self) -> None:
        state = state_with_questions()
        state.open_questions[0].status = "answered"
        state.open_questions[0].user_answer = "старый"
        result = apply_answers(state, [Answer("Q-1", "новый", False)])
        assert result.open_questions[0].user_answer == "старый"

    def test_unknown_question_id_is_ignored(self) -> None:
        result = apply_answers(state_with_questions(), [Answer("Q-9", "x", False)])
        assert all(q.status == "waiting_user" for q in result.open_questions)


class TestPrepareRoundInput:
    def test_comment_added_with_current_round(self) -> None:
        state = state_with_questions()
        result = prepare_round_input(state, "  новая идея ", [])
        assert [(u.round, u.text) for u in result.user_inputs] == [(1, "новая идея")]
        assert state.user_inputs == []

    def test_empty_comment_not_added(self) -> None:
        result = prepare_round_input(
            state_with_questions(), "  ", [Answer("Q-1", "да", False)]
        )
        assert result.user_inputs == []
        assert result.open_questions[0].status == "answered"


class TestCanStartRound:
    def test_first_round_requires_comment(self) -> None:
        state = ProjectState(project_id="p", title="t")
        assert not can_start_round(state, "  ", [])
        assert not can_start_round(state, "", [Answer("Q-1", "x", False)])
        assert can_start_round(state, "идея", [])

    def test_next_round_needs_comment_answer_or_skip(self) -> None:
        state = state_with_questions()
        assert not can_start_round(state, "", [])
        assert not can_start_round(state, "", [Answer("Q-1", " ", False)])
        assert can_start_round(state, "комментарий", [])
        assert can_start_round(state, "", [Answer("Q-1", "ответ", False)])
        assert can_start_round(state, "", [Answer("Q-1", "", True)])

    def test_last_error_blocks_new_input(self) -> None:
        """После ошибки раунда доступен только повтор, а не новый ввод."""
        state = state_with_questions(last_error="сбой")
        assert not can_start_round(state, "комментарий", [])
        assert not can_start_round(state, "", [Answer("Q-1", "ответ", False)])

    def test_completed_phase_blocks_round(self) -> None:
        state = state_with_questions(current_phase="completed")
        assert not can_start_round(state, "комментарий", [])


class TestDescribeNode:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("synthesize", "Синтез результатов (PM)"),
            ("analyze_architect", "Анализ: Архитектор"),
            ("critique_qa", "Критика: QA"),
            ("analyze_unknown", "Анализ: unknown"),
            ("something_else", "something_else"),
        ],
    )
    def test_labels(self, name: str, expected: str) -> None:
        assert describe_node(name) == expected


class TestRunRound:
    async def test_runs_round_and_reports_nodes(self) -> None:
        graph = build_graph(make_client(synth=synthesis()), make_config())
        nodes: list[str] = []

        result = await run_round(graph, make_state(), nodes.append)

        assert isinstance(result, ProjectState)
        assert result.clarification_round == 1
        assert result.knowledge_graph.business_goals.text == "Цели проекта"
        assert result.total_tokens_used > 0
        assert "start_round" in nodes
        assert "analyze_pm" in nodes
        assert "critique_ux" in nodes
        assert nodes[-1] == "synthesize"
        assert not any(n.startswith("__") for n in nodes)

    async def test_closes_client_in_finally(self) -> None:
        client = make_client()
        graph = build_graph(client, make_config())
        await run_round(graph, make_state(), client=client)
        assert client.aclose_calls == 1

    async def test_closes_client_when_round_raises(self) -> None:
        client = make_client()
        graph = build_graph(client, make_config())

        def boom(node: str) -> None:
            raise RuntimeError("сбой колбэка")

        with pytest.raises(RuntimeError, match="сбой колбэка"):
            await run_round(graph, make_state(), boom, client)
        assert client.aclose_calls == 1

    async def test_works_without_status_callback(self) -> None:
        graph = build_graph(make_client(), make_config())
        result = await run_round(graph, make_state())
        assert result.clarification_round == 1

    async def test_returns_last_error_when_synthesis_fails(self) -> None:
        graph = build_graph(
            make_client(synth=RuntimeError("сбой синтеза")), make_config()
        )
        result = await run_round(graph, make_state())
        assert result.clarification_round == 0
        assert result.last_error is not None
        assert "сбой синтеза" in result.last_error
