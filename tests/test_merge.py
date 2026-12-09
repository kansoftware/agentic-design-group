"""Тесты чистых функций слияния результатов синтеза."""

import itertools
from datetime import UTC, datetime
from typing import Callable

from agentic_design_group.core.merge import (
    append_decisions,
    apply_knowledge_updates,
    merge_questions,
)
from agentic_design_group.core.schemas import (
    BlockDraft,
    DecisionDraft,
    KnowledgeGraphUpdate,
    QuestionDraft,
)
from agentic_design_group.core.state import (
    ContentBlock,
    KnowledgeGraph,
    OpenQuestion,
)


def make_id_factory() -> Callable[[], str]:
    counter = itertools.count(1)
    return lambda: f"id{next(counter)}"


class TestApplyKnowledgeUpdates:
    def test_replaces_only_non_none_blocks(self) -> None:
        kg = KnowledgeGraph(
            business_goals=ContentBlock(text="цели", version=2, status="confirmed")
        )
        update = KnowledgeGraphUpdate(
            user_stories=BlockDraft(text="истории", items=["a", "b"])
        )
        result = apply_knowledge_updates(kg, update, "PM")
        assert result.user_stories.text == "истории"
        assert result.user_stories.items == ["a", "b"]
        assert result.business_goals == kg.business_goals
        assert result.business_goals.version == 2
        assert result.business_goals.status == "confirmed"

    def test_increments_version_and_sets_metadata(self) -> None:
        kg = KnowledgeGraph(technical_stack=ContentBlock(text="old", version=4))
        update = KnowledgeGraphUpdate(technical_stack=BlockDraft(text="new", items=[]))
        result = apply_knowledge_updates(kg, update, "ARCHITECT")
        block = result.technical_stack
        assert block.version == 5
        assert block.last_edited_by == "ARCHITECT"
        assert block.status == "discussed"
        assert block.text == "new"

    def test_does_not_mutate_input(self) -> None:
        kg = KnowledgeGraph()
        snapshot = kg.model_copy(deep=True)
        update = KnowledgeGraphUpdate(
            security_requirements=BlockDraft(text="x", items=["y"])
        )
        result = apply_knowledge_updates(kg, update, "QA")
        assert kg == snapshot
        assert result is not kg

    def test_empty_update_returns_equal_graph(self) -> None:
        kg = KnowledgeGraph()
        result = apply_knowledge_updates(kg, KnowledgeGraphUpdate(), "UX")
        assert result == kg


class TestMergeQuestions:
    def test_unique_ids_with_prefix(self) -> None:
        drafts = [
            QuestionDraft(question="Первый?", options=["да", "нет"]),
            QuestionDraft(question="Второй?", options=[]),
        ]
        result = merge_questions([], drafts, "PM", make_id_factory())
        assert [q.id for q in result] == ["Q-id1", "Q-id2"]
        assert result[0].options == ["да", "нет"]
        assert all(q.asked_by == "PM" for q in result)
        assert all(q.status == "waiting_user" for q in result)

    def test_keeps_existing_questions(self) -> None:
        existing = [
            OpenQuestion(
                id="Q-old",
                question="Старый?",
                asked_by="UX",
                status="answered",
                user_answer="да",
            )
        ]
        result = merge_questions(
            existing,
            [QuestionDraft(question="Новый?", options=[])],
            "PM",
            make_id_factory(),
        )
        assert result[0] == existing[0]
        assert len(result) == 2

    def test_skips_duplicate_of_waiting_question(self) -> None:
        existing = [OpenQuestion(id="Q-1", question="Кто пользователь?", asked_by="PM")]
        drafts = [QuestionDraft(question="  кто ПОЛЬЗОВАТЕЛЬ?  ", options=[])]
        result = merge_questions(existing, drafts, "UX", make_id_factory())
        assert result == existing

    def test_answered_question_may_be_asked_again(self) -> None:
        existing = [
            OpenQuestion(id="Q-1", question="Бюджет?", asked_by="PM", status="answered")
        ]
        drafts = [QuestionDraft(question="Бюджет?", options=[])]
        result = merge_questions(existing, drafts, "PM", make_id_factory())
        assert len(result) == 2

    def test_dedupes_among_drafts(self) -> None:
        drafts = [
            QuestionDraft(question="Платформа?", options=[]),
            QuestionDraft(question="платформа? ", options=["web"]),
        ]
        result = merge_questions([], drafts, "ARCHITECT", make_id_factory())
        assert len(result) == 1
        assert result[0].id == "Q-id1"

    def test_does_not_mutate_input_list(self) -> None:
        existing: list[OpenQuestion] = []
        merge_questions(
            existing,
            [QuestionDraft(question="?", options=[])],
            "QA",
            make_id_factory(),
        )
        assert existing == []


class TestAppendDecisions:
    def test_appends_with_iso_utc_timestamp(self) -> None:
        now = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
        drafts = [
            DecisionDraft(
                decision="Использовать PostgreSQL",
                reason="Нужен pgvector",
                agreed_by=["ARCHITECT", "PM"],
                dissented_by=["QA"],
            )
        ]
        result = append_decisions([], drafts, now)
        assert len(result) == 1
        entry = result[0]
        assert entry.timestamp == "2026-01-02T03:04:05+00:00"
        assert entry.decision == "Использовать PostgreSQL"
        assert entry.agreed_by == ["ARCHITECT", "PM"]
        assert entry.dissented_by == ["QA"]

    def test_converts_naive_datetime_to_utc_iso(self) -> None:
        now = datetime(2026, 1, 2, 3, 4, 5)
        drafts = [
            DecisionDraft(decision="d", reason="r", agreed_by=["PM"], dissented_by=[])
        ]
        entry = append_decisions([], drafts, now)[0]
        assert entry.timestamp.endswith("+00:00")

    def test_keeps_existing_log(self) -> None:
        now = datetime(2026, 1, 2, tzinfo=UTC)
        first = append_decisions(
            [],
            [DecisionDraft(decision="a", reason="r", agreed_by=[], dissented_by=[])],
            now,
        )
        second = append_decisions(
            first,
            [DecisionDraft(decision="b", reason="r", agreed_by=[], dissented_by=[])],
            now,
        )
        assert [e.decision for e in second] == ["a", "b"]
        assert len(first) == 1
