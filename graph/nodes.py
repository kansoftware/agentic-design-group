import json
from langchain_core.messages import SystemMessage, HumanMessage
from core.state import ProjectState, AgentOutput, AgentRole
from agents.prompts import AGENT_PROMPTS
from agents.llm import get_llm
from langgraph.types import Send

# --- Вспомогательные функции ---

def fan_out_router(state: ProjectState) -> list[Send]:
    """
    Маршрутизатор для параллельного запуска агентов (Fan-Out).
    """
    return [
        Send("pm_node", state),
        Send("arch_node", state),
        Send("ux_node", state),
        Send("qa_node", state),
    ]

# --- Узлы графа ---

async def input_node(state: ProjectState) -> dict:
    """
    Узел обработки ввода пользователя.
    """
    # В MVP просто передаем состояние дальше
    return {"current_phase": "clarification"}

async def fan_out_node(state: ProjectState) -> dict:
    """
    Узел-диспетчер перед параллельным запуском. Сбрасывает буфер вывода агентов.
    """
    return {
        "agent_outputs": [],
        "clarification_round": state.clarification_round + 1,
    }

def make_agent_node(role: AgentRole):
    """
    Фабрика для создания узлов агентов.
    """
    async def agent_node(state: ProjectState) -> dict:
        # Используем модель Pro для PM, Flash для остальных
        llm = get_llm(is_pm=(role == "PM"))
        
        # Получаем контекст других агентов в текущем раунде
        other_outputs = [o for o in state.agent_outputs if o.role != role]
        other_context = json.dumps(
            [o.model_dump() for o in other_outputs], 
            ensure_ascii=False, 
            indent=2
        ) if other_outputs else "Первый агент в этом раунде."
        
        # Формируем системный промпт
        system_prompt = AGENT_PROMPTS[role].format(
            state_json=state.model_dump_json(indent=2),
            other_agents_context=other_context
        )
        
        # Вызов LLM
        response = await llm.ainvoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content="Проанализируй текущее состояние и предоставь AgentOutput в формате JSON.")
        ])
        
        # Извлечение JSON из ответа
        raw_content = response.content
        if "```json" in raw_content:
            raw_content = raw_content.split("```json")[1].split("```")[0]
            
        try:
            output = AgentOutput.model_validate_json(raw_content.strip())
            output.role = role # Гарантируем корректность роли
        except Exception as e:
            print(f"Ошибка валидации вывода агента {role}: {e}")
            # Возвращаем пустой объект в случае ошибки парсинга для MVP
            output = AgentOutput(
                role=role, 
                analysis=f"Ошибка парсинга: {e}", 
                proposed_knowledge_updates={}, 
                new_questions=[], 
                concerns=[f"Ошибка парсинга JSON: {e}"]
            )
            
        return {
            "agent_outputs": [output], # В LangGraph списки объединяются через reducer (add)
            "messages": [response]
        }
    
    agent_node.__name__ = f"{role.lower()}_node"
    return agent_node

# Инстанцирование узлов агентов
pm_node = make_agent_node("PM")
arch_node = make_agent_node("ARCHITECT")
ux_node = make_agent_node("UX")
qa_node = make_agent_node("QA")

async def synthesize_node(state: ProjectState) -> dict:
    """
    Узел синтеза, где PM объединяет мнения всех агентов.
    """
    llm = get_llm(is_pm=True)
    
    synthesis_prompt = f"""
    Ты — Product Manager, финальный арбитр раунда обсуждения #{state.clarification_round}.
    
    Мнения всех агентов:
    {json.dumps([o.model_dump() for o in state.agent_outputs], ensure_ascii=False, indent=2)}
    
    Текущий граф знаний (knowledge_graph):
    {state.knowledge_graph.model_dump_json(indent=2)}
    
    ЗАДАЧА:
    1. Объедини предложенные обновления knowledge_graph.
    2. Добавь новые открытые вопросы (open_questions).
    3. Зафиксируй принятые решения в decision_log.
    
    Ответь ТОЛЬКО валидным JSON с ключами: knowledge_graph, open_questions, decision_log.
    """
    
    response = await llm.ainvoke([HumanMessage(content=synthesis_prompt)])
    
    raw_content = response.content
    if "```json" in raw_content:
        raw_content = raw_content.split("```json")[1].split("```")[0]
        
    try:
        updates = json.loads(raw_content.strip())
        return {
            "knowledge_graph": updates.get("knowledge_graph", state.knowledge_graph.model_dump()),
            "open_questions": state.open_questions + updates.get("open_questions", []),
            "decision_log": state.decision_log + updates.get("decision_log", []),
            "agent_outputs": [] # Сброс буфера после синтеза
        }
    except Exception as e:
        print(f"Ошибка в узле синтеза: {e}")
        return {"agent_outputs": []}

def consensus_check(state: ProjectState) -> str:
    """
    Проверка достижения консенсуса.
    """
    # Если есть неотвеченные вопросы к пользователю - идем на уточнение
    if any(q.status == "waiting_user" for q in state.open_questions):
        return "needs_clarification"
    return "ready"

def iteration_check(state: ProjectState) -> str:
    """
    Проверка лимита итераций.
    """
    if state.clarification_round >= state.MAX_CLARIFICATION_ROUNDS:
        return "timeout"
    return "continue"

async def wait_user_node(state: ProjectState) -> dict:
    """
    Узел ожидания ответа пользователя. В LangGraph это точка прерывания (interrupt).
    """
    return {"current_phase": "clarification"}

async def timeout_node(state: ProjectState) -> dict:
    """
    Узел обработки таймаута (превышения лимита итераций).
    """
    return {"current_phase": "timeout"}

async def doc_gen_node(state: ProjectState) -> dict:
    """
    Узел генерации финальной документации.
    """
    # В MVP просто создаем заглушку файла
    return {
        "current_phase": "completed",
        "generated_docs": {
            "PRD.md": "# Итоговое ТЗ\n\nПроект успешно спроектирован агентами."
        }
    }
