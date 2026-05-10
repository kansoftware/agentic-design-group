import json
import pathlib
import asyncio
import logging
from langchain_core.messages import SystemMessage, HumanMessage
from core.state import ProjectState, AgentOutput, AgentRole
from agents.prompts import AGENT_PROMPTS, SYNTHESIS_SCHEMA
from agents.llm import get_llm
from langgraph.types import Send
from core.config import Config

# Глобальный замок для последовательных запросов к LLM (защита от Rate Limit)
llm_lock = asyncio.Lock()

# Настройка логирования
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Вспомогательные функции ---

async def invoke_llm_with_retry(llm, messages, max_retries=3, delay=2):
    """
    Вызов LLM с механизмом повторных попыток при ошибках API.
    Запросы выполняются последовательно через llm_lock.
    """
    async with llm_lock:
        for attempt in range(max_retries):
            try:
                response = await llm.ainvoke(messages)
                # Тайм-аут после успешного получения ответа
                if Config.LLM_DELAY > 0:
                    await asyncio.sleep(Config.LLM_DELAY)
                return response
            except Exception as e:
                if attempt == max_retries - 1:
                    raise e
                logger.warning(f"Ошибка при вызове LLM (попытка {attempt + 1}): {e}. Повтор через {delay} сек...")
                await asyncio.sleep(delay)
                delay *= 2 # Экспоненциальная задержка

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
        "agent_outputs": None, # Сброс через наш редьюсер replace_list (None -> [])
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
        state_dict = state.model_dump(exclude={"messages", "agent_outputs"})
        system_prompt = AGENT_PROMPTS[role].format(
            state_json=json.dumps(state_dict, ensure_ascii=False, indent=2),
            other_agents_context=other_context
        )
        
        # Вызов LLM с ретраями
        response = None
        try:
            response = await invoke_llm_with_retry(llm, [
                SystemMessage(content=system_prompt),
                HumanMessage(content="Проанализируй текущее состояние и предоставь AgentOutput в формате JSON.")
            ])
            raw_content = response.content.strip()
        except Exception as e:
            raw_content = f"Ошибка API после нескольких попыток: {e}"
            logger.error(f"Агент {role}: {raw_content}")
        
        # Ищем блок JSON
        json_str = raw_content
        if "```json" in raw_content:
            json_str = raw_content.split("```json")[1].split("```")[0].strip()
        elif "```" in raw_content:
            json_str = raw_content.split("```")[1].split("```")[0].strip()
            
        try:
            # Пытаемся найти границы JSON если LLM добавила лишний текст
            start_idx = json_str.find("{")
            end_idx = json_str.rfind("}")
            if start_idx != -1 and end_idx != -1:
                json_str = json_str[start_idx:end_idx+1]
                
            data = json.loads(json_str)
            output = AgentOutput.model_validate(data)
            output.role = role # Гарантируем корректность роли
        except Exception as e:
            logger.error(f"!!! Ошибка валидации вывода агента {role} !!!")
            logger.error(f"Ошибка: {e}")
            logger.debug(f"Сырой контент от LLM:\n{raw_content}")
            
            # Возвращаем пустой объект в случае ошибки парсинга для MVP
            output = AgentOutput(
                role=role, 
                analysis=f"Ошибка парсинга: {e}", 
                proposed_knowledge_updates={}, 
                new_questions=[], 
                concerns=[f"Ошибка JSON или API: {e}"]
            )
            
        return {
            "agent_outputs": [output], # В LangGraph списки объединяются через reducer
            "messages": [response] if response else []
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
    
    {SYNTHESIS_SCHEMA}
    """
    
    try:
        response = await invoke_llm_with_retry(llm, [HumanMessage(content=synthesis_prompt)])
        raw_content = response.content
    except Exception as e:
        logger.error(f"Ошибка в узле синтеза (API): {e}")
        return {"agent_outputs": None}
    
    if "```json" in raw_content:
        raw_content = raw_content.split("```json")[1].split("```")[0]
        
    try:
        # Пытаемся найти границы JSON если LLM добавила лишний текст
        json_str = raw_content.strip()
        start_idx = json_str.find("{")
        end_idx = json_str.rfind("}")
        if start_idx != -1 and end_idx != -1:
            json_str = json_str[start_idx:end_idx+1]
            
        updates = json.loads(json_str)
        
        # Важно: фильтруем только ожидающие вопросы
        new_questions = [q for q in updates.get("open_questions", []) if q.get("status") == "waiting_user"]
        
        return {
            "knowledge_graph": updates.get("knowledge_graph", state.knowledge_graph.model_dump()),
            "open_questions": [q for q in state.open_questions if q.status != "waiting_user"] + new_questions,
            "decision_log": state.decision_log + updates.get("decision_log", []),
            "agent_outputs": None # Сброс буфера после синтеза
        }
    except Exception as e:
        logger.error(f"Ошибка в узле синтеза: {e}")
        logger.debug(f"Сырой контент от LLM:\n{raw_content}")
        return {"agent_outputs": None}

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
    from agents.prompts import DOC_GEN_PROMPT
    
    # Создаем директорию
    docs_dir = pathlib.Path("docs/generated")
    docs_dir.mkdir(parents=True, exist_ok=True)
    
    llm = get_llm(is_pm=True)
    
    prompt = DOC_GEN_PROMPT.format(
        knowledge_graph=state.knowledge_graph.model_dump_json(indent=2)
    )
    
    try:
        response = await invoke_llm_with_retry(llm, [
            SystemMessage(content=prompt),
            HumanMessage(content="Сгенерируй финальное ТЗ.")
        ])
        markdown_content = response.content.strip()
    except Exception as e:
        logger.error(f"Ошибка при генерации ТЗ: {e}")
        markdown_content = f"# Итоговое ТЗ\n\nОшибка генерации через LLM: {e}\n\n" + state.knowledge_graph.model_dump_json(indent=2)
    
    docs = {
        "PRD.md": markdown_content
    }
    
    # Сохраняем на диск
    for name, content in docs.items():
        (docs_dir / name).write_text(content, encoding="utf-8")
        logger.info(f"Документация сохранена: {docs_dir / name}")

    return {
        "current_phase": "completed",
        "generated_docs": docs
    }
