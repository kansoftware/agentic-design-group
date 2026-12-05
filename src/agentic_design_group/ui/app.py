import asyncio
import uuid

import streamlit as st

from agentic_design_group.core.state import ProjectState
from agentic_design_group.db.client import (
    get_all_projects,
    load_project_state,
    save_project_state,
)
from agentic_design_group.graph.builder import build_graph

# Настройка страницы Streamlit
st.set_page_config(page_title="Agentic Design Group", layout="wide")

# Инициализация графа (без чекпоинтера для MVP)
graph = build_graph()

st.title("🚀 Agentic Design Group MVP")
st.markdown("""
Это демонстрационная версия аналитического департамента, где группа агентов 
(PM, Архитектор, UX и QA) совместно проектируют документацию вашего проекта.
""")

# Инициализация состояния сессии
if "project_state" not in st.session_state:
    st.session_state.project_state = ProjectState(
        project_id=str(uuid.uuid4()), 
        title="Новый проект"
    )

# Боковая панель с информацией о проекте
with st.sidebar:
    st.header("Статус проекта")
    st.info(f"Фаза: {st.session_state.project_state.current_phase}")
    st.info(f"Раунд обсуждения: {st.session_state.project_state.clarification_round}")
    st.metric("Использовано токенов", st.session_state.project_state.total_tokens_used)
    
    st.divider()
    st.header("Управление проектом")
    
    # Редактирование названия проекта
    new_title = st.text_input("Название проекта", value=st.session_state.project_state.title)
    if new_title != st.session_state.project_state.title:
        st.session_state.project_state.title = new_title
    
    if st.button("💾 Сохранить в БД"):
        async def save():
            await save_project_state(st.session_state.project_state)
        try:
            asyncio.run(save())
            st.success("Проект сохранен!")
        except Exception as e:
            st.error(f"Ошибка сохранения: {e}")
        
    # Загрузка проектов
    try:
        projects = asyncio.run(get_all_projects())
        st.sidebar.write(f"Найдено проектов: {len(projects)}") 
        project_options = {p['id']: f"{p['title']} ({p['status']})" for p in projects}
        selected_proj = st.selectbox(
            "Загрузить проект", 
            options=[""] + list(project_options.keys()), 
            format_func=lambda x: project_options.get(x, "Выберите проект...")
        )
        
        if selected_proj:
            col1, col2 = st.columns(2)
            with col1:
                if st.button("📂 Загрузить"):
                    loaded_state = asyncio.run(load_project_state(selected_proj))
                    if loaded_state:
                        st.session_state.project_state = loaded_state
                        st.success("Проект загружен!")
                        st.rerun()
            with col2:
                with st.popover("🗑️ Удалить"):
                    st.warning("Вы уверены, что хотите удалить этот проект? Это действие нельзя отменить.")
                    if st.button("Да, удалить"):
                        async def delete():
                            from agentic_design_group.db.client import delete_project
                            await delete_project(selected_proj)
                        asyncio.run(delete())
                        st.success("Проект удален!")
                        # Сброс состояния после удаления
                        import uuid

                        from agentic_design_group.core.state import ProjectState
                        st.session_state.project_state = ProjectState(
                            project_id=str(uuid.uuid4()), 
                            title="Новый проект"
                        )
                        st.rerun()
    except Exception as e:
        st.error(f"БД недоступна: {e}")

# Основной интерфейс ввода
user_input = st.text_area("Опишите вашу идею или ответьте на вопросы агентов:", height=150)

if st.button("Запустить итерацию обсуждения"):
    if not user_input:
        st.warning("Пожалуйста, введите описание проекта.")
    else:
        with st.spinner("Агенты обсуждают проект..."):
            async def run_iteration():
                # Подготовка начального состояния
                current_state = st.session_state.project_state.model_dump()
                
                # Добавляем ввод пользователя в историю сообщений
                from langchain_core.messages import HumanMessage
                if "messages" not in current_state:
                    current_state["messages"] = []
                current_state["messages"].append(HumanMessage(content=user_input))
                
                # Запуск графа
                # Если в стейте есть вопросы, помечаем их как отвеченные (упрощенно для MVP)
                for q in st.session_state.project_state.open_questions:
                    if q.status == "waiting_user":
                        q.status = "answered"
                        q.user_answer = user_input
                
                # Синхронизируем стейт перед запуском
                current_state["open_questions"] = [q.model_dump() for q in st.session_state.project_state.open_questions]
                current_state["title"] = st.session_state.project_state.title # Синхронизируем заголовок
                
                # Автосохранение состояния с вводом пользователя
                await save_project_state(ProjectState(**current_state))
                
                result = current_state
                # Создаем контейнер для статуса
                status_placeholder = st.empty()
                
                async for event in graph.astream(current_state, stream_mode="updates"):
                    for node_name, node_state in event.items():
                        if node_name.startswith("__"):
                            continue
                        status_placeholder.info(f"Дискуссия в процессе... Завершён узел: {node_name}")
                        if isinstance(node_state, dict):
                            result.update(node_state)
                
                # Фикс для редьюсера: если в результате agent_outputs оказался None, заменяем на []
                if result.get("agent_outputs") is None:
                    result["agent_outputs"] = []
                
                # Автосохранение финального состояния раунда
                await save_project_state(ProjectState(**result))
                        
                status_placeholder.empty()
                return result
                
            try:
                # Безопасный запуск асинхронного кода в Streamlit
                result = asyncio.run(run_iteration())
                
                # Обновление состояния в сессии
                st.session_state.project_state = ProjectState(**result)
                st.success("Обсуждение раунда завершено!")
                st.rerun() # Перезапуск для обновления интерфейса
            except Exception as e:
                st.error(f"Произошла ошибка при работе агентов: {e}")
                import traceback
                st.expander("Детали ошибки").code(traceback.format_exc())

# Отображение результатов работы агентов
if st.session_state.project_state.current_phase == "completed":
    st.header("🎉 Проект завершен!")
    
    docs = st.session_state.project_state.generated_docs
    if docs and "PRD.md" in docs:
        prd_content = docs["PRD.md"]
        st.download_button(
            label="⬇️ Скачать Итоговое ТЗ (Markdown)",
            data=prd_content,
            file_name=f"PRD_{st.session_state.project_state.title}.md",
            mime="text/markdown"
        )
        
        st.divider()
        st.subheader("Предпросмотр документа")
        st.markdown(prd_content)
    else:
        st.info("Итоговый документ формируется или отсутствует.")
else:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📋 Граф знаний (Документация)")
        kg = st.session_state.project_state.knowledge_graph
        
        with st.expander("Бизнес-цели", expanded=True):
            st.write(kg.business_goals.text or "Пусто")
            
        with st.expander("User Stories"):
            st.write(kg.user_stories.items or "Список пуст")
            
        with st.expander("Технический стек"):
            st.write(kg.technical_stack.text or "Не определено")

    with col2:
        st.subheader("❓ Вопросы и решения")
        
        if st.session_state.project_state.open_questions:
            st.write("**Открытые вопросы:**")
            for q in st.session_state.project_state.open_questions:
                if q.status == "waiting_user":
                    st.warning(f"{q.asked_by}: {q.question}")
                    
        if st.session_state.project_state.decision_log:
            st.write("**Лог решений:**")
            for d in st.session_state.project_state.decision_log:
                st.text(f"✅ {d.decision} (Согласовано: {', '.join(d.agreed_by)})")

# Вкладка для отладки (Raw State)
with st.expander("Просмотр полного состояния (JSON)"):
    st.json(st.session_state.project_state.model_dump())
