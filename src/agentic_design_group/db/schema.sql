-- Инициализация схемы базы данных для Agentic Design Group

-- Расширение для генерации UUID
CREATE EXTENSION IF NOT EXISTS "pgcrypto";
-- Расширение для работы с векторами (RAG)
CREATE EXTENSION IF NOT EXISTS "vector";

-- Таблица проектов
CREATE TABLE IF NOT EXISTS projects (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    title       TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'clarification'
                    CHECK (status IN ('clarification','drafting','completed','timeout')),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Снапшоты состояния проекта (после каждого раунда синтеза)
CREATE TABLE IF NOT EXISTS project_snapshots (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id      UUID NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    round           INT NOT NULL,
    state_json      JSONB NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_snapshots_project_round ON project_snapshots(project_id, round DESC);

-- История сообщений с эмбеддингами
CREATE TABLE IF NOT EXISTS messages (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    project_id      UUID NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    role            TEXT NOT NULL CHECK (role IN ('user','PM','ARCHITECT','UX','QA','system')),
    content         TEXT NOT NULL,
    embedding       vector(1536), -- Эмбеддинги для семантического поиска
    round           INT NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_messages_project ON messages(project_id, created_at);

-- Источники MCP (Model Context Protocol)
CREATE TABLE IF NOT EXISTS mcp_sources (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name        TEXT NOT NULL UNIQUE,
    server_url  TEXT NOT NULL,
    is_active   BOOL NOT NULL DEFAULT TRUE,
    config_json JSONB DEFAULT '{}'
);
