# Projects from professional work

## Mori AI: AI longevity companion (Reyna Solutions)
Chat-first AI companion that turns meals, sleep, activity and CGM glucose data into predictions and well-timed coaching nudges.
LangGraph agent with an 8-stage turn lifecycle (context load, tool dispatch, policy filter, event emit, memory write-back) and an MCP tool
surface as the agent's only write path. Data spine: event log as source of truth, transactional outbox to Kafka/NATS, idempotent projectors
building read models, and deferred jobs that evaluate predictions after the fact. Persona scoring (SDT + COM-B quiz to archetypes),
a Beta/Thompson-sampling intervention recommender, a pgvector RAG knowledge base, and 4-layer guardrails with LangSmith observability.

## PharmaSuper.ai: AI/ML assistant for the pharmaceutical industry
Enterprise AI/ML features using ML models and RAG; backend APIs, vector search pipelines and semantic document retrieval over pharma knowledge;
multi-model integration and prompt optimisation to improve response accuracy in production.

## Evenuefy: AI-powered event management platform
AI features for virtual, hybrid and in-person events: LLM conversational assistants for event info, attendee support and navigation;
RAG-based document and knowledge search; production deployments, CI/CD and cloud infrastructure.

## Conversational AI Voice Assistant (full-stack)
Real-time voice and text AI interface with streaming responses, transcript export and a browser-audio STT/TTS pipeline (Next.js, TypeScript).

## LoopMind Memory: production AI memory backend
Hierarchical memory system with ANN/HNSW retrieval and sub-100ms lookup, on Docker Compose with PostgreSQL, Redis, Qdrant, Neo4j and FastAPI.
Tamper-evident append-only storage with a signed audit ledger, JWT auth and a full test suite.

## SQL Conversational Agent: NL2SQL + RAG
Natural-language-to-SQL agent with query validation, sandboxed execution, a feedback/rating system, GPT-4o and Qdrant-powered schema retrieval.

## Ai_Gateway (open source, PyPI)
Python SDK for LLM observability, fallback routing and response quality evaluation across OpenAI, Anthropic, Gemini and OSS models.
