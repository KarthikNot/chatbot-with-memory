# Chatbot with Memory

## Overview

A per-user memory chatbot that extracts durable user facts, stores them in ChromaDB, retrieves only relevant memories during conversations, and updates existing memories when new information contradicts previous facts.

## Architecture

- **Streamlit** – User interface (`server.py`)
- **Chat Pipeline** – Conversation orchestration (`chat_pipeline.py`)
- **Memory Manager** – Memory extraction, retrieval, and updates (`memory_manager.py`)
- **ChromaDB** – Persistent vector database for memory storage
- **Ollama** – Local LLM and embedding models

## Key Points

- All LLM inference and embedding generation are performed locally using Ollama.
- Running models locally requires significant CPU/GPU resources.
- User memories are persisted in ChromaDB and retrieved only when relevant to the current conversation.
- Contradictory or outdated memories are automatically updated to maintain consistency.

## Local Docker Deployment

### Prerequisites

- Docker

### Setup

1. Clone the repository:

```bash
git clone <repo_link>
```

2. Navigate to the project directory:

```bash
cd <repository_name>
```

3. Build and start the application:

```bash
docker compose up --build
```

The application will be available once the containers have started successfully.