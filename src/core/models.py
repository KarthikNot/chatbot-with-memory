import chromadb
from langchain_ollama import OllamaEmbeddings, ChatOllama
from src.core.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DB_PATH,
    OLLAMA_BASE_URL,
    GENERATION_MODEL,
    EMBEDDING_MODEL
)

class SingleInstanceModels:
    def __init__(self):
        # ChromaDB is synchronous and completely safe to persist
        self.chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        self.chroma_collection = self.chroma_client.get_or_create_collection(name=CHROMA_COLLECTION_NAME)

    # Use properties so fresh instances are initialized for the current event loop
    @property
    def ollama_embedding_model(self):
        return OllamaEmbeddings(base_url=OLLAMA_BASE_URL, model=EMBEDDING_MODEL)

    @property
    def memories_llm(self):
        return ChatOllama(base_url=OLLAMA_BASE_URL, model=GENERATION_MODEL, temperature=0.0)

    @property
    def chat_llm(self):
        return ChatOllama(base_url=OLLAMA_BASE_URL, model=GENERATION_MODEL, temperature=0.2)

single_instance_models = SingleInstanceModels()