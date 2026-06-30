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
        self.chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        self.chroma_collection = self.chroma_client.get_or_create_collection(name=CHROMA_COLLECTION_NAME)
        self.ollama_embedding_model = OllamaEmbeddings(base_url=OLLAMA_BASE_URL, model=EMBEDDING_MODEL)
        self.memories_llm = ChatOllama(base_url=OLLAMA_BASE_URL, model=GENERATION_MODEL, temperature=0.0)
        self.chat_llm = ChatOllama(base_url=OLLAMA_BASE_URL, model=GENERATION_MODEL, temperature=0.2)

single_instance_models = SingleInstanceModels()