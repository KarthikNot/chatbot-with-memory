from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

from src.core.models import single_instance_models
from src.core.logger import logger
from src.core.schema import IntentRoute
from src.core.config import OLLAMA_BASE_URL, GENERATION_MODEL
from src.components.memory_manager import MemoryManager
from concurrent.futures import ThreadPoolExecutor

class ChatPipeline:
    def __init__(self):
        self.llm = OllamaLLM(base_url=OLLAMA_BASE_URL, model=GENERATION_MODEL, temperature=0.7)
        self.memory_manager = MemoryManager()
        self.executor = ThreadPoolExecutor(max_workers=2)


    def background_memory_update(self, user_id: str, user_message: str):
        """Runs silently without blocking the user response."""
        try:
            extracted_facts = self.memory_manager.extract_durable_facts(user_message=user_message)
            if extracted_facts:
                self.memory_manager.update_memories(user_id, extracted_facts)
        except Exception as e:
            logger.error(f"Background extraction failed: {str(e)}")


    def handle_message(self, user_id: str, user_message: str) -> str:
        try:
            logger.info("=================================== NEW QUERY ===================================")
            self.executor.submit(self.background_memory_update, user_id, user_message)

            router_llm = single_instance_models.memories_llm.with_structured_output(IntentRoute)
            intent = router_llm.invoke(f"Analyze this user query: '{user_message}'")

            if intent.requires_full_profile:
                extracted_memories = self.memory_manager.get_memories(user_id)
            else:
                query_vector = single_instance_models.ollama_embedding_model.embed_query(user_message)
                search_results = single_instance_models.chroma_collection.query(
                    query_embeddings=[query_vector],
                    n_results=10,
                    where={"user_id": user_id}
                )
                extracted_memories = search_results.get("documents", [[]])[0] if search_results else []

            if not extracted_memories or any(q in user_message.lower() for q in ["know about me", "who am i", "where do i work"]):
                extracted_memories = self.memory_manager.get_memories(user_id)

            context_str = "\n".join([f"- {m}" for m in extracted_memories])

            logger.info(f"This is the query-{user_id}: {user_message}")
            logger.info(f"This is the Context: {context_str}")

            prompt = ChatPromptTemplate.from_messages([
                ("system", """You are a helpful assistant. Use the provided 'Context' (facts about the user) only if relevant to the user's current question.
                Rules:
                - If the context contains contradictory information, prioritize the most recent, explicit updates.
                - If no relevant information is found in the context, do not make it up.
                - Keep your answer focused on the current conversation.
                Context:
                {context}"""),
                ("human", "{message}")
            ])

            chain = prompt | self.llm
            response = chain.invoke({"context": context_str, "message": user_message})

            return response
        except Exception as e:
            logger.error(f"Error in pipeline: {str(e)}")
            raise