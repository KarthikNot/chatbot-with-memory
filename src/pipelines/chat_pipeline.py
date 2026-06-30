import asyncio
from langchain_core.prompts import ChatPromptTemplate
from src.core.models import single_instance_models
from src.core.logger import logger
from src.core.config import MAX_DISTANCE, MEMORY_RETRIEVAL_TOP_K
from src.core.schema import IntentRoute
from src.components.memory_manager import MemoryManager
from concurrent.futures import ThreadPoolExecutor

class ChatPipeline:
    def __init__(self):
        self.memory_manager = MemoryManager()
        self.executor = ThreadPoolExecutor(max_workers=2)


    async def background_memory_update(self, user_id: str, user_message: str):
        try:
            current_memories = await self.memory_manager.get_memories(user_id)
            
            extracted_facts = await self.memory_manager.extract_durable_facts(
                user_message=user_message, 
                current_memories=current_memories
            )
            if extracted_facts:
                await self.memory_manager.update_memories(user_id, extracted_facts)
        except Exception as e:
            logger.error(f"Background extraction failed: {str(e)}")


    async def handle_message(self, user_id: str, user_message: str) -> str:
        try:
            logger.info("=================================== NEW QUERY ===================================")
            
            # Start processing memory updates concurrently via an asyncio Task
            update_task = asyncio.create_task(self.background_memory_update(user_id, user_message))

            router_llm = single_instance_models.memories_llm.with_structured_output(IntentRoute)
            intent = await router_llm.ainvoke(f"Analyze this user query: '{user_message}'")

            # Synchronization barrier: ensure memory changes are saved before context matching
            await update_task

            if intent.requires_full_profile:
                extracted_memories = await self.memory_manager.get_memories(user_id)
            else:
                # Group blocking embedding + collection query tasks inside a thread wrapper
                def _sync_vector_search():
                    query_vector = single_instance_models.ollama_embedding_model.embed_query(user_message)
                    return single_instance_models.chroma_collection.query(
                        query_embeddings=[query_vector],
                        n_results=MEMORY_RETRIEVAL_TOP_K,
                        where={"user_id": user_id}
                    )
                
                search_results = await asyncio.to_thread(_sync_vector_search)
                docs = search_results.get("documents", [[]])[0] if search_results else []
                dists = search_results.get("distances", [[]])[0] if search_results else []
                extracted_memories = [doc for doc, dist in zip(docs, dists) if dist < MAX_DISTANCE]

            if any(q in user_message.lower() for q in ["know about me", "who am i", "where do i work"]):
                extracted_memories = await self.memory_manager.get_memories(user_id)

            context_str = "\n".join([f"- {m}" for m in extracted_memories])

            logger.info(f"This is the query-{user_id}: {user_message}")
            logger.info(f"This is the Context: {context_str}")

            prompt = ChatPromptTemplate.from_messages([
                ("system", """You are a helpful assistant. You are provided with a 'Context' containing facts about the user. 

                CRITICAL RULES:
                1. Respond ONLY to the user's immediate message. 
                2. Do NOT mention, hint at, or connect any peripheral facts from the context unless the user's message explicitly requires it (e.g., if they ask for a dinner suggestion, use their vegetarian fact).
                3. If the user is sharing an update or milestone, celebrate or acknowledge it directly without dragging unrelated parts of their life (like their employer) into it.
                4. Maintain a completely natural, human conversation. Never break the fourth wall.

                Context:
                {context}"""),
                ("human", "{message}")
            ])

            chain = prompt | single_instance_models.chat_llm
            response = await chain.ainvoke({"context": context_str, "message": user_message})
            logger.info(f"This is the response: {response.content}")
            
            return response.content if hasattr(response, "content") else response
        except Exception as e:
            logger.error(f"Error in pipeline: {str(e)}")
            raise