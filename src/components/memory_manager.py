import os
import re
import uuid
import time
import asyncio
from src.core.logger import logger
from src.core.config import (
    CHROMA_DB_PATH,
    EXTRACT_PROMPT,
    CONTRADICTION_DISTANCE_THRESHOLD,
    DUPLICATE_DISTANCE_THRESHOLD,
    
    NEGATIVE_FACT_PHRASES,
    TRANSIENT_STATE_PHRASES,
)
from src.core.models import single_instance_models
from src.core.schema import ProfileExtraction
from langchain_core.messages import SystemMessage, HumanMessage

class MemoryManager:
    def __init__(self):
        os.makedirs(CHROMA_DB_PATH, exist_ok=True)


    async def extract_durable_facts(self, user_message: str, current_memories):
            """
            Analyzes raw incoming text to pull stable structural facts.
            Identifies if an extracted fact explicitly overrides historic data.
            """
            try:
                structured_llm = single_instance_models.memories_llm.with_structured_output(ProfileExtraction)
                history_str = "\n".join([f"- {m}" for m in current_memories]) if current_memories else "None"
                messages = [
                    SystemMessage(content=EXTRACT_PROMPT),
                    HumanMessage(content=f"CURRENTLY STORED FACTS:\n{history_str}\n\nCURRENT USER MESSAGE:\n{user_message}")
                ]
                result = await structured_llm.ainvoke(messages)
                logger.info(f"Raw LLM Extraction Output: {result}")
                filtered_facts = [
                    f for f in result.facts
                    if self._is_durable(f.fact)
                ]
                return filtered_facts
            except Exception as e:
                logger.error(f"Error while extracting facts: {str(e)}", exc_info=True)
                raise


    @staticmethod
    def _is_durable(fact_text: str) -> bool:
        """Heuristic backstop for facts the prompt should have excluded but didn't."""
        text = fact_text.lower().strip()
        
        imperative_keywords = ["suggest", "recommend", "tell me", "what", "how", "where"]
        if any(text.startswith(kw) for kw in imperative_keywords):
            return False
            
        if any(phrase in text for phrase in NEGATIVE_FACT_PHRASES):
            return False
        if text.endswith("?"):
            return False
        
        if not text:
            return False
        # Negative facts: model stating the absence of information is not a fact.
        if any(phrase in text for phrase in NEGATIVE_FACT_PHRASES):
            return False
        # The model occasionally echoes a question back as a "fact".
        if text.endswith("?"):
            return False
        # Transient state (mood/weather/today). Use word-boundary matching so
        # short words like "rain" don't false-positive inside "training".
        for phrase in TRANSIENT_STATE_PHRASES:
            if re.search(r"\b" + re.escape(phrase) + r"\b", text):
                return False
        return True


    async def get_memories(self, user_id: str):
        """Retrieves user-specific facts based on semantic relevance, newest first."""
        try:
            def sync_chroma_get():
                return single_instance_models.chroma_collection.get(where={"user_id": user_id})
            results = await asyncio.to_thread(sync_chroma_get)
            return self.sorted_by_recency(results)
        except Exception as e:
            logger.error(f"Error while retrieving memories: {str(e)}", exc_info=True)
            raise


    @staticmethod
    def sorted_by_recency(results):
        docs = results.get("documents", []) or []
        metas = results.get("metadatas", []) or []
        if not docs:
            return []
        paired = sorted(
            zip(docs, metas),
            key=lambda dm: dm[1].get("created_at", 0) if dm[1] else 0,
            reverse=True,
        )
        return [d for d, _ in paired]


    async def update_memories(self, user_id: str, extracted_facts):
        """
        Processes new facts, checks for direct contradictions with existing facts,
        deletes conflicting entries, and stores new durable details asynchronously.
        """
        def _sync_update_pipeline():
            # 1. Fetch initial snapshot for exact substring matching
            existing_records = single_instance_models.chroma_collection.get(where={"user_id": user_id})
            existing_docs = existing_records.get("documents", []) or []
            existing_ids = existing_records.get("ids", []) or []

            for item in extracted_facts:
                fact = item.fact

                if item.contradicts_old_fact and item.old_fact_substring:
                    needle = item.old_fact_substring.lower().strip()
                    matched_ids = [
                        doc_id for doc_id, doc_text in zip(existing_ids, existing_docs)
                        if needle and needle in doc_text.lower()
                    ]

                    if matched_ids:
                        single_instance_models.chroma_collection.delete(ids=matched_ids)
                        for mid in matched_ids:
                            logger.info(f"Invalidated old memory ID via substring match: {mid}")
                        
                        existing_docs = [d for d, i in zip(existing_docs, existing_ids) if i not in matched_ids]
                        existing_ids = [i for i in existing_ids if i not in matched_ids]
                    else:
                        search_vector = single_instance_models.ollama_embedding_model.embed_query(item.old_fact_substring)
                        target_records = single_instance_models.chroma_collection.query(
                            query_embeddings=[search_vector],
                            n_results=1,
                            where={"user_id": user_id}
                        )
                        if target_records['ids'] and target_records['ids'][0]:
                            target_id = target_records['ids'][0][0]
                            distance = target_records['distances'][0][0]

                            if distance < CONTRADICTION_DISTANCE_THRESHOLD:
                                single_instance_models.chroma_collection.delete(ids=[target_id])
                                logger.info(f"Semantically invalidated old memory ID: {target_id}")

                # 3. Embedding and Deduplication logic
                fact_vector = single_instance_models.ollama_embedding_model.embed_query(fact)
                dup_check = single_instance_models.chroma_collection.query(
                    query_embeddings=[fact_vector],
                    n_results=3,
                    where={"user_id": user_id}
                )
                
                if dup_check['ids'] and dup_check['ids'][0]:
                    nearest_distance = dup_check['distances'][0][0]
                    if nearest_distance < DUPLICATE_DISTANCE_THRESHOLD:
                        logger.info(
                            f"Skipped near-duplicate fact (distance={nearest_distance:.3f}): {fact}"
                        )
                        continue

                # 4. Commit new facts
                fact_id = str(uuid.uuid4())
                single_instance_models.chroma_collection.add(
                    ids=[fact_id],
                    embeddings=[fact_vector],
                    documents=[fact],
                    metadatas=[{"user_id": user_id, "created_at": time.time()}]
                )
                logger.info(f"Persisted new fact: {fact}")

        try:
            await asyncio.to_thread(_sync_update_pipeline)
        except Exception as e:
            logger.error(f"Error updating memories: {str(e)}", exc_info=True)
            raise