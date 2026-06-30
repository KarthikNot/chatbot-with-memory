import os
import re
import uuid
import time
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


    def extract_durable_facts(self, user_message: str):
            """
            Analyzes raw incoming text to pull stable structural facts.
            Identifies if an extracted fact explicitly overrides historic data.
            """
            try:
                structured_llm = single_instance_models.memories_llm.with_structured_output(ProfileExtraction)
                messages = [
                    SystemMessage(content=EXTRACT_PROMPT),
                    HumanMessage(content=user_message)
                ]
                result = structured_llm.invoke(messages)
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


    def get_memories(self, user_id: str):
        """Retrieves user-specific facts based on semantic relevance, newest first."""
        try:
            results = single_instance_models.chroma_collection.get(where={"user_id": user_id})
            return self._sorted_by_recency(results)
        except Exception as e:
            logger.error(f"Error while retrieving memories: {str(e)}", exc_info=True)
            raise

    @staticmethod
    def _sorted_by_recency(results):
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


    def update_memories(self, user_id: str, extracted_facts):
        """
        Processes new facts, checks for direct contradictions with existing facts,
        deletes conflicting entries, and stores new durable details.
        """
        try:
            # Snapshot of the user's existing facts, used for exact substring
            # matching during contradiction resolution (see below).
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
                        # Reliable path: the substring the model gave us
                        # literally appears in an existing stored fact.
                        single_instance_models.chroma_collection.delete(ids=matched_ids)
                        for mid in matched_ids:
                            logger.info(f"Invalidated old memory ID via substring match: {mid}")
                        # Keep our snapshot consistent for subsequent dup checks below.
                        existing_docs = [d for d, i in zip(existing_docs, existing_ids) if i not in matched_ids]
                        existing_ids = [i for i in existing_ids if i not in matched_ids]
                    else:
                        # Fallback: no literal match, fall back to semantic
                        # search. Less reliable — a short substring embedded
                        # alone often doesn't land close enough to the full
                        # stored sentence to clear the distance threshold.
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

                # Compute the fact's embedding once and reuse it both for the
                # semantic duplicate check and the eventual add.
                fact_vector = single_instance_models.ollama_embedding_model.embed_query(fact)

                dup_check = single_instance_models.chroma_collection.query(
                    query_embeddings=[fact_vector],
                    n_results=1,
                    where={"user_id": user_id}
                )
                if dup_check['ids'] and dup_check['ids'][0]:
                    nearest_distance = dup_check['distances'][0][0]
                    if nearest_distance < DUPLICATE_DISTANCE_THRESHOLD:
                        logger.info(
                            f"Skipped near-duplicate fact (distance={nearest_distance:.3f}): {fact}"
                        )
                        continue

                # vector of updated user memory
                fact_id = str(uuid.uuid4())

                single_instance_models.chroma_collection.add(
                    ids=[fact_id],
                    embeddings=[fact_vector],
                    documents=[fact],
                    metadatas=[{"user_id": user_id, "created_at": time.time()}]
                )
                logger.info(f"Persisted new fact: {fact}")
        except Exception as e:
            logger.error(f"Error updating memories: {str(e)}", exc_info=True)
            raise