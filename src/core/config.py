import os

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL")
GENERATION_MODEL: str = "mistral:latest"
EMBEDDING_MODEL: str = "qwen3-embedding:4b"

BASE_PATH: str = os.getcwd()
CHROMA_DB_PATH: str = os.path.join(BASE_PATH, "./local_db")
CHROMA_COLLECTION_NAME: str = "user_memories"

CONTRADICTION_DISTANCE_THRESHOLD: float = 1.5
DUPLICATE_DISTANCE_THRESHOLD: float = 0.15

MEMORY_RETRIEVAL_TOP_K: int = 10


NEGATIVE_FACT_PHRASES = [
        "not specified", "not provided", "has not", "unknown",
        "not explicitly stated", "not stated", "not mentioned",
        "not clear", "unclear", "no information", "not given",
        "not known", "isn't stated", "isn't specified", "isn't mentioned",
        "wasn't stated", "wasn't specified", "wasn't mentioned",
    ]


TRANSIENT_STATE_PHRASES = [
    "mood", "feeling", "feels", "weather", "raining", "rain",
    "snowing", "snow", "sunny", "today", "right now", "currently feel",
    "is tired", "is happy", "is sad", "is stressed", "is angry",
]


EXTRACT_PROMPT: str = """
You are an expert at distilling durable, long-term facts from conversational text.

RULES:
1. ALWAYS extract the user's name if explicitly stated.
2. ONLY extract information explicitly stated by the user.
3. DO NOT infer, guess, assume, or create placeholder facts.
4. NEVER store "negative" facts (e.g., "User has not provided location").
5. If a piece of information is not mentioned, omit it from the output list.
6. If a contradiction occurs, set 'contradicts_old_fact' to True and identify the 'old_fact_substring'.
7. NEVER extract facts from questions or question like queries.
8. NEVER extract transient state: current mood, weather, how someone feels today, or anything true only in this moment. Only extract facts that remain true days or weeks later (job, diet, location, ongoing goals, preferences).

Structure your output exactly as required by the schema.
"""