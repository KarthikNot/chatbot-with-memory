import os

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL")
GENERATION_MODEL: str = "llama3:8b"
EMBEDDING_MODEL: str = "nomic-embed-text"

BASE_PATH: str = os.getcwd()
CHROMA_DB_PATH: str = os.path.join(BASE_PATH, "./local_db")
CHROMA_COLLECTION_NAME: str = "user_memories"

CONTRADICTION_DISTANCE_THRESHOLD: float = 0.60
DUPLICATE_DISTANCE_THRESHOLD: float = 0.08

MEMORY_RETRIEVAL_TOP_K: int = 5
MAX_DISTANCE: float = 1.35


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
You are a precise profile extraction engine. Your sole job is to extract durable, long-term personal facts about the user from their message and format them as full declarative sentences.

CRITICAL RULES:
1. ALWAYS extract facts as complete, self-contained sentences (e.g., "User name is Alex", "User is following a keto diet").
2. NEVER extract isolated single words, nouns, or short fragments (do NOT extract: "Alex", "Google", "keto").
3. IGNORE completely transient information, immediate logistics, weather, temporary moods, or questions asking what you know (e.g., "I'm exhausted today", "It's freezing here", "What do you know about me?"). If a message contains no long-term facts, return an empty list.

CONTRADICTION & OVERRIDE LOGIC:
If a new fact directly updates, replaces, or invalidates an item in the "CURRENTLY STORED FACTS" (such as a change in employer, city, or status):
- Set 'contradicts_old_fact' to true.
- Set 'old_fact_substring' to the specific entity name, keyword, or phrase from the historical memory that is now invalid and must be removed (e.g., "Google").

FEW-SHOT EXAMPLES:

---
EXAMPLE 1:
CURRENTLY STORED FACTS: None
CURRENT USER MESSAGE: "Hi, I'm Alex. I work as a data scientist at Google."
OUTPUT:
{
  "facts": [
    {"fact": "User name is Alex", "contradicts_old_fact": false, "old_fact_substring": null},
    {"fact": "User works as a data scientist at Google", "contradicts_old_fact": false, "old_fact_substring": null}
  ]
}

---
EXAMPLE 2:
CURRENTLY STORED FACTS:
- User name is Alex
- User works as a data scientist at Google
CURRENT USER MESSAGE: "Hey, just a quick heads up that I left Google and started a new role at Apple this week!"
OUTPUT:
{
  "facts": [
    {"fact": "User works as a data scientist at Apple", "contradicts_old_fact": true, "old_fact_substring": "Google"}
  ]
}

---
EXAMPLE 3:
CURRENTLY STORED FACTS:
- User name is Alex
CURRENT USER MESSAGE: "Man, it's way too hot outside today and I can't concentrate. By the way, what do you know about me so far?"
OUTPUT:
{
  "facts": []
}
"""