from typing import Optional, List
from pydantic import BaseModel, Field

class DurableFact(BaseModel):
    fact: str = Field(description="The clear, long-term personal fact extracted (e.g., 'Works at Apple' or 'Is a vegetarian').")
    contradicts_old_fact: bool = Field(default=False, description="True if this new fact explicitly voids/replaces a previous fact mentioned in history.")
    old_fact_substring: Optional[str] = Field(default=None, description="The specific entity, company name, or phrase that is now invalid (e.g., 'Google' if they switched to Apple).")


class ProfileExtraction(BaseModel):
    """Root container structure for ensuring robust local model extractions"""
    facts: List[DurableFact] = Field(default_factory=list)


class IntentRoute(BaseModel):
    requires_full_profile: bool = Field(
        description="True if the user is asking for a summary of everything you know about them or their identity."
    )