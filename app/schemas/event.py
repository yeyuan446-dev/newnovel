"""
Event schema for novel-to-screenplay conversion.

Defines the core Event data model representing a single narrative event
extracted from a novel chapter, ready to be adapted into a screenplay scene.
"""

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

EventType = Literal[
    "conflict",
    "reveal",
    "action",
    "emotional_turn",
    "mystery",
    "transition",
    "climax",
]


class Event(BaseModel):
    """A single narrative event extracted from a novel chapter."""

    event_id: str = Field(
        ...,
        description="Unique identifier for the event (e.g., 'ch3_evt_02')",
    )
    chapter_index: int = Field(
        ...,
        ge=0,
        description="Zero-based index of the source chapter this event belongs to",
    )
    event_type: EventType = Field(
        ...,
        description="Category of the narrative event",
    )
    description: str = Field(
        ...,
        description="Concise summary of what happens in this event",
    )
    involved_characters: List[str] = Field(
        default_factory=list,
        description="List of character names participating in this event",
    )
    location: Optional[str] = Field(
        default=None,
        description="Where the event takes place (e.g., 'palace hall', 'forest path')",
    )
    dramatic_importance: int = Field(
        ...,
        ge=1,
        le=10,
        description="How dramatically significant this event is, on a scale of 1 (minor) to 10 (pivotal)",
    )
    dialogue: List[str] = Field(
        default_factory=list,
        description="Key lines of dialogue spoken during this event",
    )
    emotional_change: Dict[str, str] = Field(
        default_factory=dict,
        description="Mapping of character names to their emotional shift (e.g., {'Alice': 'hopeful → devastated'})",
    )
    consequence: str = Field(
        ...,
        description="What this event leads to or sets in motion for the narrative",
    )
