"""
Scene schema for novel-to-screenplay conversion.

Defines the Scene and Beat data models. A Scene represents a single
screenplay scene adapted from a narrative event, composed of multiple Beats
that describe the rhythmic units of action/dialogue within the scene.
"""

from typing import List

from pydantic import BaseModel, Field


class Beat(BaseModel):
    """A single beat — the smallest rhythmic unit of action or dialogue within a scene."""

    type: str = Field(
        ...,
        description="Type of the beat (e.g., 'dialogue', 'action', 'pause', 'reaction')",
    )
    character: str = Field(
        ...,
        description="Name of the character performing this beat",
    )
    content: str = Field(
        ...,
        description="The actual dialogue line or action description for this beat",
    )


class Scene(BaseModel):
    """A single screenplay scene, adapted from one or more narrative events."""

    scene_id: str = Field(
        ...,
        description="Unique identifier for the scene (e.g., 'sc_03')",
    )
    chapter_index: int = Field(
        ...,
        ge=0,
        description="Zero-based index of the source chapter this scene belongs to",
    )
    title: str = Field(
        ...,
        description="Scene title or slug (e.g., 'The Confrontation')",
    )
    summary: str = Field(
        ...,
        description="Brief summary of what happens in this scene",
    )
    location: str = Field(
        ...,
        description="Setting of the scene (e.g., 'INT. PALACE HALL - DAY')",
    )
    time: str = Field(
        ...,
        description="Temporal setting (e.g., 'dawn', 'midnight', 'three days later')",
    )
    characters: List[str] = Field(
        default_factory=list,
        description="List of character names appearing in this scene",
    )
    source_event_id: str = Field(
        ...,
        description="Reference to the Event.event_id that this scene adapts",
    )
    beats: List[Beat] = Field(
        default_factory=list,
        description="Ordered list of beats that compose the scene's rhythm",
    )
