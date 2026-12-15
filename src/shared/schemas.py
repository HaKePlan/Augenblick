"""
Pydantic v2 data models: the single source of truth for structured data that
crosses a function boundary. Add new models here, not as ad-hoc dicts.

All models are frozen (immutable).
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

NonNegativeSeconds = Annotated[float, Field(ge=0)]
FrameIndex = Annotated[int, Field(ge=0)]

Species = Literal["orangutan", "chimpanzee"]
EyeState = Literal["open", "closed"]
EventType = Literal["blink", "eyes_closed"]


class EyeEvent(BaseModel):
    """One annotated (or detected) eye event in one video, in seconds."""

    model_config = ConfigDict(frozen=True)

    video_id: str = Field(min_length=1)  # = BORIS "Observation id"
    subject: str = Field(min_length=1)
    event_type: EventType
    start_s: NonNegativeSeconds
    stop_s: NonNegativeSeconds

    @model_validator(mode="after")
    def _stop_not_before_start(self) -> "EyeEvent":
        if self.stop_s < self.start_s:
            raise ValueError(f"stop_s ({self.stop_s}) < start_s ({self.start_s})")
        return self
