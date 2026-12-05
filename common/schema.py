"""JSON-compatible results shared by the local UI and CLI."""
from dataclasses import asdict, dataclass, field


@dataclass
class TrackResult:
    track_id: int
    species: str
    confidence: float | None
    top3: list[tuple[str, float]]
    n_frames: int
    first_frame: int
    last_frame: int
    source: str
    boxes: list[dict] = field(default_factory=list)


@dataclass
class ClipResult:
    pipeline: str
    clip_name: str
    is_empty: bool | None
    species: str
    animal_count: int
    tracks: list[TrackResult]
    flags: dict
    timings: dict
    config_snapshot: dict
    warnings: list[str]
    confidence: float | str | None = None

    def to_json(self):
        return asdict(self)
