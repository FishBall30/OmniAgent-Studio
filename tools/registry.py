"""Pydantic schemas are enforced before every tool invocation."""
from pydantic import BaseModel, ConfigDict, Field

from tools.calc_tools import run_python_calc
from tools.vision_tools import crop_and_zoom, video_frame_seek


class StrictArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class CropArgs(StrictArgs):
    asset_id: str = Field(pattern="^[a-f0-9]{64}$")
    bbox: list[int] = Field(min_length=4, max_length=4)
    scale: int = Field(default=2, ge=1, le=4)


class VideoArgs(StrictArgs):
    asset_id: str = Field(pattern="^[a-f0-9]{64}$")
    start_sec: float = Field(ge=0)
    end_sec: float = Field(gt=0)
    num_frames: int = Field(default=4, ge=1, le=4)


class CalcArgs(StrictArgs):
    expression: str = Field(min_length=1, max_length=256)


class SearchArgs(StrictArgs):
    query: str = Field(min_length=1, max_length=4000)
    limit: int = Field(default=5, ge=1, le=20)


class SaveArgs(StrictArgs):
    text: str = Field(min_length=1, max_length=4000)
    fact_key: str | None = Field(default=None, max_length=120)
    importance: float = Field(default=0.5, ge=0, le=1)
    asset_ids: list[str] = Field(default_factory=list, max_length=6)
    replace_id: str | None = None


class RecallArgs(StrictArgs):
    asset_id: str = Field(pattern="^[a-f0-9]{64}$")


class ToolRegistry:
    def __init__(self, assets, memory):
        self.assets, self.memory = assets, memory
        self.entries = {
            "crop_and_zoom": (CropArgs, lambda **kw: crop_and_zoom(assets, **kw), "Crop an existing image in original pixel coordinates; enlargement cannot invent detail."),
            "video_frame_seek": (VideoArgs, lambda **kw: video_frame_seek(assets, **kw), "Sample at most four frames from a <=60 second video interval."),
            "run_python_calc": (CalcArgs, run_python_calc, "Evaluate finite arithmetic, never arbitrary Python."),
            "memory_search": (SearchArgs, memory.search, "Retrieve unverified prior records; compare facts with original assets."),
            "memory_save": (SaveArgs, memory.save, "Save an unverified record; explicit key and old ID required for versioned replacement."),
            "asset_recall": (RecallArgs, self.recall, "Return an existing original image for visual reinspection."),
        }

    def recall(self, asset_id):
        info = self.assets.info(asset_id)
        if info["kind"] != "image":
            raise ValueError("use video_frame_seek for video")
        return {"asset_ids": [asset_id], "metadata": info["metadata"]}

    def schemas(self):
        return [{"type": "function", "function": {"name": name, "description": desc,
                 "parameters": model.model_json_schema()}} for name, (model, _, desc) in self.entries.items()]

    def execute(self, name, arguments):
        if name not in self.entries:
            raise ValueError("unknown tool")
        schema, function, _ = self.entries[name]
        parsed = schema.model_validate(arguments)
        return function(**parsed.model_dump())
