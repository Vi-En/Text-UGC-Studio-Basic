from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

SlotType = Literal["hat", "left_shoulder", "right_shoulder"]
BodyScaleType = Literal["classic", "normal"]
TailSide = Literal["left", "right", "bottom"]
BubbleLayout = Literal["align_tail", "stacked", "staggered"]
CutoutAnchor = Literal["top", "bottom", "side", "ledge", "standalone"]
CutoutTarget = Literal["overall", "bubble_1", "bubble_2"]
CutoutBackMode = Literal["double_sided", "solid_back", "cull_back"]
BgRemoveMode = Literal["auto", "ai", "floodfill", "grabcut", "keep_alpha"]
TextStyle = Literal["textured", "flush", "extruded"]
AtlasSize = Literal[1024, 2048]
ReadabilityGrade = Literal["clear", "readable", "small"]
LayoutMode = Literal["thumbnail", "wide"]
ThumbnailGrade = Literal["great", "fair", "poor"]


class BubbleItemConfig(BaseModel):
    text: str = "Hello!"
    font_id: Optional[str] = None
    # Reference-calibrated readable UGC text & sleek flush iMessage bubble proportions
    font_size: float = Field(default=0.44, ge=0.10, le=1.20)
    letter_spacing: float = Field(default=0.020, ge=-0.05, le=0.25)
    text_scale_x: float = Field(default=1.00, ge=0.40, le=2.50)
    text_scale_y: float = Field(default=1.00, ge=0.40, le=2.50)
    bubble_scale_x: float = Field(default=1.00, ge=0.50, le=2.00)
    bubble_scale_y: float = Field(default=1.00, ge=0.50, le=2.00)
    min_font_scale: float = Field(default=0.50, ge=0.35, le=1.00)  # Max ideal shrinkage floor before wrapping
    text_style: TextStyle = "textured"
    text_depth: float = Field(default=0.005, ge=0.002, le=0.10)
    border_color: str = "#111827"
    inner_color: str = "#ffffff"
    text_color: str = "#111827"
    padding_x: float = Field(default=0.160, ge=0.03, le=1.00)
    padding_y: float = Field(default=0.048, ge=0.02, le=0.80)
    line_spacing: float = Field(default=1.12, ge=0.85, le=2.0)
    bubble_depth: float = Field(default=0.048, ge=0.02, le=0.30)
    border_thickness: float = Field(default=0.03, ge=0.0, le=0.20)
    corner_roundness: float = Field(default=1.00, ge=0.15, le=1.00)


class CutoutConfig(BaseModel):
    enabled: bool = False
    cutout_id: Optional[str] = None
    anchor: CutoutAnchor = "top"
    target: CutoutTarget = "overall"
    offset_x: float = Field(default=0.0, ge=-5.0, le=5.0)
    offset_y: float = Field(default=0.0, ge=-5.0, le=5.0)
    scale: float = Field(default=0.55, ge=0.15, le=2.50)
    thickness: float = Field(default=0.045, ge=0.015, le=0.25)
    fusion_embed: float = Field(default=0.035, ge=0.01, le=0.30)
    flip_x: bool = False
    back_mode: CutoutBackMode = "solid_back"
    rim_color: str = "#111827"


class CutoutPlacementOverride(BaseModel):
    anchor: CutoutAnchor = "top"
    target: CutoutTarget = "overall"
    offset_x: float = Field(default=0.0, ge=-5.0, le=5.0)
    offset_y: float = Field(default=0.0, ge=-5.0, le=5.0)
    flip_x: bool = False
    scale: Optional[float] = Field(default=None, ge=0.15, le=2.50)
    fusion_embed: Optional[float] = Field(default=None, ge=0.01, le=0.30)


class AccessoryConfig(BaseModel):
    slot: SlotType = "hat"
    body_scale: BodyScaleType = "classic"
    template_id: Optional[str] = None
    double_bubble: bool = False
    double_layout: BubbleLayout = "align_tail"
    double_gap_y: float = Field(default=0.030, ge=-0.20, le=0.60)
    double_offset_x: float = Field(default=0.0, ge=-1.20, le=1.20)
    tail_side: TailSide = "bottom"
    auto_mirror_shoulder_tail: bool = True
    auto_scale_to_fit: bool = True
    auto_condense_text: bool = True
    layout_mode: LayoutMode = "wide"
    atlas_size: AtlasSize = 2048
    sync_bubble_colors: bool = True
    # Clearance & reference placement controls (10% tighter again for maximum space)
    hat_clearance_y: float = Field(default=0.40, ge=0.0, le=1.40)
    shoulder_gap_x: float = Field(default=0.94, ge=0.60, le=2.00)
    tail_height_pct: float = Field(default=-10.0, ge=-50.0, le=50.0)
    bubble_1: BubbleItemConfig = Field(default_factory=lambda: BubbleItemConfig(text="Hello!"))
    bubble_2: BubbleItemConfig = Field(default_factory=lambda: BubbleItemConfig(text="World!"))
    cutout: CutoutConfig = Field(default_factory=CutoutConfig)
    hat_cutout: Optional[CutoutPlacementOverride] = None
    export_name: Optional[str] = None
    mesh_name: Optional[str] = None
    bake_world_position: bool = True


class BatchItemSpec(BaseModel):
    name: str
    config: AccessoryConfig


class BatchExportRequest(BaseModel):
    items: List[BatchItemSpec]
    slots: List[SlotType]
    auto_mirror_shoulder_tail: bool = True
    export_name: Optional[str] = None
    mesh_names: Optional[Dict[str, str]] = None
    bake_world_position: bool = True


class BuildStats(BaseModel):
    slot: SlotType
    body_scale: BodyScaleType
    attachment: str
    tail_side: TailSide = "left"
    width: float
    height: float
    depth: float
    max_width: float
    max_height: float
    max_depth: float
    avail_width: float = 0.0
    avail_height: float = 0.0
    avail_depth: float = 0.0
    placement_offset: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    triangles: int
    max_triangles: int
    target_base_triangles: int = 3000
    scale_applied: float
    effective_text_height: float = 0.0
    readability_grade: ReadabilityGrade = "clear"
    thumbnail_text_px: float = 0.0
    thumbnail_fill_pct: float = 0.0
    contrast_ratio: float = 21.0
    thumbnail_grade: ThumbnailGrade = "great"
    atlas_size: int = 2048
    uv_utilization_pct: float = 0.0
    text_texel_height: int = 0
    thumbnail_occupancy_pct: float = 93.5
    within_bounds: bool
    within_tri_budget: bool
    is_upload_ready: bool
    warnings: List[str] = Field(default_factory=list)
    cutout_engine: Optional[str] = None
    cutout_overlap_volume: Optional[float] = None
