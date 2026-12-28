from __future__ import annotations

import math
from typing import Dict, Sequence


def compute_thumbnail_framing(
    bbox_min: Sequence[float],
    bbox_max: Sequence[float],
    occupancy: float = 0.935,
    preview_fov: float = 25.0,
    roblox_fov: float = 70.0,
) -> Dict[str, object]:
    """Compute centered low-perspective thumbnail framing from the COMPLETE accessory bounding box.

    Includes the bubble, tail, AND character cutout in the framing calculation so nothing clips
    and visible artwork occupies ~92-95% of the square thumbnail width/height.
    """
    occ = max(0.70, min(0.97, float(occupancy)))
    size = [
        max(0.05, float(bbox_max[0]) - float(bbox_min[0])),
        max(0.05, float(bbox_max[1]) - float(bbox_min[1])),
        max(0.01, float(bbox_max[2]) - float(bbox_min[2])),
    ]
    center = [
        (float(bbox_min[0]) + float(bbox_max[0])) * 0.5,
        (float(bbox_min[1]) + float(bbox_max[1])) * 0.5,
        (float(bbox_min[2]) + float(bbox_max[2])) * 0.5,
    ]
    max_xy = max(size[0], size[1])

    def _dist_for_fov(fov_deg: float) -> float:
        half_rad = math.radians(max(5.0, min(120.0, fov_deg)) * 0.5)
        return (max_xy / occ) / (2.0 * math.tan(half_rad)) + size[2] * 0.5

    d_preview = _dist_for_fov(preview_fov)
    d_roblox = _dist_for_fov(roblox_fov)

    return {
        "bbox_size": [round(v, 5) for v in size],
        "bbox_center": [round(v, 5) for v in center],
        "occupancy_pct": round(occ * 100.0, 1),
        "preview_camera": {
            "fov_deg": round(float(preview_fov), 2),
            "distance": round(d_preview, 5),
            "position": [round(center[0], 5), round(center[1], 5), round(center[2] + d_preview, 5)],
            "target": [round(center[0], 5), round(center[1], 5), round(center[2], 5)],
        },
        "roblox_thumbnail_config": {
            "fov_deg": round(float(roblox_fov), 2),
            "distance": round(d_roblox, 5),
            "local_offset": [0.0, 0.0, round(d_roblox, 5)],
            "note": (
                "Roblox's backend thumbnail renderer uses a fixed perspective camera (~70 deg FOV) "
                "and reads ThumbnailConfiguration (ThumbnailCameraTarget -> Handle, ThumbnailCameraValue -> CFrameValue). "
                "Lower FOV (e.g. 25 deg) reduces perspective distortion in Studio's UGC Thumbnail Tool / ViewportFrame, "
                "though Marketplace backend validation may normalize or clamp FOV."
            ),
        },
    }


def generate_studio_thumbnail_luau(mesh_name: str, framing: Dict[str, object]) -> str:
    """Generate a ready-to-paste Roblox Studio Command Bar Luau script for ThumbnailConfiguration."""
    occ = float(framing.get("occupancy_pct", 93.5)) / 100.0
    prev_cam = framing.get("preview_camera", {}) if isinstance(framing.get("preview_camera"), dict) else {}
    rbx_cam = framing.get("roblox_thumbnail_config", {}) if isinstance(framing.get("roblox_thumbnail_config"), dict) else {}
    preview_fov = float(prev_cam.get("fov_deg", 25.0))
    roblox_fov = float(rbx_cam.get("fov_deg", 70.0))
    safe_name = (mesh_name or "Accessory").replace('"', '\\"')

    return f"""-- Roblox Studio Command Bar Script: Complete-BBox Thumbnail Framing
-- Accessory: {safe_name} | Target occupancy: {occ * 100:.1f}%
-- Note: Run while your Accessory (containing MeshPart "Handle") is selected in Explorer.

local Selection = game:GetService("Selection")
local OCC = {occ:.3f}
local ROBLOX_FOV = {roblox_fov:.1f}
local PREVIEW_FOV = {preview_fov:.1f} -- Low-perspective framing for Studio Viewport preview

local sel = Selection:Get()
local accessory = sel[1]
if not (accessory and accessory:IsA("Accessory")) then
    warn("Please select an Accessory instance in Explorer first.")
    return
end

local handle = accessory:FindFirstChild("Handle")
if not (handle and handle:IsA("BasePart")) then
    warn("Selected Accessory has no BasePart named 'Handle'.")
    return
end

-- Frame the COMPLETE bounding box (bubble + tail + cutout)
local bboxCf, bboxSize = accessory:GetBoundingBox()
local maxXY = math.max(bboxSize.X, bboxSize.Y, 0.25)
local distRbx = (maxXY / OCC) / (2 * math.tan(math.rad(ROBLOX_FOV * 0.5))) + bboxSize.Z * 0.5
local distPrev = (maxXY / OCC) / (2 * math.tan(math.rad(PREVIEW_FOV * 0.5))) + bboxSize.Z * 0.5

-- Official Roblox ThumbnailConfiguration hierarchy
local config = accessory:FindFirstChild("ThumbnailConfiguration")
if not config then
    config = Instance.new("Configuration")
    config.Name = "ThumbnailConfiguration"
    config.Parent = accessory
end

local target = config:FindFirstChild("ThumbnailCameraTarget")
if not target then
    target = Instance.new("ObjectValue")
    target.Name = "ThumbnailCameraTarget"
    target.Parent = config
end
target.Value = handle

local camVal = config:FindFirstChild("ThumbnailCameraValue")
if not camVal then
    camVal = Instance.new("CFrameValue")
    camVal.Name = "ThumbnailCameraValue"
    camVal.Parent = config
end

-- Front (+Z) looking cleanly at the complete accessory center
local targetPos = bboxCf.Position
local worldCamCf = CFrame.lookAt(targetPos + Vector3.new(0, 0, distRbx), targetPos)
camVal.Value = handle.CFrame:ToObjectSpace(worldCamCf)

-- Also align Studio's active camera with low-perspective FOV for visual check / UGC Thumbnail Tool
local cam = workspace.CurrentCamera
if cam then
    cam.FieldOfView = PREVIEW_FOV
    cam.CFrame = CFrame.lookAt(targetPos + Vector3.new(0, 0, distPrev), targetPos)
end

print(string.format("Configured ThumbnailConfiguration for %s (occupancy %.1f%%, dist=%.2f)", accessory.Name, OCC * 100, distRbx))
"""
