"""Bounded local vision operations; image observations are returned by opaque ID."""
import io
import math
import time

from PIL import Image


def crop_and_zoom(store, asset_id, bbox, scale=2):
    info = store.info(asset_id)
    if info["kind"] != "image" or len(bbox) != 4:
        raise ValueError("crop requires an image and [left,top,right,bottom]")
    if type(scale) is not int or not 1 <= scale <= 4:
        raise ValueError("scale must be integer 1..4")
    if any(type(x) is not int for x in bbox):
        raise ValueError("pixel bbox coordinates must be integers")
    left, top, right, bottom = bbox
    with Image.open(info["path"]) as image:
        if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
            raise ValueError("bbox outside source image")
        size = ((right - left) * scale, (bottom - top) * scale)
        if size[0] * size[1] > 4_000_000:
            raise ValueError("crop output exceeds four million pixels")
        crop = image.crop(bbox).convert("RGB").resize(size, Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        crop.save(buffer, format="PNG")
    new_id = store.add_bytes(buffer.getvalue(), ".png", {"parent": asset_id, "bbox": bbox, "scale": scale})
    return {"asset_ids": [new_id], "parent": asset_id, "bbox": bbox, "size": list(size),
            "note": "Interpolation enlarges existing pixels; it does not recover absent detail."}


def video_frame_seek(store, asset_id, start_sec, end_sec, num_frames=4):
    import cv2
    info = store.info(asset_id)
    if info["kind"] != "video":
        raise ValueError("video asset required")
    if (not all(math.isfinite(x) for x in (start_sec, end_sec))
            or not 0 <= start_sec < end_sec or end_sec - start_sec > 60
            or type(num_frames) is not int or not 1 <= num_frames <= 4):
        raise ValueError("seek requires finite range <=60 seconds and 1..4 frames")
    capture = cv2.VideoCapture(info["path"])
    started, frame_ids, timestamps = time.monotonic(), [], []
    try:
        if not capture.isOpened():
            raise ValueError("cannot decode video")
        fps, count = capture.get(cv2.CAP_PROP_FPS), capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not math.isfinite(fps) or fps <= 0 or count <= 0:
            raise ValueError("video has invalid FPS/frame count")
        duration = count / fps
        if end_sec > duration:
            raise ValueError("requested range exceeds video duration")
        for i in range(num_frames):
            if time.monotonic() - started > 20:
                raise TimeoutError("video decode time budget exceeded")
            requested = start_sec + (end_sec - start_sec) * (i + 0.5) / num_frames
            frame_index = min(int(requested * fps), int(count) - 1)
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                raise ValueError("frame decode failed")
            height, width = frame.shape[:2]
            factor = min(1, 1024 / max(height, width))
            if factor < 1:
                frame = cv2.resize(frame, (int(width * factor), int(height * factor)))
            ok, encoded = cv2.imencode(".png", frame)
            if not ok:
                raise ValueError("frame encoding failed")
            timestamp = frame_index / fps
            frame_ids.append(store.add_bytes(encoded.tobytes(), ".png", {
                "parent": asset_id, "timestamp_sec": timestamp, "frame_index": frame_index,
                "timestamp_method": "frame_index / nominal_fps; VFR requires ffmpeg PTS validation"}))
            timestamps.append(timestamp)
    finally:
        capture.release()
    return {"asset_ids": frame_ids, "timestamps_sec": timestamps, "source": asset_id}
