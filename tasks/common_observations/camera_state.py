# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0
"""
camera state (RGB + front depth to SHM)
"""

from __future__ import annotations
from typing import TYPE_CHECKING
import torch, sys, os, threading, queue
import numpy as np

# add project root so shared memory tools can be imported
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from image_server.shared_memory_utils import MultiImageWriter, FrontDepthWriter

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

# --- global writers ---
_multi_rgb_writer = MultiImageWriter()                     # concatenated head/left/right RGB
_front_depth_writer = FrontDepthWriter(encoding="16UC1")  # front depth in meters

def set_writer_options(enable_jpeg: bool = False, jpeg_quality: int = 85, skip_cvtcolor: bool = False):
    try:
        _multi_rgb_writer.set_options(enable_jpeg=enable_jpeg, jpeg_quality=jpeg_quality, skip_cvtcolor=skip_cvtcolor)
        print(f"[camera_state] RGB writer options: jpeg={enable_jpeg}, quality={jpeg_quality}, skip_cvtcolor={skip_cvtcolor}")
    except Exception as e:
        print(f"[camera_state] failed to set writer options: {e}")

# --- small runtime cache ---
_camera_cache = {
    'available_cameras': None,
    'camera_keys': None,
    'last_scene_id': None,
    'frame_step': 0,
    'write_interval_steps': 2,  # write every N sim steps
    'front_depth_key': None,    # resolved depth key for front cam
}

_return_placeholder = None
_async_queue = None
_async_thread = None
_async_started = False

def _async_writer_loop(q: "queue.Queue", rgb_writer: MultiImageWriter, depth_writer: FrontDepthWriter):
    while True:
        try:
            item = q.get()
            if item is None:
                break
            # item: {'rgb_images': dict[str,np.ndarray], 'depth': np.ndarray|None}
            rgb_imgs = item.get("rgb_images")
            if rgb_imgs:
                rgb_writer.write_images(rgb_imgs)
            depth_img = item.get("depth")
            if depth_img is not None:
                depth_writer.write(depth_img)
        except Exception as e:
            print(f"[camera_state] Async writer error: {e}")

def _ensure_async_started():
    global _async_started, _async_queue, _async_thread
    if not _async_started:
        _async_queue = queue.Queue(maxsize=1)
        _async_thread = threading.Thread(
            target=_async_writer_loop,
            args=(_async_queue, _multi_rgb_writer, _front_depth_writer),
            daemon=True,
        )
        _async_thread.start()
        _async_started = True

def _to_numpy_cpu(arr: torch.Tensor) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        if arr.device.type != 'cpu':
            arr = arr.cpu()
        return arr.numpy()
    return np.asarray(arr)

def _resolve_front_depth_key(front_sensor) -> str | None:
    """Pick the first available depth-like key for this build."""
    if not hasattr(front_sensor, "data") or not hasattr(front_sensor.data, "output"):
        return None
    keys = list(front_sensor.data.output.keys())
    # preferred order
    for k in ("distance_to_image_plane", "depth", "distance_to_camera"):
        if k in keys:
            return k
    # last resort: any float single-channel 2D tensor
    for k in keys:
        v = front_sensor.data.output.get(k, None)
        if isinstance(v, torch.Tensor):
            # expect [B,H,W] or [B,H,W,1] float types
            if v.ndim in (3, 4) and v.dtype in (torch.float16, torch.float32, torch.float64):
                return k
    return None

def get_camera_image(env: ManagerBasedRLEnv) -> dict:
    """Grab RGB (front/left/right) and front depth, push to SHM asynchronously."""
    global _return_placeholder
    if _return_placeholder is None:
        _return_placeholder = torch.zeros((1, 480, 640, 3))

    # cadence
    _camera_cache['frame_step'] = (_camera_cache['frame_step'] + 1) % max(1, _camera_cache['write_interval_steps'])

    # scene / sensor discovery
    scene_id = id(env.scene)
    if _camera_cache['last_scene_id'] != scene_id:
        if hasattr(env.scene, "keys"):
            _camera_cache['camera_keys'] = list(env.scene.keys())
        else:
            _camera_cache['camera_keys'] = []
        _camera_cache['available_cameras'] = [name for name in _camera_cache['camera_keys'] if "camera" in name.lower()]
        _camera_cache['last_scene_id'] = scene_id
        _camera_cache['front_depth_key'] = None  # re-resolve on new scene

    # optionally tick sensors (same cadence as writer)
    if _camera_cache['frame_step'] == 0:
        try:
            dt = getattr(env, 'physics_dt', 0.02)
            if hasattr(env.scene, 'sensors') and env.scene.sensors:
                for sensor in env.scene.sensors.values():
                    try:
                        sensor.update(dt, force_recompute=False)
                    except Exception:
                        pass
        except Exception:
            pass

    # --- pull RGBs ---
    images: dict[str, np.ndarray] = {}
    camera_keys = _camera_cache['camera_keys'] or []

    def _fetch_rgb(name: str) -> np.ndarray | None:
        if name not in camera_keys:
            return None
        try:
            rgb = env.scene[name].data.output["rgb"][0]  # [B,H,W,3] uint8
            np_img = _to_numpy_cpu(rgb)
            # ensure contiguous HWC uint8
            if np_img.dtype != np.uint8:
                np_img = np_img.astype(np.uint8, copy=False)
            return np.ascontiguousarray(np_img)
        except Exception:
            return None

    # standard names
    head_np = _fetch_rgb("front_camera")
    if head_np is not None:
        images["head"] = head_np
    left_np = _fetch_rgb("left_wrist_camera")
    if left_np is not None:
        images["left"] = left_np
    right_np = _fetch_rgb("right_wrist_camera")
    if right_np is not None:
        images["right"] = right_np

    # fallback: take first three cameras as head/left/right
    if not images:
        avail = _camera_cache['available_cameras'] or []
        if avail:
            print(f"[camera_state] No standard cameras found. Using: {avail[:3]}")
        for i, cam_name in enumerate(avail[:3]):
            try:
                rgb = env.scene[cam_name].data.output["rgb"][0]
                np_img = _to_numpy_cpu(rgb).astype(np.uint8, copy=False)
                np_img = np.ascontiguousarray(np_img)
                if i == 0:
                    images["head"] = np_img
                elif i == 1:
                    images["left"] = np_img
                elif i == 2:
                    images["right"] = np_img
            except Exception:
                pass

    # --- pull front depth (meters) ---
    depth_np: np.ndarray | None = None
    if "front_camera" in camera_keys:
        front_sensor = env.scene["front_camera"]
        # resolve depth key once
        if _camera_cache['front_depth_key'] is None:
            _camera_cache['front_depth_key'] = _resolve_front_depth_key(front_sensor)
            print(f"[camera_state] resolved front depth key: {_camera_cache['front_depth_key']}")
        k = _camera_cache['front_depth_key']
        if k is not None:
            try:
                d = front_sensor.data.output[k][0]  # [B,H,W] or [B,H,W,1]
                d_np = _to_numpy_cpu(d)
                # Squeeze trailing channel if present
                if d_np.ndim == 4 and d_np.shape[-1] == 1:
                    d_np = d_np[..., 0]
                # ensure float32 meters (FrontDepthWriter set to 32FC1)
                if d_np.dtype != np.float32:
                    d_np = d_np.astype(np.float32, copy=False)
                depth_np = np.ascontiguousarray(d_np)
            except Exception:
                pass

    # --- enqueue (RGB + depth) to async writer on cadence ---
    if _camera_cache['frame_step'] == 0 and (images or depth_np is not None):
        _ensure_async_started()
        try:
            if _async_queue.full():
                _async_queue.get_nowait()
            _async_queue.put_nowait({"rgb_images": images if images else None, "depth": depth_np})
        except Exception:
            pass
    elif not images:
        # only warn if absolutely nothing found
        print("[camera_state] No camera images found in the environment")

    # return placeholder (keeps your observation API unchanged)
    return _return_placeholder
