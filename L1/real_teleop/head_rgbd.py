"""Capture native Femto Bolt depth and MJPEG from a single SDK frameset."""
from collections import deque
import json
import os
from pathlib import Path
import sys
import time

from rgb_capture import CAMERAS

def record(directory):
    # Keep the SDK and depth engine isolated from the ROS supervisor.
    import cv2
    import numpy as np
    sys.path.insert(0, '/home/ROBOT_USER/FYP/orbbec-depth/packages')
    os.environ.setdefault('EGL_PLATFORM', 'surfaceless')
    os.chdir(directory)
    from pyorbbecsdk import Context, Pipeline, Config, OBFormat, OBSensorType
    ctx = Context()
    device = ctx.query_devices().get_device_by_serial_number(CAMERAS['head'][0])
    pipe = Pipeline(device)
    cfg = Config()
    for sensor,w,h,fmt in [(OBSensorType.COLOR_SENSOR,1280,720,OBFormat.MJPG),
                           (OBSensorType.DEPTH_SENSOR,640,576,OBFormat.Y16)]:
        cfg.enable_stream(pipe.get_stream_profile_list(sensor).get_video_stream_profile(w,h,fmt,30))
    pipe.enable_frame_sync()
    pipe.start(cfg)
    ring = deque()
    deadline = time.monotonic()+15
    try:
        while True:
            frames = pipe.wait_for_frames(500)
            if time.monotonic() > deadline:
                raise RuntimeError('未收到时间有效的头部 RGB-D 帧组')
            if not frames:
                continue
            color, depth = frames.get_color_frame(), frames.get_depth_frame()
            if not color or not depth:
                continue
            # Both exposures use the same device clock. Anchor the pair using
            # the SDK color host timestamp, avoiding depth-engine processing delay.
            color_us, depth_us = color.get_timestamp_us(), depth.get_timestamp_us()
            if abs(depth_us-color_us) > 33_334:
                continue
            now = time.monotonic_ns()
            stamp = color.get_system_timestamp_us()*1000 - (time.time_ns()-now)
            depth_stamp = stamp + (depth_us-color_us)*1000
            if not 0 <= now-stamp <= 450_000_000:
                continue
            scale = float(depth.get_depth_scale())
            pixels = np.frombuffer(depth.get_data(), dtype='<u2').reshape(576,640)
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError('无效深度单位')
            if not cv2.imwrite(f'{stamp}.png', pixels, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError('深度 PNG 写入失败')
            Path(f'{stamp}.json').write_text(json.dumps([depth_stamp, scale]))
            Path('color.tmp').write_bytes(bytes(color.get_data()))
            os.replace('color.tmp', f'{stamp}.jpg')
            deadline = time.monotonic()+3
            ring.append(stamp)
            if len(ring)>90:
                old=ring.popleft()
                for suffix in ('.jpg','.png','.json'):
                    Path(f'{old}{suffix}').unlink()
    finally:
        pipe.stop()
