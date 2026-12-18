"""Video writer: pipes frames to ffmpeg using the GPU encoder when available (NVENC on NVIDIA / DGX Spark,
VideoToolbox on Mac), else libx264, else OpenCV mp4v. H.264 output plays everywhere (chat, browsers)."""

from __future__ import annotations

import shutil
import subprocess

import cv2
import numpy as np


def _encoders() -> str:
    try:
        return subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return ""


def _nvenc_works() -> bool:
    """Listed is not usable: an older driver than ffmpeg's NVENC API fails at open, so try one tiny frame."""
    try:
        return subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=s=256x256:d=0.1",
                               "-frames:v", "1", "-c:v", "h264_nvenc", "-f", "null", "-"],
                              capture_output=True, timeout=20).returncode == 0
    except Exception:
        return False


class VideoWriter:
    def __init__(self, path: str, fps: float, size: tuple[int, int], prefer: str = "auto"):
        self.size = size
        self.proc = None
        self.cv = None
        if shutil.which("ffmpeg"):
            enc = _encoders()
            if prefer in ("auto", "nvenc") and "h264_nvenc" in enc and _nvenc_works():
                codec = ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "20"]
            elif prefer in ("auto", "videotoolbox") and "h264_videotoolbox" in enc:
                codec = ["-c:v", "h264_videotoolbox", "-q:v", "65"]
            else:
                codec = ["-c:v", "libx264", "-preset", "medium", "-crf", "20"]
            self.codec = codec[1]
            self.proc = subprocess.Popen(
                ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
                 "-r", f"{fps}", "-i", "-", *codec, "-pix_fmt", "yuv420p", "-movflags", "+faststart", path],
                stdin=subprocess.PIPE)
        else:
            self.codec = "mp4v"
            self.cv = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, frame_bgr: np.ndarray) -> None:
        if self.proc is not None:
            self.proc.stdin.write(np.ascontiguousarray(frame_bgr).tobytes())
        else:
            self.cv.write(frame_bgr)

    def release(self) -> None:
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait()
        elif self.cv is not None:
            self.cv.release()
