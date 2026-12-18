"""Turn a TeslaCam event folder (6 x 1-min MP4s per clip, firmware 2025.44.25+ with SEI metadata) into the
layout rv/data/tesla_log.py reads: videos/metadata.jsonl, videos/<clip>/<cam>.mp4, data/camera_frames.parquet,
data/telemetry.parquet. The source folder is only read; the clips are copied.

  python scripts/teslacam_to_rv.py "/path/to/TeslaCam/SavedClips/<event>" /path/to/teslacam_converted --end event --seconds 30
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import struct
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CAMS = ("front", "left_pillar", "right_pillar", "left_repeater", "right_repeater", "back")
# SeiMetadata fields (teslamotors/dashcam dashcam.proto): pose inputs + the driver / Autopilot state for overlays
WANT = {2: "gear_state", 3: "frame_seq_no", 4: "vehicle_speed_mps", 5: "accelerator_pedal_position",
        6: "steering_wheel_angle", 7: "blinker_on_left", 8: "blinker_on_right", 9: "brake_applied",
        10: "autopilot_state", 11: "latitude_deg", 12: "longitude_deg", 13: "heading_deg"}


def _varint(b: bytes, i: int) -> tuple[int, int]:
    v = s = 0
    while True:
        c = b[i]; i += 1
        v |= (c & 0x7F) << s; s += 7
        if c < 0x80:
            return v, i


def decode_sei(buf: bytes) -> dict | None:
    """Minimal protobuf reader for the three fields above; None if the bytes are not a SeiMetadata."""
    out, i = {}, 0
    try:
        while i < len(buf):
            key, i = _varint(buf, i)
            f, wt = key >> 3, key & 7
            if wt == 0:
                v, i = _varint(buf, i)
            elif wt == 1:
                v = struct.unpack_from("<d", buf, i)[0]; i += 8
            elif wt == 5:
                v = struct.unpack_from("<f", buf, i)[0]; i += 4
            elif wt == 2:
                n, i = _varint(buf, i); i += n; continue
            else:
                return None
            if f in WANT:
                out[WANT[f]] = v
    except (IndexError, struct.error):
        return None
    return out if "frame_seq_no" in out else None


def _unescape(d: bytes) -> bytes:  # strip H.264 emulation-prevention bytes (00 00 03)
    return d.replace(b"\x00\x00\x03", b"\x00\x00")


def sei_per_frame(path: Path) -> list[dict]:
    """One SEI dict per video frame, in file order (same walk as teslamotors/dashcam sei_extractor.py)."""
    data = path.read_bytes()
    i = 0
    while True:  # find mdat
        size, typ = struct.unpack_from(">I4s", data, i)
        hdr = 8
        if size == 1:
            size, hdr = struct.unpack_from(">Q", data, i + 8)[0], 16
        if typ == b"mdat":
            start, end = i + hdr, (i + size if size else len(data))
            break
        i += size
    out, i = [], start
    while i + 4 <= end:
        n = struct.unpack_from(">I", data, i)[0]; i += 4
        nal = data[i:i + n]; i += n
        if len(nal) < 2 or (nal[0] & 0x1F) != 6 or nal[1] != 5:
            continue
        j = 3  # payload after the 0x42... padding and the 0x69 marker; drop the trailing stop bit byte
        while j < len(nal) - 1 and nal[j] == 0x42:
            j += 1
        if nal[j] != 0x69:
            continue
        m = decode_sei(_unescape(nal[j + 1:-1]))
        if m:
            out.append(m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("event_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--end", default="event", help="'event' (event.json timestamp) or YYYY-MM-DDTHH:MM:SS")
    ap.add_argument("--seconds", type=float, default=30.0)
    a = ap.parse_args()
    src, dst = Path(a.event_dir), Path(a.out_dir)
    end = datetime.fromisoformat(json.load(open(src / "event.json"))["timestamp"] if a.end == "event" else a.end)
    start = end - timedelta(seconds=a.seconds)

    clips = sorted({m.group(1) for p in src.glob("*-front.mp4") if (m := re.match(r"(.+)-front\.mp4$", p.name))})
    when = {c: datetime.strptime(c, "%Y-%m-%d_%H-%M-%S") for c in clips}
    # a clip covers [its start, next clip's start); keep the ones overlapping the window
    keep = [c for k, c in enumerate(clips)
            if when[c] < end and (k + 1 == len(clips) or when[clips[k + 1]] > start)]
    print("clips:", keep, "window:", start.time(), "->", end.time())

    frames, tel, meta = [], [], []
    for c in keep:
        (dst / "videos" / c).mkdir(parents=True, exist_ok=True)
        for cam in CAMS:
            p = src / f"{c}-{cam}.mp4"
            sei = sei_per_frame(p)
            cap = cv2.VideoCapture(str(p))
            nf, w, h = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            assert sei, f"no SEI metadata in {p.name}: needs firmware 2025.44.25+ and the car driving"
            assert abs(len(sei) - nf) <= 2, f"{p.name}: {len(sei)} SEI vs {nf} frames, frame mapping would be off"
            shutil.copy2(p, dst / "videos" / c / f"{cam}.mp4")
            meta.append({"clip_id": c, "camera": cam, "width": w, "height": h})
            # wall time per frame: clip start + frame counter (36 Hz) since the clip's first frame;
            # shortcut: the clip name is only to the second, so the window edges are +-1 s
            for fi, m in enumerate(sei[:nf]):
                t = when[c] + timedelta(seconds=(m["frame_seq_no"] - sei[0]["frame_seq_no"]) / 36.0)
                if start <= t <= end:
                    frames.append({"camera": cam, "frame_seq_no": int(m["frame_seq_no"]), "clip_id": c, "frame_index": fi})
                    if cam == "front":
                        tel.append({k: m.get(k, np.nan) for k in WANT.values()})

    f = pd.DataFrame(frames)
    # keep only moments every camera has (the harness needs all six)
    common = set.intersection(*(set(g.frame_seq_no) for _, g in f.groupby("camera")))
    f = f[f.frame_seq_no.isin(common)]
    t = pd.DataFrame(tel).drop_duplicates("frame_seq_no").sort_values("frame_seq_no")
    t = t[t.frame_seq_no.isin(common)].reset_index(drop=True)
    for k in ("gear_state", "accelerator_pedal_position", "steering_wheel_angle", "blinker_on_left", "blinker_on_right",
              "brake_applied", "autopilot_state"):  # proto3 leaves zero / false fields out of the message
        t[k] = t[k].fillna(0) if k in t else 0
    t["heading_deg"] = t.heading_deg.ffill().bfill()
    t["vehicle_speed_mps"] = t.vehicle_speed_mps.ffill().bfill()
    # loader wants a compass-style cumulative heading (clockwise positive), relative to the start
    t["heading_change_deg"] = np.rad2deg(np.unwrap(np.deg2rad(t.heading_deg.values)))
    t["heading_change_deg"] -= t.heading_change_deg.iloc[0]
    (dst / "data").mkdir(parents=True, exist_ok=True)
    f.to_parquet(dst / "data" / "camera_frames.parquet")
    t.to_parquet(dst / "data" / "telemetry.parquet")
    with open(dst / "videos" / "metadata.jsonl", "w") as fp:
        fp.writelines(json.dumps(m) + "\n" for m in meta)
    seq = t.frame_seq_no.values
    print(f"{len(common)} shared frames, {(seq[-1] - seq[0]) / 36:.1f} s by frame counter, "
          f"speed {t.vehicle_speed_mps.min():.1f}-{t.vehicle_speed_mps.max():.1f} m/s, "
          f"heading change {t.heading_change_deg.min():.1f}..{t.heading_change_deg.max():.1f} deg -> {dst}")


if __name__ == "__main__":
    main()
