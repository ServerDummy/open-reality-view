# Tesla dashcam on Windows (RTX laptop, 12 GB)

Turn a TeslaCam event (the clips the car saves to USB) into a 3D world and a chase-cam video, on a
Windows laptop with a 12 GB RTX GPU.

## Setup

Run in Git Bash or PowerShell from the repo root:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
uv pip install --python .venv/Scripts/python.exe triton-windows   # Difix needs Triton
```

- Set `RV_GPU_MEM_FRAC=0.95` so the memory guard lets the pipeline use most of the 12 GB (the default of
  0.55 is tuned for a 128 GB machine).
- Optional: install the CUDA toolkit (matching cu130) to build the custom kernels. The pipeline runs without it.
- The video writer tries NVENC and falls back to libx264 when the NVIDIA driver is too old.

## 1. Convert a TeslaCam event

```bash
python scripts/teslacam_to_rv.py "<TeslaCam event folder>" <out_dir> --end event --seconds 30
```

This copies the clips into the layout `rv/data/tesla_log.py` reads and pulls the SEI telemetry out of the
video (speed, steering, pedals, blinkers, Autopilot state). `--end` is `event` (the time in `event.json`) or
`YYYY-MM-DDTHH:MM:SS`. `--seconds` is how far back from that point to take.

## 2. Capture a world

```bash
python scripts/run_live.py --config configs/tesla_world_full.yaml --headless --log_path <out_dir> --save_world <world_dir>
```

## 3. Render a video

```bash
python scripts/render_world_video.py --world <world_dir> --photo_log <out_dir> --geo3d --bowl_r 80 --overlay --car_paint 0.10,0.24,0.58 --out out.mp4
```

- `--photo_log` projects the real camera photos onto the scene.
- `--geo3d` uses the 3D geometry with a bowl as the backdrop. `--bowl_only` uses only the bowl
  (surround-view style). `--hybrid` blends the two.
- `--overlay` draws the driven path and a HUD (speed, steering, pedals, Autopilot state).
- `--car_paint r,g,b` sets the colour of your own car (values from 0 to 1).
- `--fps` (default 36), `--width` (default 1920), `--frames N` (renders only N frames, for a quick test).

## Known limitations

- Depth from cameras alone is sparse at highway speed, so the 3D geometry has gaps.
- Distant scenery is not reconstructed. It is a photo painted on the backdrop bowl (`--bowl_r`).
