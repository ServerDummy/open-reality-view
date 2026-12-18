# Open Reality View

An independent research project inspired by Tesla's Reality View: a car's surround cameras go in as a stream, and a photorealistic
third-person view of the car and its surroundings comes out, from a virtual camera that no physical camera occupies.
Moving cars, trucks and pedestrians are part of the scene.

> **This is not Tesla's method.** The project is inspired by the Reality View feature Tesla released, and it is a
> fun, independent attempt to build something similar from public information. Tesla has described its version as
> a generative model that paints the view directly; this project instead builds an explicit 3D world and renders
> it. I made it to try the idea out myself and to be able to apply it to other robotics applications.

> **Research and non-commercial use only.** The code is under the
> [PolyForm Noncommercial License 1.0.0](LICENSE); commercial use needs a separate licence from the author.
> The pipeline also downloads pretrained models and a dataset that are themselves limited to research or
> non-commercial use. Read [`THIRD_PARTY.md`](THIRD_PARTY.md) before using any output.

![The generated view while driving](docs/reference/drive.gif)

![Graffiti street](docs/reference/current_wynwood.jpg)

| Miami boulevard | Turn at a crossing |
| --- | --- |
| ![Miami](docs/reference/current_miami.jpg) | ![Turn](docs/reference/current_turn.jpg) |

Scenes from the Argoverse 2 Sensor Dataset, © 2021 Argo AI, LLC,
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The strip on the right and below shows the
seven input cameras; the large picture is the generated view.

## What it does

- **Causal.** Each output frame uses only camera frames that already exist at that moment. The replay harness
  raises an error on any read ahead in time.
- **A real 3D world underneath.** A streaming Gaussian map is built on the GPU while driving, so buildings, road
  markings and parked cars hold their shape when the camera moves.
- **Moving objects.** Tracked objects are stored in their own frame and carried along, without trails.
- **Free camera.** Follow, orbit, front and top-down views; a browser viewer lets you fly around a saved drive.
- **Honest limits.** See [Limitations](#limitations): this is an offline-quality mode at about 0.2 frames per
  second, and it uses LiDAR depth and dataset boxes as stand-ins for a camera-only model.

## How it works

![Pipeline overview](docs/reference/pipeline_overview.png)

The full diagram, with every step and the file that implements it, is in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Requirements

- Python 3.12 and `ffmpeg`.
- About 5 GB of disk for one clip and the model weights; a saved world for the viewer takes 14 to 19 GB per
  16-second clip.
- Any of: an NVIDIA GPU with CUDA, an Apple Silicon Mac, or just a CPU. The device is picked automatically
  (CUDA, then Apple GPU, then CPU); `RV_DEVICE=cpu` forces one.

| Hardware | Settings | What was verified |
| --- | --- | --- |
| NVIDIA GPU | `configs/reality_view_av2.yaml` (full quality) | Full tour renders on a DGX Spark (ARM64, 128 GB unified memory), 30 to 50 minutes per clip, including one from a fresh clone and a fresh environment. Peak memory was roughly 55 to 60 GB (system and GPU memory are shared on that machine). On a GPU with less memory use the light settings; no other GPU has been tested. |
| CPU only | `configs/reality_view_av2_light.yaml` | A short run on a 20-core ARM CPU: about 4 seconds per tick, so roughly 20 to 25 minutes per clip at that rate. Full-quality settings are not practical on CPU. |
| Apple Silicon | `configs/reality_view_av2_light.yaml` | Not tested with the current settings. The project started on a MacBook and the Metal code paths are still in place, but the pipeline has changed a lot since. Reports are welcome. |

The light settings use a smaller picture, coarser sampling, the small depth model and no repair pass, so the
result is rougher: small gaps stay open and thinly seen surfaces are noisier.

## Install

```bash
git clone https://github.com/niconielsen32/open-reality-view.git && cd open-reality-view
curl -LsSf https://astral.sh/uv/install.sh | sh          # or use any Python 3.12 environment
uv venv --python 3.12 .venv
# PyTorch for your platform first (example: CUDA 13 wheels, which the DGX Spark needs)
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -c "import torch; print(torch.cuda.is_available())"
```

Platform notes: [`docs/setup_spark.md`](docs/setup_spark.md), [`docs/setup_mac.md`](docs/setup_mac.md).
Tesla dashcam footage on a Windows laptop: [`docs/tesla_dashcam_windows.md`](docs/tesla_dashcam_windows.md).

## Get the data

The demo clips are logs of the [Argoverse 2 Sensor Dataset](https://www.argoverse.org/av2.html) (validation
split). They sit in a public bucket; no account is needed. By downloading you accept the
[Argoverse terms of use](https://www.argoverse.org/about.html#terms-of-use) (CC BY-NC-SA 4.0, non-commercial).

```bash
./scripts/download_av2_log.sh d5fa4d54-74ba-369c-a758-636441ad7f07      # about 0.8 GB into ~/data/av2
```

| Clip | Log ID | What is in it |
| --- | --- | --- |
| Graffiti street | `d5fa4d54-74ba-369c-a758-636441ad7f07` | Narrow street, parked cars, pedestrians |
| Miami boulevard | `0b86f508-5df9-4a46-bc59-5b9536dbde9f` | Wide road, dense traffic, box trucks |
| Bus clip | `bf382949-3515-3c16-b505-319442937a43` | 208 m drive at dusk, oncoming traffic |
| Turn clip | `a7636fca-4d9e-3052-bef2-af0ce5d1df74` | 119° turn at a crossing, truck and van crossing |

Any other Argoverse 2 Sensor log works the same way. List them with
`s5cmd --no-sign-request ls "s3://argoverse/datasets/av2/sensor/val/"`.

## Run

One command downloads the clip if it is missing and renders the camera tour:

```bash
./scripts/run_demo.sh d5fa4d54-74ba-369c-a758-636441ad7f07
```

The same thing by hand:

```bash
.venv/bin/python scripts/run_live.py --config configs/reality_view_av2.yaml \
    --log_path ~/data/av2/d5fa4d54-74ba-369c-a758-636441ad7f07 --headless --tour --name demo
```

- **First run:** two pretrained models are downloaded from Hugging Face (Depth Anything V2 Large and NVIDIA
  Difix, a few GB). Their licences are in [`THIRD_PARTY.md`](THIRD_PARTY.md).
- **Output:** `runs/<date>_<name>/` holds `demo.mp4`, a snapshot every 10 ticks, `metrics.json` with per-stage
  timings, the config used and the log.
- **Duration:** about 25 minutes for a 16-second clip on a DGX Spark.

On a laptop or without a GPU, use the light settings (add `max_ticks: 40` to the config for a first two-second test):

```bash
.venv/bin/python scripts/run_live.py --config configs/reality_view_av2_light.yaml \
    --log_path ~/data/av2/d5fa4d54-74ba-369c-a758-636441ad7f07 --headless --tour --name light
```

Useful switches:

| Switch | Effect |
| --- | --- |
| `--tour` | Camera tour: follow from behind, full orbit, then from the front |
| `--drone` | One slow rising arc around the car |
| `--azimuth 40`, `--orbit_dps 22` | Fixed orbit angle, or a steady fly-around |
| `--save_world DIR` | Also save the 3D world for the viewer, and the full map of the drive |
| `RV_DEPTH_CACHE=DIR` | Cache depth-model outputs on disk; repeat runs of a clip get much faster |
| `RV_GPU_MEM_FRAC=0.5` | Cap GPU memory use (fraction of the device) |
| `RV_DEVICE=cpu` | Force a device (`cpu`, `mps`, `cuda`) instead of the automatic choice |
| `RV_DUTY=0.5` | Throttle GPU load, for machines that run hot |

Without `--headless` a window opens; keys: `a/d` orbit, `w/s` height, `z/x` distance, `t` top-down, `r` reset,
`q` quit.

## Fly around a drive in the browser

```bash
./scripts/run_demo.sh d5fa4d54-74ba-369c-a758-636441ad7f07 --save_world ~/data/worlds/wynwood
.venv/bin/python scripts/world_viewer.py --world ~/data/worlds/wynwood --port 8765
# open http://<machine>:8765
```

![Browser viewer](docs/reference/viewer.jpg)

Drag to orbit and change height, wheel for distance, right-drag or shift-drag to move the look-at point. Space
plays and pauses, left and right step one frame, `r` resets the camera. The viewer shows the 3D world without the
repair pass, so it looks rougher than the video. A link can open a given moment and view, for example
`http://<machine>:8765/?i=200&az=215&h=9&d=20` (frame, orbit angle in degrees, height and distance in metres).

## The full 3D map of a drive

With `--save_world`, everything the car has passed is kept as one map (`world_map.npz` in the world folder), not
only what is within range of the car. Points that leave the live map are handed to a background thread, so the
live loop does not slow down.

![Full map of the Miami drive, seen from above](docs/reference/full_map.jpg)

```bash
# drone fly-through of the saved map: low along the route, then a circle over the whole map
.venv/bin/python scripts/fly_map.py --world ~/data/worlds/wynwood --out wynwood_map.mp4
# standard Gaussian-splat .ply for splat viewers and game engines
.venv/bin/python scripts/export_world.py --world ~/data/worlds/wynwood --out wynwood.ply --voxel 0.05 --recenter
```

- **In the browser viewer:** the "Full map" button (or `m`) switches between the live map and the full map; the
  camera can go up to 250 m high and 400 m out.
- **Parked vehicles** are restored from the per-tick vehicle layer the first time the map is loaded (about a
  minute, cached as `world_parked.npz`).
- **Size:** a 16-second drive is 40 to 45 million points; at 5 cm the export is about 15 million Gaussians and 1 GB.
- **Limits:** the road and what faces it are dense. Surfaces more than about 40 m to the side, roofs and anything
  the cameras never saw are thin or missing, and there is no repair pass on this view.
- **Hot or shared machines:** `--frames_dir DIR` makes the fly-through resumable, `RV_PAUSE_ABOVE_C=84` pauses it
  while the board is hotter than that.

## Check a result

```bash
.venv/bin/python -m pytest -q                              # causality, map, backend parity
.venv/bin/python scripts/video_check.py runs/<run>         # share of pixels that pop between frames
```

`video_check.py` reports popping for the far and near half of the view and writes zoomed sheets of consecutive
frames into the run folder.

## Repository layout

```
rv/data        causal replay harness, Argoverse 2 and Tesla loaders
rv/splat       geometry sources, streaming Gaussian map, rasterisers
rv/encoder     depth-model fusion, own geometry nets
rv/compose     fill, sky, own car, vehicle completion, temporal history
rv/generator   repair pass wrappers and our own model experiments
rv/runtime     device selection, profiler, memory guard, video writer
scripts        run_live.py, run_demo.sh, world_viewer.py, fly_map.py, export_world.py, video_check.py, training and diagnostics
configs        reality_view_av2.yaml (current best), live_hd.yaml (older real-time mode), Tesla camera-only settings
docs           ARCHITECTURE.md, DESIGN.md, EXPERIMENTS.md (every experiment and its verdict), STATUS.md, setup notes
```

## Licence-clean pipeline

`configs/reality_view_pandaset.yaml` runs on PandaSet (CC BY 4.0) with Depth Anything V2 Small (Apache-2.0) and
**RV-Fix**, our own repair model (Wan 2.1 1.3B, Apache-2.0, plus our LoRA) in place of NVIDIA Difix. No
research-only or non-commercial part is involved. How to get the data, make the training pairs, train and run:
[`docs/open_pipeline.md`](docs/open_pipeline.md). The trained weights are not published yet.

## Limitations

- **Speed.** About 0.2 frames per second with every step on. The target is 18 Hz; that needs our own learned
  models in place of the heavy steps.
- **LiDAR and boxes.** Depth comes from LiDAR where it has returns, and moving objects come from the dataset's
  3D boxes. Both are stand-ins for a camera-only predictor. The camera-only path on Tesla footage
  ([`docs/tesla.md`](docs/tesla.md)) is clearly rougher.
- **Horizon.** The map reaches 220 m where the LiDAR has returns; beyond that, and where it has none, the road
  continues as a flat fill up to the sky.
- **Glass and outlines.** Glass fronts are speckled and car outlines are fuzzy in places.
- **Flicker.** Thinly observed far surfaces still change from frame to frame.
- **Pretrained parts.** The repair pass and the depth model are third-party research models
  ([`THIRD_PARTY.md`](THIRD_PARTY.md)).

Every experiment, including the ones that failed, is logged in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

## Background

The design guide in [`docs/DESIGN.md`](docs/DESIGN.md) covers what is publicly known about Tesla's system, the research it
builds on, and the phased plan toward a camera-only, real-time version.

## Licence and citation

- Code: [PolyForm Noncommercial 1.0.0](LICENSE). For commercial use, open an issue to ask for a licence.
- Models and data: their own terms, summarised in [`THIRD_PARTY.md`](THIRD_PARTY.md).
- This project is independent research. It is not affiliated with or endorsed by Tesla, Argo AI, NVIDIA or any
  other company named here; "Reality View" is the name of Tesla's feature.
