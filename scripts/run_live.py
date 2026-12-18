#!/usr/bin/env python
"""Live Reality View loop: harness -> geometry source -> streaming Gaussian map -> chase-cam raster -> display.

  python scripts/run_live.py --config configs/phase1_live.yaml             # window
  python scripts/run_live.py --config configs/phase1_live.yaml --headless  # mp4 + metrics only
"""

from __future__ import annotations

import argparse
import os
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rv.compose.fill import contact_shadows, ground_fill  # noqa: E402
from rv.compose.background import background  # noqa: E402
from rv.compose.ego_car import build_ego_car  # noqa: E402
from rv.compose.projective_texture import TextureMemory, TextureViews, fill_sky, retexture  # noqa: E402
from rv.splat.stream_map import Gaussians  # noqa: E402
from rv.data.harness import ReplayHarness  # noqa: E402
from rv.geometry.camera import OrbitCamera, intrinsics_from_fov  # noqa: E402
from rv.geometry.se3 import se3_inv  # noqa: E402
from rv.runtime.device import pick_device  # noqa: E402
from rv.runtime.profiler import Profiler  # noqa: E402
from rv.runtime.video import VideoWriter  # noqa: E402
from rv.runtime.run_dir import load_config, make_run_dir, write_metrics  # noqa: E402
from rv.splat.oracle import LidarOracleSource  # noqa: E402
from rv.splat.raster_metal import render  # noqa: E402
from rv.splat.stream_map import StreamingGaussianMap  # noqa: E402
from rv.viz.live_view import compose  # noqa: E402


def main() -> None:
    import faulthandler
    import signal

    if hasattr(faulthandler, "register"): faulthandler.register(signal.SIGUSR1, all_threads=True)  # `kill -USR1 <pid>`: print every thread's stack (hangs)
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1_live.yaml")
    ap.add_argument("--log_path")
    ap.add_argument("--speed", type=float)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--no_record", action="store_true")
    ap.add_argument("--azimuth", type=float, help="fixed orbit azimuth (headless demos)")
    ap.add_argument("--sway_deg", type=float, default=0.0, help="follow cam swings +-sway_deg around the car (demo)")
    ap.add_argument("--sway_period", type=float, default=12.0, help="seconds per sway cycle")
    ap.add_argument("--orbit_dps", type=float, default=0.0, help="auto-orbit speed in deg/s (fly-around demos)")
    ap.add_argument("--name", default="live", help="run directory suffix")
    ap.add_argument("--save_world", help="save the 3D world for the interactive viewer (scripts/world_viewer.py): per-tick movers + ego pose, the static map at the end")
    ap.add_argument("--hold_out", help="comma list of cameras withheld from the map (training pairs for our own fixer)")
    ap.add_argument("--view_cam", help="render from this real camera's pose / intrinsics instead of the follow camera")
    ap.add_argument("--pairs", help="with --view_cam: save (render before the fixer, real photo) pairs here")
    ap.add_argument("--pairs_every", type=int, default=2)
    ap.add_argument("--pairs_shift", type=float, default=0.0,
                    help="with --view_cam and no --hold_out: render from the camera moved sideways by 1 m up to this many "
                         "metres, then warp the render back into the real camera. The photo is then an exact target")
    ap.add_argument("--pairs_lift", type=float, default=0.0,
                    help="like --pairs_shift, but the render camera is raised by 3 m up to this many metres, moved back and "
                         "pitched down (a follow-camera view): the warped render has the thin, dotted look of surfaces "
                         "seen from above")
    ap.add_argument("--pairs_from", type=int, default=20, help="first tick that saves a pair (the map needs a moment to fill)")
    ap.add_argument("--dump", help="save the pre-refine frame, depth, poses and boxes per tick (offline iteration)")
    ap.add_argument("--drone", action="store_true",
                    help="slow cinematic drone shot around the car: one eased ~140 deg arc over the clip, rising, "
                         "camera heading smoothed over seconds (turns never whip the view)")
    ap.add_argument("--tour", action="store_true",
                    help="demo camera tour: follow from behind (swaying), full 360 orbit, then from the front looking back")
    args = ap.parse_args()

    cfg = load_config(args.config, {"log_path": args.log_path, "speed": args.speed})
    run = make_run_dir(args.name, cfg)
    log = logging.getLogger("live")
    dev = pick_device()
    sync = {"mps": torch.mps.synchronize, "cuda": torch.cuda.synchronize}.get(dev.type)

    h = ReplayHarness(cfg["log_path"], rate_hz=cfg.get("rate_hz"), realtime=cfg.get("realtime", True),
                      max_skew_ms=cfg.get("max_skew_ms", 55.0), decode_scale=cfg.get("decode_scale", 4),
                      speed=cfg.get("speed", 1.0), max_ticks=cfg.get("max_ticks"),
                      start_s=cfg.get("start_s", 0.0))
    if cfg.get("geometry", "oracle") == "mapanything":  # cameras only: MapAnything joint multi-view metric (W59)
        from rv.splat.mapanything_source import MapAnythingSource

        source = MapAnythingSource(dev, cfg.get("ma_model", "facebook/map-anything-apache"), n_past=cfg.get("ma_past", 1),
                                   past_every=cfg.get("ma_past_every", 1), max_range_m=cfg.get("max_range_m", 80.0))
        source.change_detect = cfg.get("change_detect", False)
    elif cfg.get("geometry", "oracle") == "da3":  # cameras only: Depth Anything 3 multi-view (cameras x time)
        from rv.splat.da3_source import DA3Source

        source = DA3Source(dev, cfg.get("da3_model", "depth-anything/DA3NESTED-GIANT-LARGE"), stride=cfg.get("stride", 2),
                           max_range_m=cfg.get("max_range_m", 60.0), n_past=cfg.get("da3_past", 2),
                           past_every=cfg.get("da3_past_every", 1), res=cfg.get("da3_res", 504),
                           segment=cfg.get("da3_segment", False), icp=cfg.get("da3_icp", False))
        source.flat_road = cfg.get("flat_road", False)  # road pixels onto the ego ground plane (W40)
        source.mover_memory = cfg.get("da3_mover_memory", 0)
        source.change_detect = cfg.get("change_detect", False)
        source.class_movers = cfg.get("da3_class_movers", True)  # EoMT class list; False = change detection only  # mover masks of the last N updates (W41)
        source.edge_ratio = cfg.get("da3_edge_ratio", source.edge_ratio)
        source.conf_pct = cfg.get("da3_conf_pct", source.conf_pct)
        if cfg.get("tsdf", False):  # W42: fused depth (one consistent surface from all cameras / updates)
            from rv.splat.tsdf import RollingTSDF

            source.tsdf = RollingTSDF(dev, voxel=cfg.get("tsdf_voxel_m", 0.15), half_xy=cfg.get("tsdf_half_m", 60.0),
                                      min_w=cfg.get("tsdf_min_w", 0.5))
    elif cfg.get("geometry", "oracle") == "camera":  # cameras only (Tesla): AI depth + flat-road metric scale
        from rv.encoder.mono_fusion import MonoDepthFusion
        from rv.splat.camera_source import CameraOnlySource

        source = CameraOnlySource(dev, MonoDepthFusion(dev, cfg["depth_fusion"], cfg.get("depth_fusion_long_side", 1036)),
                                  stride=cfg.get("stride", 2), max_range_m=cfg.get("max_range_m", 80.0))
    elif cfg.get("geometry", "oracle") == "learned":  # photos only: our trained geometry net
        from rv.splat.learned_source import LearnedGeometrySource

        source = LearnedGeometrySource(dev, cfg["geometry_ckpt"], max_range_m=cfg.get("max_range_m", 80.0))
    else:
        fusion = None
        if cfg.get("depth_fusion"):  # dense pixel-level depth: AI depth model + LiDAR
            from rv.encoder.mono_fusion import MonoDepthFusion

            fusion = MonoDepthFusion(dev, cfg["depth_fusion"], cfg.get("depth_fusion_long_side", 1036))
        source = LidarOracleSource(h, dev, max_range_m=cfg.get("max_range_m", 80.0), stride=cfg.get("stride", 4),
                                   fusion=fusion)
        source.dense_movers = cfg.get("dense_movers", False)
        source.near_ground_m = cfg.get("near_ground_m", 0.0)
        source.harmonize = cfg.get("harmonize", False)
        source.harmonize_center = cfg.get("harmonize_center", False)
        source.harmonize_lum = cfg.get("harmonize_lum", False)  # r21
        source.edge_filter = float(cfg.get("depth_edge_filter", 0.0))  # r25
        source.glass_planes = float(cfg.get("glass_planes", 0.0))  # r32
        source.edge_filter_movers = bool(cfg.get("depth_edge_filter_movers", False))
        source.ego_body_mask = cfg.get("ego_body_mask", False)
        source.ego_shadow_pad = cfg.get("ego_shadow_pad_m", 0.0)
        source.ego_pad_fill = cfg.get("ego_pad_fill", 0.0)
        source.far_live_m = cfg.get("far_live_m", 0.0)
        source.far_ai_drop_m = cfg.get("far_ai_drop_m", 0.0)
        source.far_consensus_m = cfg.get("far_consensus_m", 0.0)
        source.far_consensus_hits = int(cfg.get("far_consensus_hits", 6))
        source.mover_soft_zone = cfg.get("mover_soft_zone_m", 0.0)
        source.sky_thin_filter = cfg.get("sky_thin_filter", False)
        source.occlusion_test = cfg.get("mover_occlusion_test", False)
        source.range_margin = cfg.get("mover_range_margin", 0.0)  # W70
        source.halo_filter = cfg.get("halo_filter", False)  # W70
        source.sky_from_depth = cfg.get("sky_from_depth", False)  # W71
        source.long_boxes = bool(cfg.get("completion_long_body", False))  # W70
        source.change_detect = cfg.get("change_detect", False)  # W47: movers = whatever moved into seen space
    gmap = StreamingGaussianMap(dev, voxel_m=cfg.get("voxel_m", 0.12), max_static=cfg.get("max_static", 2_000_000),
                                max_range_m=cfg.get("map_range_m", 100.0), max_age_s=cfg.get("max_age_s", 30.0),
                                fuse_min_obs=cfg.get("fuse_min_obs", 1), min_show=cfg.get("min_show", 1),
                                symmetry=cfg.get("symmetry", False), keep=cfg.get("map_keep", "newest"),
                                object_voxel_m=cfg.get("object_voxel_m", 0.06),
                                color_fuse=cfg.get("color_fuse", False),
                                min_neighbors=cfg.get("min_neighbors", 0), neighbor_cell_m=cfg.get("neighbor_cell_m", 0.25),
                                object_refresh_m=cfg.get("object_refresh_m", 0.0))
    gmap.shadow_free_ground = cfg.get("shadow_free_ground", False)
    gmap.ground_q_floor = float(cfg.get("ground_q_floor_m", 0.0))  # r19
    if args.save_world or cfg.get("world_archive", False):  # keep what leaves the live window: full map of the drive
        gmap.enable_archive()
    source.map_ref = gmap  # change detection (W47) compares new observations with the map built so far
    gmap.objects.keep_moving = cfg.get("object_keep_moving_s", 0.0)
    gmap.objects.keep_moving_min_len = float(cfg.get("object_keep_moving_min_len_m", 0.0))  # r24
    gmap.objects.keep_moving_long = float(cfg.get("object_keep_moving_long_s", 0.0))  # r27
    gmap.objects.keep_moving_long_len = float(cfg.get("object_keep_moving_long_len_m", 6.5))
    gmap.persist_s = cfg.get("persist_s", 0.0)
    gmap.lod = bool(cfg.get("map_lod", False))
    gmap.lod_max = int(cfg.get("map_lod_max", 6))
    gmap.freeze_m = cfg.get("map_freeze_m", 0.0)  # W70
    gmap.objects.ground_clear_m = cfg.get("object_ground_clear_m", 0.0)
    gmap.objects.fuzz_frac = cfg.get("object_fuzz_frac", 0.0)
    W, H = cfg.get("render_w", 720), cfg.get("render_h", 405)
    cam = OrbitCamera(hfov_deg=cfg.get("hfov_deg", 75.0))
    if args.azimuth is not None:
        cam.azimuth_deg = args.azimuth
    K = intrinsics_from_fov(W, H, cam.hfov_deg)
    K_t = torch.tensor(K, dtype=torch.float32, device=dev)
    painter, painter_mode, gen_cache = None, cfg.get("painter_mode", "fill"), None
    if cfg.get("painter_ckpt"):  # generator on top of the reconstruction
        import json as _json

        from rv.generator.painter import Painter

        pc = Path(cfg["painter_ckpt"]).expanduser()
        pcfg = _json.loads((pc.parent / "painter_cfg.json").read_text())
        painter = Painter(ch=tuple(pcfg["ch"])).to(dev)
        painter.load_state_dict(torch.load(pc, map_location=dev))
        painter = painter.eval().half()
    refiner = None
    if cfg.get("refine") == "difix":  # final pass: one-step render fixer (cleans splat artifacts, keeps content)
        from rv.generator.difix_refiner import DifixRefiner

        rw_, rh_ = cfg.get("refine_wh", [cfg.get("render_w", 1440), (cfg.get("render_h", 810) + 15) // 16 * 16])
        refiner = DifixRefiner(dev, width=rw_, height=rh_)
    elif cfg.get("refine") == "rvfixer":  # our own completer (difix_ref + our LoRA; views: render, real photo, own history)
        from rv.generator.rv_fixer import RVFixer

        rw_, rh_ = cfg.get("refine_wh", [1024, 576])
        refiner = RVFixer(dev, cfg["rvfixer_lora"], width=rw_, height=rh_)
    elif cfg.get("refine") == "rvfix":  # our own repair model on Wan 2.1 1.3B (Apache-2.0) + our LoRA
        from rv.generator.rv_fix import RVFixRefiner

        refiner = RVFixRefiner(dev, cfg["rvfix_ckpt"])
    elif cfg.get("refine") == "rvrepair":  # our own repair model, trained from scratch (no outside generative weights)
        from rv.generator.rv_repair import RVRepairRefiner

        refiner = RVRepairRefiner(dev, cfg["rvrepair_ckpt"])
    elif cfg.get("refine"):  # final diffusion pass (SD-Turbo class)
        from rv.generator.diffusion_refine import DiffusionRefiner

        refiner = DiffusionRefiner(dev, cfg["refine"], strength=cfg.get("refine_strength", 0.5))
    mover_fixer = None
    if cfg.get("mover_fixer_lora"):  # g2: our own completer only on moving / parked objects, the usual pass elsewhere
        from rv.generator.rv_fixer import RVFixer

        mover_fixer = RVFixer(dev, cfg["mover_fixer_lora"], *cfg.get("mover_fixer_wh", [1024, 576]))
    temporal = None
    if cfg.get("temporal", False):  # temporal memory for generated pixels (no per-frame re-invention)
        from rv.compose.temporal import TemporalHistory

        temporal = TemporalHistory(alpha=cfg.get("temporal_alpha", 0.85),
                                   alpha_observed=cfg.get("temporal_alpha_observed", 0.0))
    stab = None
    if cfg.get("stabilize", False):  # motion-aware temporal history for the final frame (kills generator flicker)
        from rv.compose.temporal_stab import TemporalStabilizer

        stab = TemporalStabilizer(alpha=cfg.get("stab_alpha", 0.8), alpha_mover=cfg.get("stab_alpha_mover", 0.5),
                                  clamp_gamma=cfg.get("stab_gamma", 1.25), static_gamma=cfg.get("stab_static_gamma", 0.0),
                                  feedback=cfg.get("stab_feedback", 0.0), soft_alpha=cfg.get("stab_soft_alpha", 0.0),
                                  soft_gamma=cfg.get("stab_soft_gamma", 1.0))
    res_stab, refine_every = None, int(cfg.get("refine_every", 1))
    if refine_every > 1:  # r34: fixer on every Nth frame, its correction carried along the scene motion in between
        from rv.compose.temporal_stab import TemporalStabilizer as _TS

        res_stab = _TS(interp="bilinear")
    app_cache = None
    if cfg.get("appearance_cache", False):
        from rv.compose.appearance_cache import AppearanceCache

        app_cache = AppearanceCache(dev, cell_m=cfg.get("app_cell_m", 0.05), beta=cfg.get("app_beta", 0.3),
                                    strength=cfg.get("app_strength", 1.0), max_delta=cfg.get("app_max_delta", 0.1))
    mosaic = None
    if cfg.get("ground_mosaic", False):
        from rv.compose.ground_mosaic import GroundMosaic

        mosaic = GroundMosaic(dev, cell=cfg.get("mosaic_cell_m", 0.05), half=cfg.get("mosaic_half_m", 40.0))
        mosaic.equalize = bool(cfg.get("mosaic_equalize", False))  # W70
        source.keep_view_colors = True
    ego_mask = None
    dump_dir = Path(args.dump).expanduser() if args.dump else None
    if dump_dir is not None:
        dump_dir.mkdir(parents=True, exist_ok=True)
    sky_pano = None
    if cfg.get("sky_panorama", False):  # persistent real sky from all cameras (direction-indexed)
        from rv.compose.sky_panorama import SkyPanorama

        sky_pano = SkyPanorama(dev, el_min_deg=cfg.get("far_field_el_deg", 0.0), far_m=cfg.get("far_field_m", 60.0))
    completion = None
    if cfg.get("vehicle_completion", False):  # 360 vehicles: template only where a car was never observed
        from rv.compose.vehicle_completion import VehicleCompletion

        completion = VehicleCompletion(dev)
        completion.underlay = bool(cfg.get("completion_underlay", False))
        completion.true_colours = bool(cfg.get("completion_true_colours", False))  # r17
        completion.paint_roof = bool(cfg.get("completion_paint_roof", False))  # r18
        completion.long_moving = bool(cfg.get("completion_long_moving", False))  # r22
        completion.long_body = bool(cfg.get("completion_long_body", False))  # W70
        completion.standin = bool(cfg.get("mover_standin", False))
        completion.live_texture = bool(cfg.get("standin_live_texture", False))
    car = build_ego_car(voxel=cfg.get("car_voxel_m", 0.025))
    car_xyz, car_rgb, car_rad = (torch.from_numpy(car[k]).to(dev) for k in ("xyz", "rgb", "radius"))
    ego_pbr = None
    if cfg.get("ego_car", "basic") == "pbr":  # detailed crossover body, reflections of the real sky / road
        from rv.compose.ego_car_pbr import EgoCar

        ego_pbr = EgoCar(dev, paint=tuple(cfg.get("ego_paint", (0.60, 0.61, 0.63))),
                         sky_tint=float(cfg.get("ego_sky_tint", 1.0)), light=float(cfg.get("ego_light", 1.45)))
    ground_rgb = None
    log.info(f"device {dev}, log {h.log_id}, {h.num_ticks} ticks @ {h.tick_rate_hz:.1f} Hz, render {W}x{H}, geometry: {source.name}")

    prof = Profiler()
    if os.environ.get("RV_PROF_GEO"):
        source.prof_cb = lambda n_, ms_: prof.add("src_" + n_, ms_)
    writer = None
    if not args.no_record:
        writer = VideoWriter(str(run / "demo.mp4"), h.tick_rate_hz * h.speed, (1920, 1080))  # NVENC / VideoToolbox / x264
        log.info(f"video encoder: {writer.codec}")
    if not args.headless:
        cv2.namedWindow("reality-view", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("reality-view", 1920, 1080)

    stage = lambda name: prof.stage(name)  # noqa: E731
    t0_ns, last_wall, tick_wall, n_static, n_dyn, t_ref = None, None, [], 0, 0, None
    worker, pending, last_geo_t = ThreadPoolExecutor(max_workers=1), None, -1e9
    snap, tex_views = gmap.snapshot(), None
    tex_memory = TextureMemory(cfg.get("texture_memory_slots", 6), cfg.get("texture_memory_interval_s", 0.5)) \
        if cfg.get("texture_memory", False) else None
    display_worker, composing = ThreadPoolExecutor(max_workers=1), None
    encode_worker, encoding = ThreadPoolExecutor(max_workers=1), None

    def write(frame, repeats):
        for _ in range(repeats):  # keep the video on the real-time clock
            writer.write(frame)

    def compose_and_write(fs, img, T_ego_cam, hud):
        t_start = time.perf_counter()
        nonlocal encoding
        frame = compose(fs, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), hud, cfg.get("layout", "grid"))
        prof.add("compose", (time.perf_counter() - t_start) * 1e3)
        if fs.tick_idx % max(1, int(round(cfg.get("snapshot_every_s", 0.5) * h.tick_rate_hz))) == 0:  # progress stills
            (run / "snapshots").mkdir(exist_ok=True)
            cv2.imwrite(str(run / "snapshots" / f"{fs.tick_idx:05d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if writer is not None and (fs.tick_ts_ns - (t0_ns or fs.tick_ts_ns)) / 1e9 >= cfg.get("record_from_s", 0.0):
            if encoding is not None:
                encoding.result()
            encoding = encode_worker.submit(write, frame, 1 + fs.dropped_before)
        return frame

    def run_geometry(fs):
        """Worker thread: geometry + all map updates; returns an immutable snapshot for the render loop."""
        t_start = time.perf_counter()
        prof_geo = bool(os.environ.get("RV_PROF_GEO"))
        t_lap = [t_start]

        def lap(name):  # RV_PROF_GEO=1: per-step geometry timings (synchronised) in metrics.json
            if prof_geo:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                now = time.perf_counter()
                prof.add("geo_" + name, (now - t_lap[0]) * 1e3)
                t_lap[0] = now

        upd = source.update(fs)
        lap("source")
        snap, gc, t_ref, tex = None, None, None, None
        if upd is not None:
            static, dyn_obs, boxes, t_ref = upd
            if args.save_world and dyn_obs is not None:  # raw movers of this geometry update (offline renderer)
                wd_ = Path(args.save_world).expanduser()
                (wd_ / "movers").mkdir(parents=True, exist_ok=True)
                np.savez(wd_ / "movers" / f"{fs.tick_idx:05d}.npz", xyz=dyn_obs.xyz.cpu().numpy().astype(np.float32),
                         rgb=(dyn_obs.rgb.clamp(0, 1) * 255).byte().cpu().numpy(),
                         radius=dyn_obs.radius.cpu().numpy().astype(np.float16),
                         T_we=np.asarray(fs.T_world_ego_at_tick, np.float64), t=float(fs.tick_ts_ns / 1e9))
            ego = torch.tensor(fs.T_world_ego_at_tick[:3, 3], dtype=torch.float32, device=dev)
            if boxes is None:  # photos-only: moving pixels form a transient layer; clear static copies near them
                gmap.carve_near(dyn_obs.xyz)
                if getattr(source, "last_views", None) is not None:
                    n_carved = gmap.carve_free_space(source.last_views, confirm=cfg.get("carve_confirm", 2),
                                                     ratio=cfg.get("carve_ratio", 0.96))
                    if os.environ.get("RV_DBG_CARVE"):
                        log.info(f"free-space carve: {n_carved} removed, ghost-pending {int((gmap.n_ghost > 0).sum())}, map {len(gmap.static)}")
                gmap.insert_static(static, t_ref)
                gmap.set_transient(dyn_obs)
            else:
                if len(boxes):  # clear static copies of things that are (now) moving
                    if cfg.get("carve_ground_recent_s"):  # road under/around a mover: only drop recent (car-shadowed)
                        rec = float(cfg["carve_ground_recent_s"])  # observations; older clean road stays
                        gmap.carve(lambda xyz: (boxes.label(xyz, t_ref, margin=0.15) >= 0)
                                   | ((boxes.label(xyz, t_ref, margin=source.shadow_margin, ground=True) >= 0)
                                      & (gmap.t_seen > t_ref - rec)))
                    else:
                        gmap.carve(lambda xyz: boxes.label(xyz, t_ref, margin=source.shadow_margin, ground=True) >= 0)
                lap("carve_boxes")
                n_fs = gmap.carve_free_space(source.last_views)
                if cfg.get("sky_vote", False):
                    gmap.sky_vote(source.last_views)
                lap("carve_free")
                if os.environ.get("RV_DBG_CARVE"):
                    log.info(f"[oracle] free-space carve {n_fs}, map {len(gmap.static)}")
                if getattr(source, "started_moving", None):  # tracks that just started moving: clear their old spots
                    from rv.splat.oracle import inside_any_box

                    gmap.carve(lambda xyz: inside_any_box(xyz, source.started_moving))
                n0 = len(gmap.static)
                gmap.insert_static(static, t_ref, ground_z=float(fs.T_world_ego_at_tick[2, 3]))
                lap("insert")
                n1 = len(gmap.static)
                gmap.update_objects(boxes, dyn_obs, t_ref)
                if os.environ.get("RV_DBG_BOX") and len(boxes):  # box / observation / memory alignment per tick
                    d_ = (boxes.c - ego).norm(dim=1)
                    k_ = int(torch.argmin(torch.where(boxes.v.norm(dim=1) > 2.0, d_, torch.full_like(d_, 1e9))))
                    pw_, _, _, b_, to_ = dyn_obs
                    m_ = b_ == k_
                    fwd = boxes.v[k_] / boxes.v[k_].norm().clamp(min=1e-3)
                    c_now = boxes.c[k_] + boxes.v[k_] * float(t_ref - boxes.t_ref)
                    mem = gmap.objects.gather(t_ref)
                    tid_ = gmap.objects.ids[boxes.uuids[k_]]
                    mm = gmap.objects.tid == tid_
                    log.info(f"[box] tick {fs.tick_idx} age {1e3 * (t_ref - boxes.t_ref):.0f} ms speed {float(boxes.v[k_].norm()):.1f} "
                             f"n_obs {int(m_.sum())} obs-along {float(((pw_[m_] - c_now) @ fwd).median()) if bool(m_.any()) else float('nan'):.2f} "
                             f"obs_dt {1e3 * float((to_[m_].double() - t_ref).median()) if bool(m_.any()) else float('nan'):.0f} ms "
                             f"mem-along {float(((mem.xyz[mm] - c_now) @ fwd).median()) if bool(mm.any()) else float('nan'):.2f} n_mem {int(mm.sum())}")
                if os.environ.get("RV_DBG_OBJ") and fs.tick_idx % 5 == 0 and len(boxes):
                    o_ = gmap.objects
                    os.makedirs(os.environ["RV_DBG_OBJ"], exist_ok=True)
                    pw_, rgb_, _, b_, to_ = dyn_obs
                    np.savez(f"{os.environ['RV_DBG_OBJ']}/{fs.tick_idx:05d}.npz", local=o_.local.cpu().numpy(), tid=o_.tid.cpu().numpy(),
                             t_seen=o_.t_seen.cpu().numpy(), rgb=o_.rgb.cpu().numpy(), uuids=np.array(boxes.uuids),
                             btid=np.array([o_.ids[u] for u in boxes.uuids]), half=boxes.half.cpu().numpy(), c=boxes.c.cpu().numpy(),
                             v=boxes.v.cpu().numpy(), R=boxes.R.cpu().numpy(), bt=boxes.t_ref, t_ref=t_ref, ego=ego.cpu().numpy(),
                             obs_pw=pw_.cpu().numpy(), obs_b=b_.cpu().numpy(), obs_t=to_.cpu().numpy(), obs_rgb=rgb_.cpu().numpy())
                if getattr(source, "change_detect", False):  # category-free movers: shown for this moment only
                    lt = getattr(source, "last_transient", None)
                    gmap.set_transient(lt if lt is not None else Gaussians(torch.zeros(0, 3, device=dev),
                                                                           torch.zeros(0, 3, device=dev),
                                                                           torch.zeros(0, device=dev)))
                lap("objects")
            else_n = len(gmap.static)
            gmap.cull(ego, t_ref)
            if os.environ.get("RV_DBG_CARVE") and boxes is not None:
                log.info(f"[map] before insert {n0}, +{len(static)} obs -> {n1}, after cull {len(gmap.static)}")
            lap("cull")
            if sky_pano is not None:
                sky_pano.update(fs, getattr(source, "last_views", None), gains=(getattr(source, "cam_gain_eff", None) or getattr(source, "cam_gain", None)))
            if mosaic is not None:  # seamless top-down road texture round the car (W43)
                mosaic.update(getattr(source, "last_views", None), float(fs.T_world_ego_at_tick[2, 3]),
                              fs.T_world_ego_at_tick[:3, 3])
            lap("sky")
            gc = gmap.ground_color(ego)
            snap = gmap.snapshot()
            if os.environ.get("RV_DBG_BEV") and fs.tick_idx % 20 == 0 and len(gmap.static):
                # top-down view of the stored map, 0.25 m cells, 200 m square round the car: grey = drawn,
                # blue = hidden (seen < min_show times), red = hidden (not persistent), green = hidden (too sparse)
                gg = gmap.debug_gates()
                xy = ((gmap.static.xyz[:, :2] - ego[:2]) / 0.1 + 400).long()  # 80 m square, road level only
                okb = (xy >= 0).all(1) & (xy < 800).all(1) & ((gmap.static.xyz[:, 2] - ego[2]).abs() < 0.6)
                bev = torch.zeros(800, 800, 3, device=dev)
                col_ = gmap.static.rgb.clone()
                col_[~gg["obs"]] = torch.tensor([1.0, 0.2, 0.2], device=dev)[[2, 1, 0]]
                col_[gg["obs"] & ~gg["persist"]] = torch.tensor([1.0, 0.0, 0.0], device=dev)
                col_[gg["obs"] & gg["persist"] & ~gg["dense"]] = torch.tensor([0.0, 1.0, 0.0], device=dev)
                zo = torch.argsort(gmap.static.xyz[okb, 2])
                bev[xy[okb][zo, 1], xy[okb][zo, 0]] = col_[okb][zo]
                Path(os.environ["RV_DBG_BEV"]).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(f"{os.environ['RV_DBG_BEV']}/bev_{fs.tick_idx:05d}.jpg",
                            (bev.flip(0).cpu().numpy()[..., ::-1] * 255).astype(np.uint8))
                print(f"bev lvl {torch.bincount(gmap._lvl_ok(), minlength=7).tolist()}", flush=True)
                print(f"bev {fs.tick_idx}: stored {len(gmap.static)} hidden obs {int((~gg['obs']).sum())} "
                      f"persist {int((gg['obs'] & ~gg['persist']).sum())} sparse {int((gg['obs'] & gg['persist'] & ~gg['dense']).sum())}", flush=True)
            lap("snapshot")
            if completion is not None and getattr(source, "vehicle_boxes", None) is not None:
                vb0, tb0 = source.vehicle_boxes, getattr(source, "vehicle_boxes_t", t_ref)
                # W67: advect the sweep-time boxes to t_ref (on ticks between sweeps the template sat 0.05 s * speed
                # off the observed car: solid block on sweep ticks, see-through shell between = 10 Hz flicker)
                completion.update(dict(vb0, c=vb0["c"] + vb0["v"] * float(t_ref - tb0)), snap.gather(t_ref)[0], t_ref,
                                  views=getattr(source, "last_views", None))
            lap("completion")
            if cfg.get("projective_texture", True):
                tex = TextureViews.from_map(fs, snap.gather(t_ref)[0], dev)
                if tex_memory is not None:  # past keyframes fill surfaces no current camera sees
                    tex_memory.push(t_ref, tex)
                    tex = tex_memory.combined(t_ref, tex)
        if sync:
            sync()
        return snap, gc, t_ref, tex, (time.perf_counter() - t_start) * 1e3

    from rv.runtime.thermal import wait_cool

    drone_yaw = None
    drone_scale = None
    gz_off = None  # r10: height of the ego frame above the road, measured from the map
    prof_render = bool(os.environ.get("RV_PROF_GEO"))
    for fs in h:
        tw = wait_cool(log.info)  # thermal governor: never run the Spark into its thermal power-off
        if tw > 0:
            prof.add("thermal_wait", tw * 1e3)
        wall = time.perf_counter()
        if last_wall is not None:
            tick_wall.append(wall - last_wall)
        last_wall = wall
        fs_full = fs
        if args.hold_out:  # the withheld cameras never reach the map: what they see must be completed
            import dataclasses

            ho_ = set(args.hold_out.split(","))
            fs = dataclasses.replace(fs, **{f_: {k_: v_ for k_, v_ in getattr(fs, f_).items() if k_ not in ho_}
                                            for f_ in ("images", "image_ts_ns", "K", "T_ego_cam", "T_world_ego_at_image")})
        view_ok = bool(args.view_cam) and args.view_cam in fs_full.images
        t0_ns = t0_ns or fs.tick_ts_ns
        t = fs.tick_ts_ns / 1e9
        prof.add("decode", fs.decode_ms)

        # geometry + map updates run on a worker thread (pipelined); swap in its latest snapshot
        if pending is not None and pending.done():
            new_snap, gc, t_ref, new_tex, geo_ms = pending.result()
            pending = None
            prof.add("geometry", geo_ms)
            if new_snap is not None:
                snap = new_snap
                tex_views = new_tex
                prof.add("geo_age", (t - t_ref) * 1e3)
                if gc is not None:
                    ground_rgb = gc if ground_rgb is None else 0.9 * ground_rgb + 0.1 * gc
        if pending is None and t - last_geo_t >= 1.0 / cfg.get("geometry_hz", 10) - 1e-3:
            pending = worker.submit(run_geometry, fs)
            if cfg.get("sync_geometry", False):  # quality mode: every frame uses the map built from its own tick
                new_snap, gc, t_ref, new_tex, geo_ms = pending.result()
                pending = None
                prof.add("geometry", geo_ms)
                if new_snap is not None:
                    snap, tex_views = new_snap, new_tex
                    if gc is not None:
                        ground_rgb = gc if ground_rgb is None else 0.9 * ground_rgb + 0.1 * gc
            last_geo_t = t
        r_t = [time.perf_counter()]

        def rlap(name):  # RV_PROF_GEO=1: per-step render timings (synchronised) in metrics.json
            if prof_render:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                now = time.perf_counter()
                prof.add(name, (now - r_t[0]) * 1e3)
                r_t[0] = now

        with stage("render"):  # map cull/gather + raster; .cpu() at the end synchronises the GPU
            T_we = fs.T_world_ego_at_tick
            if getattr(source, "T_corr", None) is not None:  # odometry correction from the geometry source (ICP)
                T_we = source.T_corr @ T_we
            g, n_static, n_dyn = snap.gather(fs_full.image_ts_ns[args.view_cam] / 1e9 if view_ok else t)  # movers at the photo's time
            dyn_xyz = g.xyz[n_static:n_static + n_dyn]  # movers at time t (for the temporal history's mover mask)
            R_we = torch.tensor(T_we[:3, :3], dtype=torch.float32, device=dev)
            t_we = torch.tensor(T_we[:3, 3], dtype=torch.float32, device=dev)
            dbg_layer = bool(os.environ.get("RV_DBG_LAYER"))
            if dbg_layer:  # object memory red, scene-change transient green, vehicle template blue
                n_tr = len(snap.transient)
                rgb_d = g.rgb.clone()
                rgb_d[n_static:n_static + n_dyn - n_tr] = rgb_d[n_static:n_static + n_dyn - n_tr] * 0.3 + torch.tensor([0.7, 0.0, 0.0], device=dev)
                rgb_d[n_static + n_dyn - n_tr:n_static + n_dyn] = rgb_d[n_static + n_dyn - n_tr:n_static + n_dyn] * 0.3 + torch.tensor([0.0, 0.7, 0.0], device=dev)
                g = Gaussians(g.xyz, rgb_d, g.radius)
            if completion is not None and getattr(completion, "si_boxes", None) is not None and n_dyn > 0:
                # W74: scanned points of stand-in cars (and stray movers right at them) are not drawn
                bc, bR, bh, bv = completion.si_boxes
                dp = g.xyz[n_static:n_static + n_dyn]
                inside = torch.zeros(dp.shape[0], dtype=torch.bool, device=dev)
                for k_ in range(bc.shape[0]):
                    lc = (dp - (bc[k_] + bv[k_] * float(t - completion.t_ref))) @ bR[k_]
                    inside |= (lc.abs() <= bh[k_] * 1.25 + 0.4).all(1)
                if bool(inside.any()):
                    kp = torch.cat([torch.ones(n_static, dtype=torch.bool, device=dev), ~inside,
                                    torch.ones(len(g) - n_static - n_dyn, dtype=torch.bool, device=dev)])
                    g = Gaussians(g.xyz[kp], g.rgb[kp], g.radius[kp])
                    n_dyn = int((~inside).sum())
                    dyn_xyz = g.xyz[n_static:n_static + n_dyn]
            if completion is not None:  # predicted (never observed) vehicle parts
                pc = completion.gather(t)
                if dbg_layer:
                    pc = Gaussians(pc.xyz, pc.rgb * 0.3 + torch.tensor([0.0, 0.0, 0.7], device=dev), pc.radius)
                g = Gaussians(torch.cat([g.xyz, pc.xyz]), torch.cat([g.rgb, pc.rgb]), torch.cat([g.radius, pc.radius]))
            mov_xyz_d, mov_rad_d = g.xyz[n_static:], g.radius[n_static:]  # everything that is not the static map
            n_compl_ = pc.xyz.shape[0] if completion is not None else 0  # predicted parts sit at the tail
            mov_rgb_d = g.rgb[n_static:]
            if args.sway_deg:  # demo follow cam: gentle swing around the car, constant height / distance
                tt = (fs.tick_ts_ns - t0_ns) / 1e9
                cam.azimuth_deg = (args.azimuth or 0.0) + args.sway_deg * np.sin(2 * np.pi * tt / args.sway_period)
            if args.tour:  # chase (sway) -> full 360 orbit -> front view looking back at the road driven
                tt = (fs.tick_ts_ns - t0_ns) / 1e9
                T_all = h.num_ticks / h.tick_rate_hz
                a1, a2 = 0.3 * T_all, 0.65 * T_all
                ease = lambda x: 0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0, 1))  # noqa: E731
                if tt < a1:
                    cam.azimuth_deg = 30.0 * np.sin(2 * np.pi * tt / 8.0)
                elif tt < a2:
                    cam.azimuth_deg = 30.0 * np.sin(2 * np.pi * a1 / 8.0) * (1 - ease((tt - a1) / 1.0)) + 360.0 * ease((tt - a1) / (a2 - a1))
                else:
                    cam.azimuth_deg = 360.0 + 180.0 * ease((tt - a2) / 2.0) + 20.0 * np.sin(2 * np.pi * max(tt - a2 - 2.0, 0) / 8.0)
            if args.orbit_dps:  # fly-around: orbit and gently vary height/distance
                tt = (fs.tick_ts_ns - t0_ns) / 1e9
                cam.azimuth_deg = (args.azimuth or 0.0) + args.orbit_dps * tt
                cam.height = 5.5 + 2.5 * np.sin(tt * 0.5)
                cam.distance = 12.0 + 3.0 * np.sin(tt * 0.3)
            if args.drone:  # W57: follow cam behind the car (the 140 deg arc swung the camera into buildings)
                tt = (fs.tick_ts_ns - t0_ns) / 1e9
                cam.azimuth_deg = 12.0 * np.sin(2 * np.pi * tt / 16.0)  # gentle sway, never round the side
                cam.height = 6.5
                cam.distance = 12.0
                cam.look_ahead = 6.0
            T_ego_cam = cam.T_ego_cam()
            if args.drone:  # camera rides on a yaw-smoothed, level copy of the ego frame (no whip on turns, no bounce)
                yaw = float(np.arctan2(T_we[1, 0], T_we[0, 0]))
                if drone_yaw is None:
                    drone_yaw = yaw
                dt_c = 1.0 / max(h.tick_rate_hz, 1e-3)
                drone_yaw += float(np.angle(np.exp(1j * (yaw - drone_yaw)))) * (1 - np.exp(-dt_c / 1.5))
                T_ws = np.eye(4)
                T_ws[:3, :3] = np.array([[np.cos(drone_yaw), -np.sin(drone_yaw), 0], [np.sin(drone_yaw), np.cos(drone_yaw), 0], [0, 0, 1]])
                T_ws[:3, 3] = T_we[:3, 3]
                T_ego_cam = se3_inv(T_we) @ T_ws @ T_ego_cam
                # line of sight (W44): never fly through a building / tree / sign. Map points near the segment car ->
                # camera block the view: pull the camera in and up until it is clear, eased over ~1 s (no jumps)
                car_c = torch.tensor(T_we[:3, 3] + np.array([0, 0, 1.0]), dtype=torch.float32, device=dev)
                gz = float(T_we[2, 3])
                xyz_occ = g.xyz

                def n_block(eye_np):
                    e = torch.tensor(eye_np, dtype=torch.float32, device=dev)
                    lo = torch.minimum(car_c, e) - 1.0
                    hi = torch.maximum(car_c, e) + 1.0
                    m = (xyz_occ >= lo).all(1) & (xyz_occ <= hi).all(1) & (xyz_occ[:, 2] > gz + 0.4)
                    p = xyz_occ[m]
                    if p.shape[0] == 0:
                        return 0
                    seg = e - car_c
                    tt = ((p - car_c) @ seg / (seg @ seg).clamp(min=1e-6)).clamp(0, 1)
                    dist = (p - (car_c + tt[:, None] * seg)).norm(dim=1)
                    return int(((dist < 1.2) & (tt > 0.12)).sum())  # W55: wider corridor (trees / walls in front)

                base_eye = (T_ws @ cam.T_ego_cam())[:3, 3]
                want = 1.0
                for sc in (1.0, 0.85, 0.7, 0.55):  # gentler (W48): at most 55 % of the distance, +3 m
                    eye_c = car_c.cpu().numpy() + (base_eye - car_c.cpu().numpy()) * sc + np.array([0, 0, (1 - sc) * 6.6])
                    if n_block(eye_c) < 80:
                        want = sc
                        break
                else:
                    want = 0.55
                drone_scale = want if drone_scale is None else drone_scale + (want - drone_scale) * (1 - np.exp(-dt_c / 0.8))
                if drone_scale < 0.999:
                    d0, h0 = cam.distance, cam.height
                    cam.distance, cam.height = d0 * drone_scale, h0 + (1 - drone_scale) * 6.6
                    T_ego_cam = se3_inv(T_we) @ T_ws @ cam.T_ego_cam()
                    cam.distance, cam.height = d0, h0
            if view_ok:  # the virtual camera IS a real (withheld) camera: its photo is the ground truth of this render
                vc_ = args.view_cam
                T_ego_cam = se3_inv(T_we) @ fs_full.T_world_ego_at_image[vc_] @ fs_full.T_ego_cam[vc_]
                Kc_ = np.asarray(fs_full.K[vc_], np.float64)
                ih_, iw_ = fs_full.images[vc_].shape[:2]
                vs_ = W / iw_
                vy0_ = int(np.clip(round(vs_ * Kc_[1, 2] - 0.5 * H), 0, max(0, round(vs_ * ih_) - H)))
                K_t = torch.tensor([[vs_ * Kc_[0, 0], 0, vs_ * Kc_[0, 2]], [0, vs_ * Kc_[1, 1], vs_ * Kc_[1, 2] - vy0_], [0, 0, 1]],
                                   dtype=torch.float32, device=dev)
                T_ego_cam_real_ = T_ego_cam
                if args.pairs_shift > 0:  # sideways (camera x) and a little up / down (camera y)
                    sh_ = np.eye(4)
                    sh_[0, 3] = np.random.uniform(1.0, max(1.0, args.pairs_shift)) * np.random.choice([-1, 1])
                    sh_[1, 3] = np.random.uniform(-0.3, 0.3)
                    T_ego_cam = T_ego_cam @ sh_
                elif args.pairs_lift > 0:  # up (camera -y), back (camera -z), pitched down at a point ahead on the real axis
                    h_ = np.random.uniform(3.0, max(3.0, args.pairs_lift)); b_ = np.random.uniform(3.0, 10.0)
                    th_ = np.arctan2(h_, np.random.uniform(12.0, 30.0) + b_)
                    sh_ = np.eye(4)
                    sh_[:3, :3] = [[1, 0, 0], [0, np.cos(th_), np.sin(th_)], [0, -np.sin(th_), np.cos(th_)]]
                    sh_[:3, 3] = [np.random.uniform(-1.0, 1.0), -h_, -b_]
                    T_ego_cam = T_ego_cam @ sh_
            T_cw = torch.tensor(se3_inv(T_we @ T_ego_cam), dtype=torch.float32, device=dev)
            rlap("r_gather_cam")
            gz_r = float(T_we[2, 3])
            if cfg.get("ground_from_map", False):
                # r10: the ego frame is NOT on the road (AV2: rear axle, ~0.35 m up). The road fill looked for road
                # within 25 cm of that height, found kerb tops / car undersides instead and filled holes with their
                # colour. The real road height under the car is measured from the map (median of the lowest layer).
                if gz_off is None or fs.tick_idx % 10 == 0:
                    from rv.compose.cleanup import ground_offset

                    o_ = ground_offset(snap.static.xyz, T_we)
                    if o_ is not None:
                        gz_off = o_ if gz_off is None else 0.7 * gz_off + 0.3 * o_
                gz_r -= gz_off or 0.0
                source.ground_off = gz_off or 0.0  # the camera colour matching looks for road at this height too
            if ego_pbr is not None:  # world-space car, shaded for this view (reflections of the real sky / road)
                eye = torch.tensor((T_we @ T_ego_cam)[:3, 3], dtype=torch.float32, device=dev)
                car_w, car_rgb, car_rad = ego_pbr.shade(R_we, t_we, eye, sky_pano, ground_rgb)
            else:
                car_w = car_xyz @ R_we.T + t_we
            if view_ok:  # the real cameras do not see our car model
                car_w = car_w - torch.tensor([0.0, 0.0, 1000.0], device=dev)
            scene_xyz, scene_rgb = g.xyz, g.rgb
            if app_cache is not None:  # refined appearance distilled back into the 3D scene (consistent across frames)
                g = Gaussians(g.xyz, app_cache.apply(g.xyz, g.rgb), g.radius)
            if args.drone:  # W58: hide anything between the camera and our car (poles, branches, signs), like games do
                eye_w = torch.tensor((T_we @ T_ego_cam)[:3, 3], dtype=torch.float32, device=dev)
                car_cw = torch.tensor(T_we[:3, 3] + np.array([0.0, 0.0, 0.8]), dtype=torch.float32, device=dev)
                seg = car_cw - eye_w
                tt_ = ((g.xyz - eye_w) @ seg / (seg @ seg).clamp(min=1e-6))
                dist_ = (g.xyz - (eye_w + tt_.clamp(0, 1)[:, None] * seg)).norm(dim=1)
                occl = (tt_ > 0.02) & (tt_ < 0.85) & (dist_ < 1.6 + 0.6 * tt_)
                nh_ = cfg.get("near_hide_m", 0.0)
                if nh_ > 0:  # W71: things standing right next to the virtual camera (tree crowns, poles) are hidden as
                    # whole pieces: seen from 2-6 m they are huge sparse blobs (points made for a view from the road)
                    occl = occl | (((g.xyz - eye_w).norm(dim=1) < nh_) & (g.xyz[:, 2] > float(T_we[2, 3]) + 1.0))
                if bool(occl.any()):
                    k_ = ~occl
                    g = Gaussians(g.xyz[k_], g.rgb[k_], g.radius[k_])
            g = Gaussians(torch.cat([g.xyz, car_w]), torch.cat([g.rgb, car_rgb]), torch.cat([g.radius, car_rad]))
            rlap("r_car_occl")
            out = render(g.xyz, g.rgb, g.radius, K_t, T_cw, W, H, max_radius_px=cfg.get("max_radius_px", 5),
                         fill_holes=cfg.get("fill_holes", 2),
                         near=cfg.get("near_m", 2.0))
            rlap("r_raster")
            if args.save_world:  # W77: movers + our car + ego pose of this tick (the static map is saved once at the end)
                wd_ = Path(args.save_world).expanduser()
                (wd_ / "ticks").mkdir(parents=True, exist_ok=True)
                if fs.tick_idx % 20 == 0:  # the static map as it is NOW (it is culled by range later): one per second
                    (wd_ / "static").mkdir(parents=True, exist_ok=True)
                    st_ = snap.static
                    np.savez(wd_ / "static" / f"{fs.tick_idx:05d}.npz", xyz=st_.xyz.cpu().numpy().astype(np.float32),
                             rgb=(st_.rgb.clamp(0, 1) * 255).byte().cpu().numpy(),
                             radius=st_.radius.cpu().numpy().astype(np.float16))
                np.savez(wd_ / "ticks" / f"{fs.tick_idx:05d}.npz",
                         xyz=torch.cat([mov_xyz_d, car_w]).cpu().numpy().astype(np.float32),
                         rgb=(torch.cat([mov_rgb_d, car_rgb]).clamp(0, 1) * 255).byte().cpu().numpy(),
                         radius=torch.cat([mov_rad_d, car_rad]).cpu().numpy().astype(np.float16),
                         T_we=np.asarray(T_we, np.float64), t=float(t), n_car=int(len(car_w)))
            alpha_map, depth_map = out.alpha, out.depth  # the map as rendered, before any fill / mosaic / live paint
            if tex_views is not None:  # camera-resolution texture from the real photos
                T_wc_v = torch.tensor(T_we @ T_ego_cam, dtype=torch.float32, device=dev)
                rgb_tex, real_sky, observed = retexture(out.rgb, out.depth, out.alpha, K_t, T_wc_v, tex_views,
                                                        float(T_we[2, 3]), return_observed=True)
                # our own car is a 3D model, never re-textured from the photos
                car_d = render(car_w, car_rgb, car_rad, K_t, T_cw, W, H, max_radius_px=7, fill_holes=0, near=0.5).depth
                own = torch.isfinite(car_d) & (car_d <= out.depth + 0.05)
                rgb_tex = torch.where(own[..., None], out.rgb, rgb_tex)
                if cfg.get("fill_sky", True):  # inpaint the real sky into sky-direction holes (wires, tree gaps)
                    bg0 = background(K_t, T_we @ T_ego_cam, float(T_we[2, 3]), H, W)
                    sky_dir = (bg0[..., 2] > bg0[..., 0] + 0.05) & (out.alpha < 0.3)
                    rgb_tex, real_sky = fill_sky(rgb_tex, real_sky, sky_dir, bg0)
                    real_sky = real_sky.float()
                out = type(out)(rgb_tex, out.alpha, out.depth, out.n_visible, out.n_fragments)
            else:
                real_sky = torch.zeros_like(out.alpha)
                observed = None
            rlap("r_texture")
            if painter is not None:
                pw, ph = cfg.get("painter_w", 640), cfg.get("painter_h", 360)
                rgb_c = out.rgb.permute(2, 0, 1)[None]
                a_c = out.alpha[None, None]
                d_c = torch.where(torch.isfinite(out.depth), out.depth, torch.zeros_like(out.depth))[None, None]
                small = lambda t, mode="area": F.interpolate(t, size=(ph, pw), mode=mode)  # noqa: E731
                if gen_cache is None or fs.tick_idx % cfg.get("painter_every", 2) == 0:  # holes change slowly
                    with torch.no_grad():
                        gen = painter(Painter.make_input(small(rgb_c), small(a_c), small(d_c, "nearest")).half()).float()
                    gen_cache = F.interpolate(gen, size=(H, W), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
                gen = gen_cache
                if painter_mode == "full":
                    img = gen
                else:  # sharp textured reconstruction where it exists; holes: clean sky above, painter below horizon
                    bg = background(K_t, T_we @ T_ego_cam, float(T_we[2, 3]), H, W, ground_rgb)
                    sky = bg[..., 2:3] > bg[..., 0:1] + 0.05  # background() gives the sky a blue gradient
                    fill = torch.where(sky, bg, gen)
                    fill = torch.where(real_sky[..., None] > 0, out.rgb, fill)  # real sky from the photos
                    a = out.alpha[..., None] ** 2
                    img = out.rgb * a + fill * (1 - a)
            else:
                bg = background(K_t, T_we @ T_ego_cam, gz_r, H, W, ground_rgb)
                if sky_pano is not None:
                    bg = sky_pano.render(K_t, T_we @ T_ego_cam, H, W, bg)
                bg = torch.where(real_sky[..., None] > 0, out.rgb, bg)
                if mosaic is not None:  # road pixels + holes on the road -> the seamless ground mosaic
                    m_col, m_val, m_t = mosaic.render(K_t, T_we @ T_ego_cam, H, W, float(T_we[2, 3]))
                    ground_px = torch.isfinite(out.depth) & ((out.depth - m_t).abs() < 0.04 * m_t + 0.15)
                    # W52: holes only. Replacing rendered road (ground_px) made it worse: the mosaic is sparser and
                    # blurrier than the splat road, and its stepped coverage edges were the "waves" behind the car
                    use = m_val & (out.alpha < 0.5)
                    if cfg.get("mosaic_replace_road", False):
                        use = use | (m_val & ground_px)
                    if os.environ.get("RV_DBG_LAYERS") and fs.tick_idx % 10 == 0:  # raw render | mosaic | where used
                        dl = Path(os.environ["RV_DBG_LAYERS"])
                        dl.mkdir(parents=True, exist_ok=True)
                        a_ = (out.rgb * out.alpha[..., None]).clamp(0, 1)
                        b_ = m_col * m_val[..., None]
                        c_ = torch.stack([use.float(), ground_px.float(), (out.alpha < 0.5).float()], -1)
                        tile = torch.cat([a_, b_, c_], 1).cpu().numpy()
                        cv2.imwrite(str(dl / f"layers_{fs.tick_idx:05d}.jpg"),
                                    cv2.resize((tile[..., ::-1] * 255).astype(np.uint8), (2160, 405)))
                    if cfg.get("mosaic_sparse_road", False):
                        # W70c: where the map road is only a sprinkle of far-view points (gaps every few pixels), the
                        # mosaic showing through the gaps made a dotted two-texture patch with a stair-step outline.
                        # There the mosaic takes the whole road; the dense map road keeps its own pixels.
                        cov_ = F.avg_pool2d((out.alpha > 0.5).float()[None, None], 11, 1, 5)[0, 0]
                        sparse_ = F.max_pool2d((cov_ < 0.92).float()[None, None], 7, 1, 3)[0, 0] > 0
                        use = use | (m_val & ground_px & sparse_)
                    rgb_m = torch.where(use[..., None], m_col, out.rgb)
                    if cfg.get("mosaic_feather", False):
                        # W70: the hole / map boundary was a hard stair-step with a brightness jump. Match the mosaic to
                        # the map road around it (local gain from where both exist) and fade over ~10 px.
                        both = (m_val & ground_px & (out.alpha > 0.9)).float()[None, None]
                        bl = lambda x_, k_: F.avg_pool2d(x_, k_, 1, k_ // 2)  # noqa: E731
                        num = bl(out.rgb.permute(2, 0, 1)[None] * both, 81)
                        den = bl(m_col.permute(2, 0, 1)[None] * both, 81)
                        cnt = bl(both, 81)
                        gain = torch.where(cnt > 0.02, num / den.clamp(min=1e-4), torch.ones_like(num)).clamp(0.75, 1.3)
                        m_adj = (m_col * gain[0].permute(1, 2, 0)).clamp(0, 1)
                        w_ = bl(bl(use.float()[None, None], 21), 21)[0, 0]
                        w_ = torch.where(use, torch.ones_like(w_), torch.where(m_val & ground_px, w_, torch.zeros_like(w_)))
                        rgb_m = out.rgb * (1 - w_[..., None]) + m_adj * w_[..., None]
                    out = type(out)(rgb_m, torch.where(use, torch.ones_like(out.alpha), out.alpha),
                                    torch.where(use & ~torch.isfinite(out.depth), m_t, out.depth), out.n_visible, out.n_fragments)
                if cfg.get("ground_fill", False):  # never-seen road: continue the surrounding asphalt (push-pull)
                    T_wc_f = torch.tensor(T_we @ T_ego_cam, dtype=torch.float32, device=dev)
                    far = None
                    if sky_pano is not None and cfg.get("behind_fill", False):
                        far = sky_pano.render(K_t, T_we @ T_ego_cam, H, W, bg, force=True)  # far field / haze
                        fb = far.permute(2, 0, 1)[None]  # W54: soft, no vertical stripes from the panorama's lowest row
                        far = F.avg_pool2d(F.pad(fb, (60, 60, 4, 4), mode="replicate"), (9, 121), 1)[0].permute(1, 2, 0)
                        lum = far.mean(-1, keepdim=True)  # aerial perspective: pale, desaturated (not a blue "sea")
                        far = (far * 0.35 + (lum * 0.85 + 0.12) * 0.65).clamp(0, 1)
                    if cfg.get("live_far_field", False):  # W65: real distant scenery from the current cameras
                        from rv.compose.far_field import live_far_field

                        lf_col, lf_w, lf_d = live_far_field(fs, K_t, T_we @ T_ego_cam, H, W, float(T_we[2, 3]),
                                                            far_m=cfg.get("far_field_m", 300.0),
                                                            gains=(getattr(source, "cam_gain_eff", None) or getattr(source, "cam_gain", None)),
                                                            depth=out.depth if cfg.get("far_field_walls", False) else None,
                                                            occl_fn=(lambda o_, p_: source._behind_mover(o_, p_, t, margin=0.5, range_margin=0.004))
                                                            if cfg.get("far_field_mask_movers", False) and hasattr(source, "_behind_mover")
                                                            and source.moving_boxes() is not None and len(source.moving_boxes())
                                                            and not cfg.get("far_field_verify", False) else None,
                                                            views=getattr(source, "last_views", None) if cfg.get("far_field_verify", False) else None,
                                                            view_stride=cfg.get("stride", 2), max_range=cfg.get("max_range_m", 200.0))
                        if cfg.get("far_field_max_el_deg") is not None:
                            # r29: only the band at the horizon comes from the live cameras. Higher up, signs and
                            # signal arms 30-80 m away were painted onto the 300 m backdrop as displaced ghost copies;
                            # the sky panorama keeps that part
                            Tw_ = torch.tensor(T_we @ T_ego_cam, dtype=torch.float32, device=dev)
                            vv_, uu_ = torch.meshgrid(torch.arange(H, device=dev) + 0.5, torch.arange(W, device=dev) + 0.5, indexing="ij")
                            rz_ = F.normalize(torch.stack([(uu_ - K_t[0, 2]) / K_t[0, 0], (vv_ - K_t[1, 2]) / K_t[1, 1],
                                                           torch.ones_like(uu_)], -1) @ Tw_[:3, :3].T, dim=-1)[..., 2]
                            el_ = torch.rad2deg(torch.asin(rz_.clamp(-1, 1)))
                            lf_w = lf_w * ((float(cfg["far_field_max_el_deg"]) - el_) / 1.5).clamp(0, 1)
                        if cfg.get("far_field_min_below_m"):
                            # r30: the far backdrop is only drawn above map geometry that is itself far away (down the
                            # street). Above a near wall the cameras see the upper floors of that near building; painted
                            # on the 300 m backdrop they became smeared ghost facades in the sky (Wynwood, turn clip)
                            geo_ = torch.isfinite(out.depth)
                            rows_ = torch.arange(H, device=dev)[:, None].expand(H, W)
                            ix_ = torch.where(geo_, rows_, torch.full_like(rows_, -1)).flip(0)
                            ix_ = torch.cummax(torch.where(ix_ >= 0, H - 1 - ix_, torch.full_like(ix_, -1)), 0).values.flip(0)
                            has_ = ix_ >= 0
                            d_b_ = torch.gather(torch.where(geo_, out.depth, torch.zeros_like(out.depth)), 0,
                                                torch.where(has_, H - 1 - ix_, torch.zeros_like(ix_)))
                            mb_ = float(cfg["far_field_min_below_m"])
                            lf_w = lf_w * torch.where(has_, ((d_b_ - mb_) / (0.3 * mb_)).clamp(0, 1), torch.ones_like(lf_w))
                        if cfg.get("far_field_verify", False):
                            # W72: road holes at ANY range that a camera verifiably sees right now show that camera's
                            # pixels (exact for a flat road), not a blend of the asphalt around them
                            ry_ = torch.stack([(torch.arange(W, device=dev) + 0.5 - K_t[0, 2]) / K_t[0, 0]], 0).expand(H, W)
                            rx_ = ((torch.arange(H, device=dev) + 0.5 - K_t[1, 2]) / K_t[1, 1])[:, None].expand(H, W)
                            rn_ = torch.sqrt(1 + ry_ ** 2 + rx_ ** 2)
                            live_g = (out.alpha < 0.5) & (lf_w > 0.02) & (lf_d < cfg.get("far_field_m", 300.0) - 1e-3)
                            out = type(out)(torch.where(live_g[..., None], lf_col, out.rgb),
                                            torch.where(live_g, torch.ones_like(out.alpha), out.alpha),
                                            torch.where(live_g, lf_d / rn_, out.depth), out.n_visible, out.n_fragments)
                        # beyond the map (far ground) and every empty direction above it: live camera colour
                        beyond = (lf_d > cfg.get("map_range_m", 60.0) * 0.6)[..., None].float()
                        wv = lf_w[..., None] * beyond
                        bg = bg * (1 - wv) + lf_col * wv
                        far = lf_col if far is None else far * (1 - lf_w[..., None]) + lf_col * lf_w[..., None]
                        if cfg.get("far_field_verify", False):
                            far = None  # what no camera can vouch for continues the road (no haze patches)
                    al_f, de_f = out.alpha, out.depth
                    if cfg.get("clean_render", False):  # r11: loose dots go to the fill instead of being drawn
                        from rv.compose.cleanup import clean_render

                        pm_ = render(torch.cat([mov_xyz_d, car_w]), torch.cat([mov_rgb_d, car_rgb]), torch.cat([mov_rad_d, car_rad]),
                                     K_t, T_cw, W, H, max_radius_px=cfg.get("max_radius_px", 5), fill_holes=1,
                                     near=cfg.get("near_m", 2.0)).depth
                        al_f, de_f = clean_render(out.rgb, out.alpha, out.depth, K_t, T_wc_f, gz_r,
                                                  protect=torch.isfinite(pm_) & (pm_ <= out.depth + 0.05))
                        out = type(out)(out.rgb, al_f, de_f, out.n_visible, out.n_fragments)
                    vbs_ = getattr(source, "vehicle_boxes", None)
                    if cfg.get("car_silhouette", False) and n_compl_ > 0 and vbs_ is not None and len(vbs_["c"]):
                        # r33: a car's outline is the outline of its clean body shape. Points that lie inside a car's
                        # (padded) box but outside the silhouette of the body drawn for that box are the fuzz round the
                        # car (mixed edge pixels, stray scan points): they go to the fill instead of being drawn
                        sil_ = render(mov_xyz_d[mov_xyz_d.shape[0] - n_compl_:], torch.ones(n_compl_, 3, device=dev),
                                      mov_rad_d[mov_rad_d.shape[0] - n_compl_:], K_t, T_cw, W, H,
                                      max_radius_px=cfg.get("max_radius_px", 5), fill_holes=1, near=cfg.get("near_m", 2.0)).depth
                        px_ = int(cfg.get("car_silhouette_px", 3))
                        sil_ = F.max_pool2d(torch.isfinite(sil_).float()[None, None], 2 * px_ + 1, 1, px_)[0, 0] > 0
                        Twc_ = torch.tensor(T_we @ T_ego_cam, dtype=torch.float32, device=dev)
                        vv_, uu_ = torch.meshgrid(torch.arange(H, device=dev) + 0.5, torch.arange(W, device=dev) + 0.5, indexing="ij")
                        fin_ = torch.isfinite(out.depth) & (out.alpha > 0.5)
                        d_ = torch.where(fin_, out.depth, torch.zeros_like(out.depth))
                        pc_ = torch.stack([(uu_ - K_t[0, 2]) / K_t[0, 0] * d_, (vv_ - K_t[1, 2]) / K_t[1, 1] * d_, d_], -1)
                        pw_ = pc_ @ Twc_[:3, :3].T + Twc_[:3, 3]
                        dtb_ = float(t - getattr(source, "vehicle_boxes_t", t_ref or t))
                        in_ = torch.zeros(H, W, dtype=torch.bool, device=dev)
                        pad_ = float(cfg.get("car_silhouette_pad_m", 0.5))
                        for cb_, Rb_, hb_, vb_ in zip(vbs_["c"], vbs_["R"], vbs_["half"], vbs_["v"]):
                            if float(hb_[0]) > 3.25:  # long vehicles have no body shape
                                continue
                            lo_ = (pw_ - (cb_ + vb_ * dtb_)) @ Rb_
                            in_ |= (lo_[..., :2].abs() <= hb_[:2] + pad_).all(-1) & (lo_[..., 2] > -hb_[2] + 0.2) & (lo_[..., 2] < hb_[2] + 0.3)
                        fz_ = fin_ & in_ & ~sil_
                        out = type(out)(out.rgb, torch.where(fz_, torch.zeros_like(out.alpha), out.alpha),
                                        torch.where(fz_, torch.full_like(out.depth, float("inf")), out.depth), out.n_visible, out.n_fragments)
                    img = ground_fill(out.rgb, out.alpha, out.depth, K_t, T_wc_f, gz_r, bg,
                                      fade_m=1e6 if cfg.get("far_field_verify", False) else cfg.get("map_range_m", 60.0) + 10.0, far=far,
                                      fringe_px=cfg.get("road_fringe_px", 0), haze_m=float(cfg.get("ground_haze_m", 0.0)))
                else:
                    img = out.rgb * out.alpha[..., None] + bg * (1 - out.alpha[..., None])
                vb = getattr(source, "vehicle_boxes", None)
                if cfg.get("contact_shadows", False) and vb is not None and len(vb["c"]):
                    T_wc_f = torch.tensor(T_we @ T_ego_cam, dtype=torch.float32, device=dev)
                    vb_t = dict(vb, c=vb["c"] + vb["v"] * float(t - getattr(source, "vehicle_boxes_t", t_ref or t)))
                    img = img * contact_shadows(out.depth, K_t, T_wc_f, gz_r, vb_t,
                                                strength=cfg.get("shadow_strength", 0.5))[..., None]
            rlap("r_bg_fill_shadow")
            img_map = img
            if view_ok and args.pairs and fs.tick_idx % args.pairs_every == 0 and fs.tick_idx >= args.pairs_from:
                import json

                pd_ = Path(args.pairs).expanduser()
                pd_.mkdir(parents=True, exist_ok=True)
                ph_ = cv2.resize(fs_full.images[vc_], (W, int(round(vs_ * ih_))), interpolation=cv2.INTER_AREA)[vy0_:vy0_ + H]
                if ph_.shape[0] == H:
                    st_ = str(pd_ / f"{fs.tick_idx:05d}")
                    if args.pairs_shift > 0 or args.pairs_lift > 0:
                        # every pixel of the shifted render becomes a point (its depth; sky and fill far away) and is
                        # drawn into the real camera. Gaps that open up keep the shifted picture: wrong content of
                        # the kind a thin map shows.
                        fin_ = torch.isfinite(out.depth) & (alpha_map > 0.5)
                        d_ = torch.where(fin_, out.depth, torch.full_like(out.depth, 300.0))
                        vv_, uu_ = torch.meshgrid(torch.arange(H, device=dev) + 0.5, torch.arange(W, device=dev) + 0.5, indexing="ij")
                        pc_ = torch.stack([(uu_ - K_t[0, 2]) / K_t[0, 0] * d_, (vv_ - K_t[1, 2]) / K_t[1, 1] * d_, d_], -1).reshape(-1, 3)
                        Twc_ = torch.tensor(T_we @ T_ego_cam, dtype=torch.float32, device=dev)
                        wo_ = render(pc_ @ Twc_[:3, :3].T + Twc_[:3, 3], img.clamp(0, 1).reshape(-1, 3), (d_ / K_t[0, 0] * 0.75).reshape(-1),
                                     K_t, torch.tensor(se3_inv(T_we @ T_ego_cam_real_), dtype=torch.float32, device=dev), W, H,
                                     max_radius_px=3, fill_holes=1, near=0.3)
                        wa_ = wo_.alpha.clamp(0, 1)
                        img = wo_.rgb * wa_[..., None] + img * (1 - wa_[..., None])
                        fa_ = render(pc_[fin_.reshape(-1)] @ Twc_[:3, :3].T + Twc_[:3, 3], torch.ones(int(fin_.sum()), 3, device=dev),
                                     (d_ / K_t[0, 0] * 0.75).reshape(-1)[fin_.reshape(-1)], K_t,
                                     torch.tensor(se3_inv(T_we @ T_ego_cam_real_), dtype=torch.float32, device=dev), W, H,
                                     max_radius_px=3, fill_holes=1, near=0.3)
                        alpha_map = fa_.alpha.clamp(0, 1)
                        if args.pairs_lift > 0:  # the raised view shows other things in the gaps (sky, fill): the photo
                            # goes there instead, and the trainer's keep loss teaches the model to leave it alone
                            img = torch.where(alpha_map[..., None] > 0.5, wo_.rgb,
                                              torch.from_numpy(ph_.copy()).to(dev).float() / 255)
                        out = type(out)(img, alpha_map, fa_.depth, out.n_visible, out.n_fragments)
                    cv2.imwrite(st_ + "_render.jpg", (img.clamp(0, 1) * 255).byte().cpu().numpy()[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
                    cv2.imwrite(st_ + "_target.jpg", ph_[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
                    ax_ = fs_full.T_ego_cam[vc_][:3, 2]  # reference view: the remaining camera looking closest to this one
                    rc_ = max(fs.images, key=lambda c_: float(fs.T_ego_cam[c_][:3, 2] @ ax_))
                    ri_ = fs.images[rc_]
                    rs_ = max(W / ri_.shape[1], H / ri_.shape[0])
                    ri_ = cv2.resize(ri_, (int(round(ri_.shape[1] * rs_)), int(round(ri_.shape[0] * rs_))), interpolation=cv2.INTER_AREA)
                    ry_, rx_ = (ri_.shape[0] - H) // 2, (ri_.shape[1] - W) // 2
                    cv2.imwrite(st_ + "_ref.jpg", ri_[ry_:ry_ + H, rx_:rx_ + W, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
                    cv2.imwrite(st_ + "_alpha.png", (alpha_map.clamp(0, 1) * 255).byte().cpu().numpy())
                    np.save(st_ + "_depth.npy", F.interpolate(torch.where(torch.isfinite(out.depth), out.depth, torch.zeros_like(out.depth))[None, None],
                                                              scale_factor=0.25, mode="nearest")[0, 0].half().cpu().numpy())
                    json.dump({"tick": fs.tick_idx, "ts_ns": int(fs_full.image_ts_ns[vc_]), "cam": vc_, "hold_out": args.hold_out,
                               "log": str(cfg.get("log_path")), "K": K_t.cpu().numpy().tolist(), "T_wc": (T_we @ T_ego_cam_real_).tolist(), "shift": args.pairs_shift, "lift": args.pairs_lift,
                               "scale": vs_, "y0": vy0_}, open(st_ + ".json", "w"))
            keep = None
            if observed is not None and (refiner is not None or temporal is not None):
                car_d2 = render(car_w, car_rgb, car_rad, K_t, T_cw, W, H, max_radius_px=7, fill_holes=0, near=0.5).depth
                own_car = torch.isfinite(car_d2) & (car_d2 <= out.depth + 0.05)
                keep = ((observed > 0) | (real_sky > 0) | own_car).float()  # real photo pixels + our car model
            hist = valid = None
            if temporal is not None and keep is not None:
                T_wc64 = torch.tensor(T_we @ T_ego_cam, dtype=torch.float64, device=dev)
                hist, valid = temporal.warp(out.depth, T_wc64, K_t)
                img = temporal.blend(img, hist, valid, 1 - keep)  # stable input for the generator
            if stab is not None or dump_dir is not None or app_cache is not None:
                T_wc64 = torch.tensor(T_we @ T_ego_cam, dtype=torch.float64, device=dev)
                car_d3 = render(car_w, car_rgb, car_rad, K_t, T_cw, W, H, max_radius_px=7, fill_holes=0, near=0.5).depth
                ego_mask = torch.isfinite(car_d3) & (car_d3 <= out.depth + 0.05)
                vb = getattr(source, "vehicle_boxes", None)
                vb_now = None if vb is None else dict(vb, c=vb["c"] + vb["v"] * float(t - getattr(source, "vehicle_boxes_t", t_ref or t)))
                if dump_dir is not None:
                    # W76: which pixels show a mover or our own car (drawn on top after the video fixer)
                    mm_ = render(torch.cat([mov_xyz_d, car_w]), torch.ones(mov_xyz_d.shape[0] + car_w.shape[0], 3, device=dev),
                                 torch.cat([mov_rad_d, car_rad]), K_t, T_cw, W, H, max_radius_px=cfg.get("max_radius_px", 5),
                                 fill_holes=1, near=0.5).depth
                    mover_px = torch.isfinite(mm_) & (mm_ <= out.depth + 0.15)
                    np.savez_compressed(dump_dir / f"{fs.tick_idx:05d}.npz", img=(img.clamp(0, 1) * 255).byte().cpu().numpy(),
                                        depth=out.depth.half().cpu().numpy(), T_wc=T_wc64.cpu().numpy(), K=K_t.cpu().numpy(),
                                        alpha=(alpha_map.clamp(0, 1) * 255).byte().cpu().numpy(), mover=mover_px.cpu().numpy(),
                                        T_ego_cam=T_ego_cam, t=t, ego=ego_mask.cpu().numpy(),
                                        **({} if vb_now is None else {f"box_{k}": v_.cpu().numpy() for k, v_ in vb_now.items() if torch.is_tensor(v_)}))
            if stab is not None:
                T_ec64 = torch.tensor(T_ego_cam, dtype=torch.float64, device=dev)
                s_hist, s_valid, s_mover = stab.warp(out.depth, T_wc64, K_t, t, T_ec64, ego_mask, vb_now)
                if s_mover is not None and n_dyn > 0 and cfg.get("stab_all_movers", False):
                    # W60: EVERY moving thing (object memory + change-detected movers), not only boxed cars, plus a
                    # ring around it, takes fresh content: no trailing copies / clipped edges across frames
                    dxyz = dyn_xyz
                    dd = render(dxyz, torch.ones_like(dxyz), torch.full((dxyz.shape[0],), 0.05, device=dev), K_t, T_cw,
                                W, H, max_radius_px=6, fill_holes=1, near=0.5).depth
                    mpx = torch.isfinite(dd) & (dd <= out.depth + 0.3)
                    r_ = int(cfg.get("stab_mover_ring_px", 9))
                    mpx = F.max_pool2d(mpx.float()[None, None], 2 * r_ + 1, 1, r_)[0, 0] > 0
                    # W64: tracked (boxed) cars keep a rigidly warped history (they flickered with fresh content
                    # every frame); only untracked movers + the ring take fresh content (stab.fresh)
                    stab.fresh = mpx & ~s_mover
                    if dump_dir is not None:
                        np.save(dump_dir / f"{fs.tick_idx:05d}_mpx.npy", np.packbits(mpx.cpu().numpy()))
                img = stab.guide(img, s_hist, s_valid)
            if os.environ.get("RV_PROF_GEO") and dev.type == "cuda":
                torch.cuda.synchronize()
            t_rf = time.perf_counter()
            rlap("r_stab_warp")
            if refiner is not None:  # final pass: pretrained one-step img2img diffusion
                ref_ = None
                if cfg.get("refine") == "rvfixer" and len(fs.images):  # real photo from the camera looking where we look
                    ax_ = (T_ego_cam[:3, 2])
                    rc_ = max(fs.images, key=lambda c_: float(fs.T_ego_cam[c_][:3, 2] @ ax_))
                    ri_ = fs.images[rc_]
                    rs_ = max(W / ri_.shape[1], H / ri_.shape[0])
                    ri_ = cv2.resize(ri_, (int(round(ri_.shape[1] * rs_)), int(round(ri_.shape[0] * rs_))), interpolation=cv2.INTER_AREA)
                    ry_, rx_ = (ri_.shape[0] - H) // 2, (ri_.shape[1] - W) // 2
                    ref_ = torch.from_numpy(np.ascontiguousarray(ri_[ry_:ry_ + H, rx_:rx_ + W])).to(dev).float() / 255
                img_raw_ = img.clamp(0, 1)
                r_hist_ = r_valid_ = None
                if res_stab is not None:
                    r_hist_, r_valid_, _ = res_stab.warp(out.depth, T_wc64, K_t, t, torch.tensor(T_ego_cam, dtype=torch.float64, device=dev),
                                                         ego_mask, vb_now)
                if res_stab is not None and r_hist_ is not None and fs.tick_idx % refine_every != 0:
                    # r34: between key frames the fixer does not run. What it CHANGED on the last key frame (output
                    # minus input) is carried along the scene motion and added to this frame's render: the same
                    # correction stays on the same surface (no re-invention per frame), at a third of the cost
                    r_ = torch.where(r_valid_[..., None], r_hist_, torch.full_like(r_hist_, 0.5))
                    img = (img_raw_ + (r_ - 0.5) * 2.0).clamp(0, 1)
                    res_stab.push(r_.clamp(0, 1))
                else:
                    if hasattr(refiner, "set_aux"):
                        refiner.set_aux(alpha_map, out.depth)
                    img = refiner(img.clamp(0, 1), keep if cfg.get("refine_mode", "masked") == "masked" else None,
                                  **({"ref": ref_} if ref_ is not None else {}))
                    if res_stab is not None:
                        res_stab.push(((img - img_raw_) * 0.5 + 0.5).clamp(0, 1))
                if mover_fixer is not None and mov_xyz_d.shape[0] > 0:
                    ax_ = (T_ego_cam[:3, 2])
                    rc_ = max(fs.images, key=lambda c_: float(fs.T_ego_cam[c_][:3, 2] @ ax_))
                    ri_ = fs.images[rc_]
                    rs_ = max(W / ri_.shape[1], H / ri_.shape[0])
                    ri_ = cv2.resize(ri_, (int(round(ri_.shape[1] * rs_)), int(round(ri_.shape[0] * rs_))), interpolation=cv2.INTER_AREA)
                    ry_, rx_ = (ri_.shape[0] - H) // 2, (ri_.shape[1] - W) // 2
                    mref_ = torch.from_numpy(np.ascontiguousarray(ri_[ry_:ry_ + H, rx_:rx_ + W])).to(dev).float() / 255
                    mo_ = mover_fixer(img_raw_, None, ref=mref_)
                    if cfg.get("mover_fixer_unseen_only", False):  # g4: only where a predicted (never seen) part shows
                        mx_, mr_ = mov_xyz_d[mov_xyz_d.shape[0] - n_compl_:], mov_rad_d[mov_rad_d.shape[0] - n_compl_:]
                    else:
                        mx_, mr_ = mov_xyz_d, mov_rad_d
                    if mx_.shape[0] > 0:
                        md_ = render(mx_, torch.ones_like(mx_), mr_, K_t, T_cw, W, H,
                                     max_radius_px=cfg.get("max_radius_px", 5), fill_holes=1, near=0.5).depth
                        mm_ = (torch.isfinite(md_) & (md_ <= out.depth + 0.15)).float()[None, None]
                        mu_ = float(cfg.get("mover_fixer_min_unseen", 0.0))
                        if mu_ > 0 and n_compl_ > 0:
                            # g8: per car (connected blob of car pixels): repaint it only when at least this share of
                            # what you see is the predicted, never-observed body; well-observed cars stay untouched
                            cg_ = render(mov_xyz_d[mov_xyz_d.shape[0] - n_compl_:], torch.ones(n_compl_, 3, device=dev),
                                         mov_rad_d[mov_rad_d.shape[0] - n_compl_:], K_t, T_cw, W, H,
                                         max_radius_px=cfg.get("max_radius_px", 5), fill_holes=1, near=0.5).depth
                            un_ = (torch.isfinite(cg_) & (cg_ <= out.depth + 0.15)).cpu().numpy()
                            he_ = int(cfg.get("mover_fixer_hole_erode_px", 0))
                            if he_ > 0:  # g10: count only SOLID unseen areas (a real hole), not underlay glimpsed between points
                                un_ = cv2.erode(un_.astype(np.uint8), np.ones((2 * he_ + 1, 2 * he_ + 1), np.uint8)) > 0
                            mn_ = (mm_[0, 0] > 0).cpu().numpy().astype(np.uint8)
                            nl_, lab_ = cv2.connectedComponents(mn_, connectivity=8)
                            if nl_ > 1:
                                tot_ = np.bincount(lab_.ravel(), minlength=nl_).astype(np.float64)
                                uns_ = np.bincount(lab_.ravel(), weights=(un_ & (mn_ > 0)).ravel().astype(np.float64), minlength=nl_)
                                ok_ = (uns_ / np.maximum(tot_, 1)) >= mu_
                                ok_[0] = False
                                if fs.tick_idx % 50 == 0:  # gate statistics: share of predicted body per car blob
                                    big_ = [(int(tot_[i_]), round(float(uns_[i_] / tot_[i_]), 2)) for i_ in range(1, nl_) if tot_[i_] > 1500]
                                    log.info("mover gate tick %d (px, unseen share): %s", fs.tick_idx, sorted(big_, reverse=True)[:14])
                                mm_ = torch.from_numpy(ok_[lab_]).to(dev).float()[None, None]
                        elif mu_ > 0:
                            mm_ = torch.zeros_like(mm_)
                        r_ = int(cfg.get("mover_fixer_ring_px", 6))
                        mm_ = F.max_pool2d(mm_, 2 * r_ + 1, 1, r_)
                        mm_ = F.avg_pool2d(mm_, 2 * r_ + 1, 1, r_)[0, 0, ..., None]
                        if cfg.get("mover_fixer_keep_colour", False) and not cfg.get("mover_fixer_unseen_only", False):
                            # g6: the car keeps its OBSERVED colour (the model drifted every car towards blue); the model
                            # only adds shape / detail. Low-frequency chroma of the real (non-predicted) car pixels,
                            # spread over the car, replaces the model's low-frequency chroma
                            ma_ = (torch.isfinite(md_) & (md_ <= out.depth + 0.15)).float()  # every car pixel
                            ow_ = ma_
                            if n_compl_ > 0:  # observed car pixels only (no predicted underlay)
                                cd_ = render(mov_xyz_d[mov_xyz_d.shape[0] - n_compl_:], torch.ones(n_compl_, 3, device=dev),
                                             mov_rad_d[mov_rad_d.shape[0] - n_compl_:], K_t, T_cw, W, H,
                                             max_radius_px=cfg.get("max_radius_px", 5), fill_holes=1, near=0.5).depth
                                ow_ = ow_ * (~(torch.isfinite(cd_) & (cd_ <= out.depth + 0.15))).float()
                            k_ = int(cfg.get("mover_fixer_colour_px", 31)) | 1
                            bl_ = lambda x_: F.avg_pool2d(F.avg_pool2d(x_, k_, 1, k_ // 2), k_, 1, k_ // 2)  # noqa: E731
                            im_ = lambda x_: x_.permute(2, 0, 1)[None]  # noqa: E731
                            ch_ = lambda x_: im_(x_ - x_.mean(-1, keepdim=True))  # noqa: E731  (chroma: rgb - grey)
                            wb_, wa_ = bl_(ow_[None, None]), bl_(ma_[None, None])
                            # g7: where real car pixels are near, colour AND brightness follow them; elsewhere (only the
                            # predicted body shows) at least the tint follows the render (neutral), not the model
                            wg_ = (wb_ / 0.25).clamp(0, 1)
                            cor_ = (bl_(im_(img_raw_) * ow_[None, None]) / wb_.clamp_min(1e-3) - bl_(im_(mo_))) * wg_
                            cor_ = cor_ + (bl_(ch_(img_raw_) * ma_[None, None]) / wa_.clamp_min(1e-3) - bl_(ch_(mo_))) \
                                * (1 - wg_) * (wa_ > 0.02).float()
                            mo_ = (mo_ + cor_[0].permute(1, 2, 0)).clamp(0, 1)
                        img = img * (1 - mm_) + mo_ * mm_
                if cfg.get("refine") in ("rvfixer", "rvfix") and stab is not None:  # our car is a 3D model the completer never saw
                    img = torch.where(ego_mask[..., None], img_map, img)
            if os.environ.get("RV_PROF_GEO") and dev.type == "cuda":
                torch.cuda.synchronize()
                prof.add("refine", (time.perf_counter() - t_rf) * 1e3)
            if app_cache is not None and refiner is not None:
                app_cache.update(scene_xyz, scene_rgb, img.clamp(0, 1), out.depth, K_t, T_cw, t,
                                 mask=None if ego_mask is None else ~ego_mask)
            if stab is not None:
                img = stab.blend(img, s_hist, s_valid, s_mover)
                stab.push(img.clamp(0, 1))
            ft_ = cfg.get("fixer_trust_m", 0.0)
            if ft_ > 0 and (refiner is not None or stab is not None):
                # W75: where the map itself is solid and was seen from close, the rendered map IS the picture: real
                # texture, fixed in the world, steady. The fixer smoothed it and drew straight lines that are not there,
                # and the history blend softened it. Both now only act where the map is thin, far or filled in.
                solid = (alpha_map > 0.97) & torch.isfinite(depth_map)
                solid = -F.max_pool2d(-solid.float()[None, None], 9, 1, 4)[0, 0]  # 4 px in from every hole / edge
                w_t = solid * ((ft_ * 1.5 - torch.where(torch.isfinite(depth_map), depth_map, torch.full_like(depth_map, 1e6)))
                               / (ft_ * 0.5)).clamp(0, 1)
                w_t = F.avg_pool2d(F.pad(w_t[None, None], (6, 6, 6, 6), mode="replicate"), 13, 1)[0, 0][..., None]
                img = img_map * w_t + img * (1 - w_t)
                if stab is not None:
                    stab.push(img.clamp(0, 1))
            if temporal is not None and keep is not None:
                img = temporal.blend(img, hist, valid, 1 - keep)
                temporal.push(img.clamp(0, 1), out.depth, T_wc64, K_t)
            rlap("r_refine_blend")
            img = (img * 255).to(torch.uint8).cpu().numpy()
        hud = {
            "num_ticks": h.num_ticks, "t": (fs.tick_ts_ns - t0_ns) / 1e9,
            "fps": 1.0 / np.mean(tick_wall[-30:]) if tick_wall else 0.0,
            "target_hz": h.tick_rate_hz * h.speed, "dropped": h.stats.ticks_dropped,
            "n_static": n_static, "n_dynamic": n_dyn, "geometry": f"geometry: {source.name}",
            "stages": {k: prof.recent(k) for k in ("decode", "geometry", "geo_age", "render", "compose")},
        }
        # compose + encode on a second worker; the main thread only shows the finished frame (GUI must stay here)
        if composing is not None:
            frame = composing.result()  # backpressure: at most one frame in flight
            if not args.headless:
                cv2.imshow("reality-view", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                cam.handle_key(key)
        composing = display_worker.submit(compose_and_write, fs_full, img, T_ego_cam.copy(), hud)
        prof.add("tick_total", (time.perf_counter() - wall) * 1e3 + fs.decode_ms)
        duty = float(os.environ.get("RV_DUTY", cfg.get("gpu_duty", 1.0)))
        if duty < 1.0:  # thermal duty cycle: idle (1/duty - 1) x the tick's work time (this Spark overheats at 100%)
            time.sleep((time.perf_counter() - wall) * (1.0 / duty - 1.0))

    if composing is not None:
        composing.result()
    display_worker.shutdown(wait=True)
    encode_worker.shutdown(wait=True)
    worker.shutdown(wait=True)
    if writer is not None:
        writer.release()
    if args.save_world:
        wd_ = Path(args.save_world).expanduser()
        st_ = gmap.visible_static()
        np.savez(wd_ / "static.npz", xyz=st_.xyz.cpu().numpy().astype(np.float32),
                 rgb=(st_.rgb.clamp(0, 1) * 255).byte().cpu().numpy(), radius=st_.radius.cpu().numpy().astype(np.float16),
                 hfov_deg=float(cfg.get("hfov_deg", 75.0)), max_radius_px=int(cfg.get("max_radius_px", 5)),
                 fill_holes=int(cfg.get("fill_holes", 2)), near=float(cfg.get("near_m", 2.0)))
        log.info(f"world saved: {len(st_)} static points -> {wd_}")
        arc_ = gmap.archive_arrays()
        xyz_f = st_.xyz.cpu().numpy().astype(np.float32)
        rgb_f = (st_.rgb.clamp(0, 1) * 255).byte().cpu().numpy()
        rad_f = st_.radius.cpu().numpy().astype(np.float16)
        if arc_ is not None and len(arc_[0]):
            xyz_f, rgb_f, rad_f = (np.concatenate([a_, b_]) for a_, b_ in zip(arc_, (xyz_f, rgb_f, rad_f)))
        np.savez(wd_ / "world_map.npz", xyz=xyz_f, rgb=rgb_f, radius=rad_f)
        log.info(f"full map of the drive: {len(xyz_f)} points ({0 if arc_ is None else len(arc_[0])} from the archive) -> {wd_ / 'world_map.npz'}")
    cv2.destroyAllWindows()
    h.close()
    lat = prof.summary()
    metrics = {
        "log_id": h.log_id, "device": dev.type, "geometry": source.name, "render": [W, H],
        "tick_rate_hz": h.tick_rate_hz, "speed": h.speed,
        "achieved_rate_hz": float(1.0 / np.mean(tick_wall)) if tick_wall else 0.0,
        "harness": h.stats.summary(), "latency_ms": lat,
        "gaussians_final": {"static": n_static, "dynamic": n_dyn},
    }
    write_metrics(run, metrics)
    log.info(f"achieved {metrics['achieved_rate_hz']:.2f} Hz, dropped {h.stats.ticks_dropped}/{h.stats.ticks_total}, gaussians {n_static} static / {n_dyn} dynamic")
    for k, v in lat.items():
        log.info(f"  {k:<10s} p50 {v['p50']:6.1f}  p95 {v['p95']:6.1f}  max {v['max']:6.1f} ms")
    if getattr(source, "fused_hist", None):
        fh = source.fused_hist
        log.info(f"tsdf: fused depth used for {100 * np.mean(fh):.0f} % of valid pixels (first {100 * fh[0]:.0f} %, last {100 * fh[-1]:.0f} %)")
    if (getattr(source, "cam_gain_eff", None) or getattr(source, "cam_gain", None)):
        log.info("camera gains: " + ", ".join(f"{c}: {[round(float(x), 3) for x in g]}" for c, g in source.cam_gain.items()))
    log.info(f"run dir: {run}")


if __name__ == "__main__":
    main()
