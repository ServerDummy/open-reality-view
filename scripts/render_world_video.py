#!/usr/bin/env python
"""Offline chase-cam video of a saved drive (run_live.py --save_world DIR): smooth, at any frame rate, no popping.

The live pipeline only knows the past and updates the map a few times a second, so the world pops and moving cars
freeze between geometry updates. Offline we know the whole drive:
  - static world: the full map of the drive (everything ever seen, ahead of the car too), cleaned once;
  - camera + our car: the saved ego poses, interpolated to the output rate (cubic position, unwrapped yaw);
  - other road users: each geometry update's mover points are carried with the ego motion until the next update,
    then cross-faded into it (on a highway traffic moves roughly with us; world-fixed movers jump ~8 m per update).

  python scripts/render_world_video.py --world /path/to/world --out out.mp4 [--fps 36] [--width 1920]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rv.compose.background import background  # noqa: E402
from rv.compose.cleanup import clean_render, ground_offset  # noqa: E402
from rv.compose.fill import ground_fill, push_pull  # noqa: E402
from rv.geometry.camera import intrinsics_from_fov, look_at  # noqa: E402
from rv.runtime.device import pick_device  # noqa: E402
from rv.runtime.video import VideoWriter  # noqa: E402
from rv.splat.raster_metal import render  # noqa: E402
from rv.viz.full_map import clean_map, load_full_map  # noqa: E402


def yaw_of(T: np.ndarray) -> float:
    return float(np.arctan2(T[1, 0], T[0, 0]))


def pose(xy_z: np.ndarray, yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = xy_z
    return T


AP_NAMES = {0: ("Manual", (170, 170, 170)), 1: ("FSD (Supervised)", (255, 140, 30)), 2: ("Autosteer", (255, 140, 30)),
            3: ("TACC", (200, 200, 200))}  # BGR


def draw_path(img: np.ndarray, own: np.ndarray, K: np.ndarray, T_cw: np.ndarray, sp_pos, sp_yaw, t: float, t_end: float,
              gz: float, color, horizon_s: float = 6.0, half_w: float = 0.95) -> None:
    """The car's own path over the next seconds as a ribbon on the road (Autopilot-visualisation style), fading out
    with distance, never drawn over our own car."""
    ss = np.linspace(0.0, min(horizon_s, max(t_end - t, 0.0)), 60)
    if len(ss) < 2 or ss[-1] <= 0.1:
        return
    P = sp_pos(t + ss)
    yw = sp_yaw(t + ss)
    n = np.stack([-np.sin(yw), np.cos(yw), np.zeros_like(yw)], 1)
    g = np.array([0, 0, 1.0])
    L = P + n * half_w
    R = P - n * half_w
    L[:, 2] = gz + 0.03
    R[:, 2] = gz + 0.03

    def proj(X):
        c = X @ T_cw[:3, :3].T + T_cw[:3, 3]
        ok = c[:, 2] > 0.5
        uv = (c[:, :2] / np.maximum(c[:, 2:3], 1e-3)) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
        return uv, ok

    uL, oL = proj(L)
    uR, oR = proj(R)
    H, W = img.shape[:2]
    alpha = np.zeros((H, W), np.float32)
    for i in range(len(ss) - 1):
        if not (oL[i] and oL[i + 1] and oR[i] and oR[i + 1]):
            continue
        quad = np.array([uL[i], uL[i + 1], uR[i + 1], uR[i]], np.int32)
        a = 0.55 * (1 - ss[i] / ss[-1]) ** 0.7
        cv2.fillPoly(alpha, [quad], float(a))
    alpha = cv2.GaussianBlur(alpha, (0, 0), 1.2) * (~own)
    img[:] = (img * (1 - alpha[..., None]) + np.array(color, np.float32) * alpha[..., None]).astype(img.dtype)


def draw_hud(img: np.ndarray, row) -> None:
    """Speed, Autopilot state, steering wheel, pedals, blinkers, gear (from the clip's SEI telemetry)."""
    H, W = img.shape[:2]
    s = W / 1920
    x0, y0, w, h = int(30 * s), int(30 * s), int(430 * s), int(190 * s)
    roi = img[y0:y0 + h, x0:x0 + w]
    roi[:] = (roi * 0.45).astype(img.dtype)
    font = cv2.FONT_HERSHEY_DUPLEX
    mph = float(row.vehicle_speed_mps) * 2.23694
    cv2.putText(img, f"{mph:.0f}", (x0 + int(20 * s), y0 + int(95 * s)), font, 2.6 * s, (255, 255, 255), max(2, int(3 * s)), cv2.LINE_AA)
    cv2.putText(img, "MPH", (x0 + int(24 * s), y0 + int(130 * s)), font, 0.7 * s, (200, 200, 200), 1, cv2.LINE_AA)
    gear = {0: "P", 1: "D", 2: "R", 3: "N"}.get(int(row.gear_state), "?")
    cv2.putText(img, gear, (x0 + int(130 * s), y0 + int(130 * s)), font, 0.7 * s, (255, 255, 255), 1, cv2.LINE_AA)
    name, col = AP_NAMES.get(int(row.autopilot_state), ("?", (200, 200, 200)))
    cv2.putText(img, name, (x0 + int(20 * s), y0 + int(172 * s)), font, 0.75 * s, col, max(1, int(2 * s)), cv2.LINE_AA)
    # steering wheel, rotated by the real wheel angle
    cx, cy, r = x0 + int(250 * s), y0 + int(75 * s), int(42 * s)
    a = np.deg2rad(-float(row.steering_wheel_angle))
    cv2.circle(img, (cx, cy), r, (255, 255, 255), max(2, int(4 * s)), cv2.LINE_AA)
    for ang in (np.pi / 2, np.pi + 0.35, -0.35):  # three spokes
        e = (int(cx + r * np.cos(ang + a)), int(cy + r * np.sin(ang + a)))
        cv2.line(img, (cx, cy), e, (255, 255, 255), max(2, int(3 * s)), cv2.LINE_AA)
    cv2.putText(img, f"{float(row.steering_wheel_angle):+.0f} deg", (cx - int(38 * s), cy + r + int(26 * s)), font, 0.55 * s,
                (220, 220, 220), 1, cv2.LINE_AA)
    # accelerator bar + brake light
    bx, by, bw, bh = x0 + int(330 * s), y0 + int(30 * s), int(26 * s), int(100 * s)
    cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (120, 120, 120), 1)
    acc = float(np.clip(row.accelerator_pedal_position, 0, 100)) / 100.0
    cv2.rectangle(img, (bx, by + int(bh * (1 - acc))), (bx + bw, by + bh), (90, 220, 90), -1)
    cv2.putText(img, "ACC", (bx - int(4 * s), by + bh + int(22 * s)), font, 0.5 * s, (200, 200, 200), 1, cv2.LINE_AA)
    brk = bool(row.brake_applied)
    cv2.circle(img, (bx + int(70 * s), by + int(50 * s)), int(14 * s), (40, 40, 230) if brk else (70, 70, 70), -1, cv2.LINE_AA)
    cv2.putText(img, "BRK", (bx + int(54 * s), by + bh + int(22 * s)), font, 0.5 * s, (200, 200, 200), 1, cv2.LINE_AA)
    # blinkers
    for on, d in ((bool(row.blinker_on_left), -1), (bool(row.blinker_on_right), 1)):
        c = (80, 230, 80) if on else (70, 70, 70)
        tx = cx + d * int(70 * s)
        tri = np.array([[tx + d * int(14 * s), cy], [tx, cy - int(10 * s)], [tx, cy + int(10 * s)]], np.int32)
        cv2.fillPoly(img, [tri], c, cv2.LINE_AA)



def drop_baked_movers(sx, sc, sr, updates, Ts, ts, pos, dev, cell: float = 0.4, lo: float = 0.3, hi: float = 4.0):
    """Static points 0.3-4 m above the road inside any cell a mover ever occupied: a car the segmenter missed in one
    frame and that got baked into the map (the live map carves these later; the full map of the drive keeps them).
    The road surface itself stays (below `lo`)."""
    from scipy.spatial import cKDTree

    occ = []
    for t_u, xyz_e, _, _ in updates:  # mover points back to world at their update time
        if not len(xyz_e):
            continue
        T = Ts[int(np.clip(np.searchsorted(ts, t_u), 0, len(Ts) - 1))]
        occ.append(xyz_e @ T[:3, :3].T + T[:3, 3])
    if not occ:
        return sx, sc, sr
    occ = np.concatenate(occ)
    road_z = pos[:, 2] - 0.33  # ego frame sits ~0.33 m above the road
    tree = cKDTree(pos[:, :2])
    keys = {tuple(k) for k in np.floor(occ / cell).astype(np.int64)}
    p = sx.cpu().numpy()
    h = p[:, 2] - road_z[tree.query(p[:, :2])[1]]
    q = np.floor(p / cell).astype(np.int64)
    cand = np.nonzero((h > lo) & (h < hi))[0]
    hit = np.array([tuple(k) in keys for k in q[cand]], bool)
    drop = np.zeros(len(p), bool)
    drop[cand[hit]] = True
    keep = torch.from_numpy(~drop).to(dev)
    print(f"removed {int(drop.sum())} baked-in mover points from the static map", flush=True)
    return sx[keep], sc[keep], sr[keep]


def bowl_depth(K: torch.Tensor, T_wc: np.ndarray, H: int, W: int, ego_xy: np.ndarray, gz: float, R: float) -> torch.Tensor:
    """z-depth of the proxy 'bowl' (surround-view style): the road plane out to R metres from the car, then a
    vertical wall at R. Every ray hits it, so pixels without 3D geometry still get a surface to paint photos on."""
    dev = K.device
    vv, uu = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32) + 0.5,
                            torch.arange(W, device=dev, dtype=torch.float32) + 0.5, indexing="ij")
    rc = torch.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], torch.ones_like(uu)], -1)  # z = 1
    Rw = torch.tensor(T_wc[:3, :3], dtype=torch.float32, device=dev)
    o = torch.tensor(T_wc[:3, 3], dtype=torch.float32, device=dev)
    r = rc @ Rw.T
    d_g = torch.where(r[..., 2] < -1e-4, (gz - o[2]) / r[..., 2], torch.full_like(uu, 1e9))
    c = torch.tensor(ego_xy, dtype=torch.float32, device=dev)
    oc = o[:2] - c
    a = (r[..., :2] ** 2).sum(-1)
    b = 2 * (r[..., :2] * oc).sum(-1)
    cc = (oc ** 2).sum() - R * R  # < 0: camera inside the wall
    d_w = (-b + torch.sqrt((b * b - 4 * a * cc).clamp(min=0))) / (2 * a).clamp(min=1e-9)
    gp = o[:2] + d_g[..., None] * r[..., :2]
    on_ground = (d_g > 0) & (((gp - c) ** 2).sum(-1) < R * R)
    return torch.where(on_ground, d_g, d_w)


class PhotoTexturer:
    """Re-colour every rendered pixel from the real camera photos of that moment (rv.compose.projective_texture),
    with the bowl as fallback surface, so missing geometry shows the real scenery instead of a grey void."""

    def __init__(self, log_path: str, dev: torch.device, stride: int = 4, bowl_r: float = 45.0):
        from rv.data.tesla_log import TeslaLog

        self.log = TeslaLog(log_path)
        self.cams = list(self.log.cameras)
        self.dev, self.stride, self.R = dev, stride, bowl_r
        self.seq0 = self.log.cam_ts["front"]
        self._vcache: dict = {}
        self.past_dt = (0.5, 1.0, 1.5)  # the front camera a moment ago fills the blind wedges beside it (tier 1)
        self.past_logs = [TeslaLog(log_path, cameras=("front",)) for _ in self.past_dt]

    def _valid(self, c: str, shape, gh: int, gw: int) -> torch.Tensor:
        """Grid cells inside the undistorted image (fisheye -> pinhole leaves black corners), eroded by a cell."""
        key = (c, gh, gw)
        if key not in self._vcache:
            white = np.full((self.log.calib[c].height, self.log.calib[c].width, 3), 255, np.uint8)
            m = self.log._undistort(c, white)[..., 0] > 250
            m = cv2.resize(m.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
            g = torch.from_numpy(m[: gh * self.stride: self.stride, : gw * self.stride: self.stride].copy()).to(self.dev).float()
            g = -F.max_pool2d(-g[None, None], 5, 1, 2)[0, 0]  # erode
            self._vcache[key] = g > 0.5
        return self._vcache[key]

    def _soft(self, c: str, shape) -> torch.Tensor:
        """Full-res weight 0 at the image / fisheye border rising to 1 over `feather` px: cameras cross-fade instead
        of showing their edges."""
        key = ("soft", c, shape[:2])
        if key not in self._vcache:
            white = np.full((self.log.calib[c].height, self.log.calib[c].width, 3), 255, np.uint8)
            m = self.log._undistort(c, white)[..., 0] > 250
            m = cv2.resize(m.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
            m[[0, -1], :] = 0
            m[:, [0, -1]] = 0
            feather = 0.12 * shape[1]
            d = cv2.distanceTransform(m, cv2.DIST_L2, 5)
            w = np.clip(d / feather, 0, 1)
            self._vcache[key] = torch.from_numpy((w * w * (3 - 2 * w)).astype(np.float32)).to(self.dev)  # smoothstep
        return self._vcache[key]

    def blend(self, P: torch.Tensor, srcs: list) -> tuple[torch.Tensor, torch.Tensor]:
        """P H x W x 3 world points -> (rgb, coverage). Every source camera that sees P (in front, inside its image,
        not hidden behind nearer geometry in its depth grid) contributes with its soft edge weight."""
        H, W = P.shape[:2]
        acc = torch.zeros(H, W, 3, device=self.dev)
        wsum = torch.zeros(H, W, device=self.dev)
        cov = torch.zeros(H, W, device=self.dev)
        for im, soft, K, T_cw, D, tier_w in srcs:
            q = P @ T_cw[:3, :3].T + T_cw[:3, 3]
            z = q[..., 2]
            u = K[0, 0] * q[..., 0] / z.clamp(min=1e-3) + K[0, 2]
            v = K[1, 1] * q[..., 1] / z.clamp(min=1e-3) + K[1, 2]
            h, w = im.shape[1:]
            g = torch.stack([u / w * 2 - 1, v / h * 2 - 1], -1)[None]
            ok = (z > 0.3) & (g[0].abs() <= 1).all(-1)
            col = F.grid_sample(im[None], g, align_corners=False)[0].permute(1, 2, 0)
            wt = F.grid_sample(soft[None, None], g, align_corners=False)[0, 0]
            dg = F.grid_sample(D[None, None], g, mode="nearest", align_corners=False)[0, 0]
            vis = (dg > 0) & (z <= dg * 1.04 + 0.4)  # D = 0: our own body in that camera
            wt = wt * (ok & vis).float()
            acc += col * (wt * tier_w)[..., None]
            wsum += wt * tier_w
            cov = torch.maximum(cov, wt)  # coverage ignores the tier: a past frame still counts as seen
        return acc / wsum.clamp(min=1e-6)[..., None], cov

    def views(self, t_abs: float, T_we: np.ndarray, gz: float, gauss, past=()):
        from rv.compose.projective_texture import TextureViews
        from rv.splat.learned_source import ego_mask_grid
        from rv.splat.raster_metal import depth_multi
        from types import SimpleNamespace

        k = int(np.clip(np.searchsorted(self.seq0, int(t_abs * 1e9)), 0, len(self.seq0) - 1))
        imgs, Kd, Te = {}, {}, {}
        for c in self.cams:
            imgs[c] = self.log.read_image(c, int(self.log.cam_ts[c][min(k, len(self.log.cam_ts[c]) - 1)]))
            Kd[c] = self.log.scaled_K(c, imgs[c].shape[1], imgs[c].shape[0])
            Te[c] = self.log.calib[c].T_ego_cam
        fs = SimpleNamespace(images=imgs, K=Kd, T_ego_cam=Te, T_world_ego_at_image={c: T_we for c in self.cams})
        s = self.stride
        sizes = [(imgs[c].shape[0] // s, imgs[c].shape[1] // s) for c in self.cams]
        GH, GW = max(z[0] for z in sizes), max(z[1] for z in sizes)
        Ks = torch.tensor(np.stack([Kd[c] for c in self.cams]), dtype=torch.float32, device=self.dev) / s
        Ks[:, 2, 2] = 1.0
        T_wc = [T_we @ Te[c] for c in self.cams]
        T_cw = torch.tensor(np.stack([np.linalg.inv(T) for T in T_wc]), dtype=torch.float32, device=self.dev)
        depths = depth_multi(gauss[0], gauss[2], T_cw, Ks, sizes, max_radius_px=3.0)
        D = torch.zeros(len(self.cams), GH, GW, device=self.dev)
        for i, c in enumerate(self.cams):
            gh, gw = sizes[i]
            d = torch.where(torch.isfinite(depths[i]), depths[i], torch.full_like(depths[i], 1e4))
            d = -F.max_pool2d(-d[None, None], 3, 1, 1)[0, 0]
            d = torch.minimum(d, bowl_depth(Ks[i], T_wc[i], gh, gw, T_we[:2, 3], gz, self.R))
            ego = torch.from_numpy(ego_mask_grid(Ks[i].cpu().numpy().astype(np.float64), Te[c], gh, gw, body=True)).to(self.dev)
            ego = ego | ~self._valid(c, imgs[c].shape, gh, gw)
            D[i, :gh, :gw] = torch.where(ego, torch.zeros_like(d), d)
        def src(im, c, Kp, T_wc_, Dg, tw):
            t_ = torch.from_numpy(np.ascontiguousarray(im)).to(self.dev).permute(2, 0, 1).float() / 255
            Kt = torch.tensor(Kp, dtype=torch.float32, device=self.dev)
            Kg = Kt / s
            Kg[2, 2] = 1.0
            # depth grid is at stride s: express it in full-res pixels for the lookup by upsampling
            Dfull = F.interpolate(Dg[None, None], size=im.shape[:2], mode="nearest")[0, 0]
            return (t_, self._soft(c, im.shape), Kt, torch.tensor(np.linalg.inv(T_wc_), dtype=torch.float32, device=self.dev),
                    Dfull, tw)

        srcs = [src(imgs[c], c, Kd[c], T_wc[i], D[i, :sizes[i][0], :sizes[i][1]], 1.0) for i, c in enumerate(self.cams)]
        for (dt, T_p), lg in zip(past, self.past_logs):  # the front camera a moment ago: fills blind spots only
            kp = int(np.clip(np.searchsorted(self.seq0, int((t_abs - dt) * 1e9)), 0, len(self.seq0) - 1))
            im = lg.read_image("front", int(lg.cam_ts["front"][kp]))
            Kp = lg.scaled_K("front", im.shape[1], im.shape[0])
            T_wc_p = T_p @ lg.calib["front"].T_ego_cam
            Kps = torch.tensor(Kp, dtype=torch.float32, device=self.dev) / s
            Kps[2, 2] = 1.0
            d = bowl_depth(Kps, T_wc_p, im.shape[0] // s, im.shape[1] // s, T_we[:2, 3], gz, self.R)
            srcs.append(src(im, "front", Kp, T_wc_p, d, 0.03 / (1.0 + dt)))
        return srcs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=36.0)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--dist", type=float, default=11.0, help="chase camera: metres behind the car")
    ap.add_argument("--height", type=float, default=4.5, help="chase camera: metres above the road")
    ap.add_argument("--look", type=float, default=14.0, help="chase camera: look-at point metres ahead of the car")
    ap.add_argument("--yaw_smooth_s", type=float, default=0.6, help="camera heading lag (s): no twitch on steering noise")
    ap.add_argument("--skip_s", type=float, default=2.0, help="skip the start (the map behind the car is still empty)")
    ap.add_argument("--frames", type=int, default=0, help="render only this many frames (tests)")
    ap.add_argument("--bowl_only", action="store_true", help="static world = the bowl only (surround-view style); 3D movers + own car")
    ap.add_argument("--sky_h", type=float, default=22.0, help="bowl wall above this height (m) shows the sky gradient")
    ap.add_argument("--car_paint", help="own-car body colour 'r,g,b' 0-1, e.g. 0.12,0.28,0.62 (blue)")
    ap.add_argument("--hybrid", type=float, default=0.0,
                    help="metres: keep the 3D map's road surface out to this radius, real photos on the bowl beyond")
    ap.add_argument("--geo3d", action="store_true",
                    help="3D: flat road plane + the map's above-road geometry, photo-painted; bowl only as far backdrop")
    ap.add_argument("--bowl_r", type=float, default=45.0, help="bowl / backdrop radius (m)")
    ap.add_argument("--overlay", action="store_true", help="driven-path ribbon + HUD (speed, steering, pedals, FSD state)")
    ap.add_argument("--photo_log", help="TeslaCam log (teslacam_to_rv.py output): paint the real photos onto the scene")
    a = ap.parse_args()
    dev = pick_device()
    world = Path(a.world).expanduser()
    W = a.width // 16 * 16
    H = int(round(W * 9 / 16 / 2) * 2)

    z = np.load(world / "static.npz")
    hfov, max_px, near = float(z["hfov_deg"]), int(z["max_radius_px"]), float(z["near"])
    m = load_full_map(world, parked=False)  # parked layer off: on a highway "parked" = slow traffic ghosts
    sx, sc, sr = (torch.from_numpy(m[0]).to(dev), torch.from_numpy(m[1]).to(dev).float() / 255,
                  torch.from_numpy(m[2].astype(np.float32)).to(dev))
    sx, sc, sr = clean_map(sx, sc, sr)
    if a.bowl_only:  # the static map is only used for its ground height below
        sx_full = sx
    print(f"static map: {len(sx)} points", flush=True)

    # per tick: ego pose, our car (ego frame), movers (grouped into geometry updates: unchanged arrays = same update)
    ticks = sorted((world / "ticks").glob("*.npz"))
    ts, Ts, car_e, updates = [], [], None, []  # updates: (t, mover xyz in that tick's ego frame, rgb, radius)
    prev = None
    for f in ticks:
        d = np.load(f)
        T = d["T_we"].astype(np.float64)
        n_car = int(d["n_car"]) if "n_car" in d else 0
        xyz, rgb, rad = d["xyz"], d["rgb"], d["radius"].astype(np.float32)
        mv, cr = slice(0, len(xyz) - n_car), slice(len(xyz) - n_car, len(xyz))
        Ti = np.linalg.inv(T)
        if car_e is None and n_car:
            car_e = (xyz[cr] @ Ti[:3, :3].T + Ti[:3, 3], rgb[cr], rad[cr])
        key = (len(xyz[mv]), float(xyz[mv][:, 0].sum()) if len(xyz[mv]) else 0.0)
        if key != prev:  # a new geometry update: store its movers in that moment's ego frame
            updates.append((float(d["t"]), xyz[mv] @ Ti[:3, :3].T + Ti[:3, 3], rgb[mv], rad[mv]))
            prev = key
        ts.append(float(d["t"]))
        Ts.append(T)
    if (world / "movers").exists():  # raw movers of each geometry update (the live map's dynamic layer jitters)
        updates = []
        for f in sorted((world / "movers").glob("*.npz")):
            d = np.load(f)
            tf = world / "ticks" / f.name  # the tick's pose is the ICP-corrected one the map lives in
            Ti = np.linalg.inv((np.load(tf)["T_we"] if tf.exists() else d["T_we"]).astype(np.float64))
            updates.append((float(d["t"]), d["xyz"] @ Ti[:3, :3].T + Ti[:3, 3], d["rgb"], d["radius"].astype(np.float32)))
    t0 = ts[0]
    ts = np.array(ts) - t0
    updates = [(u[0] - t0,) + tuple(u[1:]) for u in updates]
    print(f"{len(ticks)} ticks, {len(updates)} geometry updates, car {0 if car_e is None else len(car_e[0])} points", flush=True)

    pos = np.array([T[:3, 3] for T in Ts])
    sx, sc, sr = drop_baked_movers(sx, sc, sr, updates, Ts, ts, pos, dev)
    if a.geo3d:  # drop the road layer (the exact plane replaces it) and stray low-confidence specks
        from scipy.spatial import cKDTree

        goff0 = ground_offset(sx, pose(pos[len(pos) // 2], 0.0)) or 0.33
        _, ni = cKDTree(pos[:, :2]).query(sx[:, :2].cpu().numpy())
        h = sx[:, 2].cpu().numpy() - (pos[ni, 2] - goff0)
        g = torch.from_numpy(h > 0.35).to(sx.device)
        sx, sc, sr = sx[g], sc[g], sr[g]
        print(f"geo3d: {int(g.sum())} above-road points", flush=True)
    if a.bowl_only or a.hybrid:
        goff0 = ground_offset(sx, pose(pos[len(pos) // 2], 0.0)) or 0.33
    if a.hybrid:  # keep only the road surface layer of the map (what the accumulated map does well)
        from scipy.spatial import cKDTree

        _, ni = cKDTree(pos[:, :2]).query(sx[:, :2].cpu().numpy())
        h = sx[:, 2].cpu().numpy() - (pos[ni, 2] - goff0)
        g = torch.from_numpy(np.abs(h) < 0.5).to(sx.device)
        sx, sc, sr = sx[g], sc[g], sr[g]
        print(f"hybrid: {int(g.sum())} road-surface points kept", flush=True)
    elif a.bowl_only:
        sx, sc, sr = sx[:0], sc[:0], sr[:0]
    yaw = np.unwrap([yaw_of(T) for T in Ts])
    keep = np.concatenate([[True], np.diff(ts) > 1e-6])
    sp_pos = CubicSpline(ts[keep], pos[keep], axis=0)
    sp_yaw = CubicSpline(ts[keep], yaw[keep])
    if car_e is not None and a.car_paint:  # repaint the grey body panels (ego_car.py paint 0.56,0.57,0.60)
        rgb = np.asarray(car_e[1], np.float32) / 255
        body = (np.ptp(rgb, 1) < 0.10) & (rgb.mean(1) > 0.28)  # light + colourless = paint (glass is dark, lights red)
        shade = rgb[body].mean(1, keepdims=True) / 0.577
        rgb = rgb.copy()
        rgb[body] = np.clip(shade * np.array([float(v) for v in a.car_paint.split(",")]), 0, 1)
        car_e = (car_e[0], (rgb * 255).astype(np.uint8), car_e[2])
    car = None if car_e is None else tuple(torch.from_numpy(np.asarray(v, np.float32)).to(dev) for v in
                                           (car_e[0], car_e[1].astype(np.float32) / 255, car_e[2]))
    upd_t = np.array([u[0] for u in updates])
    upd_gpu = [tuple(torch.from_numpy(np.asarray(v, np.float32)).to(dev) for v in (u[1], u[2].astype(np.float32) / 255, u[3]))
               for u in updates]

    K = torch.tensor(intrinsics_from_fov(W, H, hfov), dtype=torch.float32, device=dev)
    photo = PhotoTexturer(a.photo_log, dev, bowl_r=a.bowl_r) if a.photo_log else None
    tel = None
    if a.overlay:
        import pandas as pd

        tel = pd.read_parquet(Path(a.photo_log).expanduser() / "data" / "telemetry.parquet").sort_values("frame_seq_no").reset_index(drop=True)
    writer = VideoWriter(a.out, a.fps, (W, H))
    mr = max(2, int(round(max_px * W / 1440)))
    cam_yaw = None
    goff = None
    n = int((ts[-1] - a.skip_s) * a.fps)
    n = min(n, a.frames) if a.frames else n
    for k in range(n):
        t = a.skip_s + k / a.fps
        T_we = pose(sp_pos(t), float(sp_yaw(t)))
        # camera heading follows the car's heading with a lag (exponential smoothing at the output rate)
        cy = float(sp_yaw(t))
        cam_yaw = cy if cam_yaw is None else cam_yaw + (cy - cam_yaw) * min(1.0, 1.0 / (a.yaw_smooth_s * a.fps))
        T_cam = pose(sp_pos(t), cam_yaw)
        if goff is None:
            goff = goff0 if (a.bowl_only or a.hybrid or a.geo3d) else (ground_offset(sx, T_we) or 0.33)
        gz = float(T_we[2, 3]) - goff
        eye = (T_cam @ [-a.dist, 0, a.height - goff, 1])[:3]
        tgt = (T_cam @ [a.look, 0, 0.5 - goff, 1])[:3]
        T_wc = look_at(eye, tgt)
        T_cw = torch.tensor(np.linalg.inv(T_wc), dtype=torch.float32, device=dev)
        R = torch.tensor(T_we[:3, :3], dtype=torch.float32, device=dev)
        tr = torch.tensor(T_we[:3, 3], dtype=torch.float32, device=dev)

        dyn = []
        if car is not None:
            dyn.append((car[0] @ R.T + tr, car[1], car[2]))
        j = int(np.searchsorted(upd_t, t, side="right")) - 1
        if j >= 0:  # movers of the latest update, carried with us (in that update's ego frame -> now)
            mx, mc, mrad = upd_gpu[j]
            dyn.append((mx @ R.T + tr, mc, mrad))
        dx = torch.cat([g[0] for g in dyn]) if dyn else sx[:0]
        dc = torch.cat([g[1] for g in dyn]) if dyn else sc[:0]
        dr = torch.cat([g[2] for g in dyn]) if dyn else sr[:0]

        out = render(torch.cat([sx, dx]), torch.cat([sc, dc]), torch.cat([sr, dr]), K, T_cw, W, H,
                     max_radius_px=mr, fill_holes=2, near=near)
        bg = background(K, T_wc, gz, H, W)
        pm = render(dx, dc, dr, K, T_cw, W, H, max_radius_px=mr, fill_holes=1, near=near).depth
        T_wct = torch.tensor(T_wc, dtype=torch.float32, device=dev)
        al, de = clean_render(out.rgb, out.alpha, out.depth, K, T_wct, gz,
                              protect=torch.isfinite(pm) & (pm <= out.depth + 0.05))
        img = ground_fill(out.rgb, al, de, K, T_wct, gz, bg, fade_m=250.0)
        if photo is not None:  # real photos onto the geometry; the bowl where there is none
            from rv.compose.projective_texture import retexture

            bd = bowl_depth(K, T_wc, H, W, T_we[:2, 3], gz, photo.R)
            map_img = img
            if a.hybrid:  # photos go on the movers + bowl; the map road is blended in afterwards
                geo = torch.isfinite(pm) & (pm <= out.depth + 0.05) & (out.alpha > 0.5)
                dep = torch.where(geo, pm, bd)
            elif a.geo3d:  # nearest of: map geometry (median-smoothed depth, no spikes), road plane, far backdrop
                dm = torch.where((out.alpha > 0.5) & torch.isfinite(out.depth), out.depth, torch.full_like(bd, 1e9))
                pad = F.pad(dm[None, None], (3, 3, 3, 3), mode="replicate")
                dm = pad.unfold(2, 7, 1).unfold(3, 7, 1).reshape(H, W, 49).median(-1).values
                geo = dm < bd
                dep = torch.where(geo, dm, bd)
            else:
                geo = (al > 0.5) if not a.bowl_only else torch.isfinite(out.depth) & (out.alpha > 0.5)
                dep = torch.where(geo, de, bd)
            past = [(dt, pose(sp_pos(t - dt), float(sp_yaw(t - dt)))) for dt in photo.past_dt if t - dt >= 0]
            views = photo.views(t + t0, T_we, gz, (torch.cat([sx, dx]), None, torch.cat([sr, dr])), past)
            vv, uu = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32) + 0.5,
                                    torch.arange(W, device=dev, dtype=torch.float32) + 0.5, indexing="ij")
            rx, ry = (uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1]
            P = torch.stack([T_wc[i, 3] + dep * (T_wct[i, 0] * rx + T_wct[i, 1] * ry + T_wct[i, 2]) for i in range(3)], -1)
            tex, cov = photo.blend(P, views)
            car_d = render(dyn[0][0], dyn[0][1], dyn[0][2], K, T_cw, W, H, max_radius_px=mr, fill_holes=1, near=0.5).depth \
                if car is not None else torch.full_like(dep, float("inf"))
            own = torch.isfinite(car_d) & (car_d <= dep + 0.05)  # our car stays the 3D model
            hgt = P[..., 2] - gz
            # what no camera sees: road continues the nearby road, high up becomes sky; soft, never a hard edge
            split = 6.0
            low = ((split + 3 - hgt) / 6).clamp(0, 1)  # soft road / sky hand-over
            road = push_pull(tex, cov * low)
            lum = tex.mean(-1)
            skyish = ((lum > 0.5) & (tex[..., 2] >= tex[..., 0])).float()  # bright + bluish: real sky, not treetops
            sky_c = push_pull(tex, cov * (1 - low) * skyish * (hgt < a.sky_h).float(), levels=11)
            fill = road * low[..., None] + sky_c * (1 - low[..., None])
            fill = torch.where((hgt > a.sky_h)[..., None], bg, fill)
            c3 = (cov * (hgt < a.sky_h).float())[..., None]
            photo_img = tex * c3 + fill * (1 - c3)
            img = torch.where(own[..., None], img, photo_img)
            if a.hybrid:  # map road near the car, fading to the photo bowl over the last 6 m
                rx = (uu - K[0, 2]) / K[0, 0]
                ry = (vv - K[1, 2]) / K[1, 1]
                px = T_wc[0, 3] + de * (T_wct[0, 0] * rx + T_wct[0, 1] * ry + T_wct[0, 2])
                py = T_wc[1, 3] + de * (T_wct[1, 0] * rx + T_wct[1, 1] * ry + T_wct[1, 2])
                dist = torch.sqrt((px - float(T_we[0, 3])) ** 2 + (py - float(T_we[1, 3])) ** 2)
                w = ((a.hybrid - dist) / 6.0).clamp(0, 1) * (al > 0.5).float() * (~geo).float() * (~own).float()
                w = torch.nan_to_num(w)
                img = img * (1 - w[..., None]) + map_img * w[..., None]
        frame = np.ascontiguousarray((img.clamp(0, 1) * 255).byte().cpu().numpy()[..., ::-1])
        if tel is not None:
            row = tel.iloc[int(np.clip(np.searchsorted(tel.frame_seq_no.values, round((t + t0) * 36.0)), 0, len(tel) - 1))]
            cd = render(car[0] @ R.T + tr, car[1], car[2], K, T_cw, W, H, max_radius_px=mr, fill_holes=1, near=0.5).depth \
                if car is not None else None
            own_np = (torch.isfinite(cd).cpu().numpy() if cd is not None else np.zeros((H, W), bool))
            col = AP_NAMES.get(int(row.autopilot_state), ("", (170, 170, 170)))[1]
            draw_path(frame, own_np, K.cpu().numpy(), np.linalg.inv(T_wc), sp_pos, sp_yaw, t, ts[-1], gz, col)
            draw_hud(frame, row)
        writer.write(frame)
        if k % 36 == 0:
            print(f"frame {k}/{n}", flush=True)
    writer.release()
    print(f"-> {a.out}", flush=True)


if __name__ == "__main__":
    main()
