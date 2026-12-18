"""Camera-only geometry from Depth Anything 3: multi-view consistent metric depth (Tesla footage).

Per geometry update (causal): the current cameras + the same cameras at `n_past` earlier updates go through DA3
in one pass, conditioned on our poses (rig calibration + odometry) and intrinsics, so depth is consistent across
cameras AND time (single-image depth is not: floating debris). Depth of the current views is upsampled to the
full-resolution stride grid (colour detail), sky / low-confidence / depth-edge pixels are dropped. Same interface as
CameraOnlySource (static Gaussians, no tracks).
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from rv.data.harness import FrameSet
from rv.geometry.se3 import se3_inv
from rv.splat.stream_map import Gaussians


class DA3Source:
    name = "camera-only: Depth Anything 3 multi-view (no LiDAR)"

    def __init__(self, device: torch.device, model: str = "depth-anything/DA3NESTED-GIANT-LARGE", stride: int = 2,
                 max_range_m: float = 60.0, n_past: int = 2, past_every: int = 1, res: int = 504,
                 conf_pct: float = 20.0, edge_ratio: float = 1.06, segment: bool = False, icp: bool = False):
        from rv.encoder import da3

        self.dev, self.stride, self.max_range = device, stride, max_range_m
        self.ego_box = (-1.25, 4.05, 1.2, 2.0)
        self.flat_road, self.flat_road_m = False, 40.0
        self.mover_memory, self.mov_hist = 0, {}
        self.change_detect, self.map_ref, self.class_movers, self._chg_xyz = False, None, True, None
        self.tsdf = None  # RollingTSDF (W42): consistent fused depth from all cameras and updates
        self.fused_frac = 0.0
        self.fused_hist = []  # x0, x1, half width, height (ego frame, metres)
        self.n_past, self.past_every, self.res = n_past, past_every, res
        self.conf_pct, self.edge_ratio = conf_pct, edge_ratio
        self.net = da3.load(model, device)
        self._infer = da3.infer
        self.hist: deque = deque(maxlen=n_past * past_every)
        self.shadow_margin = 0.0
        self.last_views = None
        self.started_moving = []
        self.segment, self.icp = segment, icp
        self.seg = None
        if segment:  # EoMT panoptic (CVPR 2025, MIT): movers -> dynamic layer, sky -> no geometry, road -> ground layer
            from transformers import AutoImageProcessor, AutoModelForUniversalSegmentation

            mid = "tue-mps/coco_panoptic_eomt_large_1280"
            self.seg_proc = AutoImageProcessor.from_pretrained(mid)
            self.seg = AutoModelForUniversalSegmentation.from_pretrained(mid, dtype=torch.float16).to(device).eval()
            lab = self.seg.config.id2label
            self.movers = {i for i, n in lab.items() if n in ("person", "bicycle", "car", "motorcycle", "bus", "truck", "train")}
            self.sky_ids = {i for i, n in lab.items() if "sky" in n}
            self.road_ids = {i for i, n in lab.items() if n in ("road", "pavement-merged", "railroad", "dirt-merged")}
        self.last_road = None
        self.wb: dict[str, torch.Tensor] = {}  # per-camera white-balance gains (running grey-world, causal)
        self.white_balance = True
        self.T_corr = np.eye(4)  # accumulated odometry correction from frame-to-frame ICP (world frame)
        self.prev_static = None  # downsampled static points of the previous update (ICP reference)

    @torch.no_grad()
    def _dynamic_masks(self, imgs: list[torch.Tensor]):
        """imgs: HxWx3 float 0..1 (stride grid) -> per image (movers, sky, road) HxW bool masks (EoMT panoptic)."""
        H, W = imgs[0].shape[:2]
        np_imgs = [(im.clamp(0, 1) * 255).byte().cpu().numpy() for im in imgs]
        res = []
        for npi, im in zip(np_imgs, imgs):  # one image at a time: post-processing upsamples every query mask (12 GB GPUs)
            inp = self.seg_proc(images=[npi], return_tensors="pt").to(self.dev)
            inp["pixel_values"] = inp["pixel_values"].half()
            out = self.seg(**inp)
            res += self.seg_proc.post_process_panoptic_segmentation(out, target_sizes=[im.shape[:2]])
            del out
        masks = []
        for im, r in zip(imgs, res):
            seg = r["segmentation"].to(self.dev)
            mov = torch.zeros(seg.shape, dtype=torch.bool, device=self.dev)
            sky, road = mov.clone(), mov.clone()
            for info in r["segments_info"]:
                m = seg == info["id"]
                if info["label_id"] in self.movers:
                    mov |= m
                elif info["label_id"] in self.sky_ids:
                    sky |= m
                elif info["label_id"] in self.road_ids:
                    road |= m
            mov = F.max_pool2d(mov[None, None].float(), 5, 1, 2)[0, 0] > 0  # small margin: no object fringe in the map
            masks.append((mov, sky, road))
        return masks

    def _icp(self, src: torch.Tensor, ref: torch.Tensor, iters: int = 6, inlier: float = 0.5) -> np.ndarray:
        """Rigid T (4x4) aligning src points to ref (trimmed point-to-point ICP, chunked GPU nearest neighbours)."""
        T = torch.eye(4, dtype=torch.float64, device=self.dev)
        x = src.double()
        for _ in range(iters):
            ref32 = ref.float()
            nn = torch.cat([ref[torch.cdist(c.float(), ref32).argmin(1)] for c in x.split(4096)]).double()
            d = (nn - x).norm(dim=1)
            ok = d < inlier
            if int(ok.sum()) < 200:
                break
            a, b = x[ok], nn[ok]
            ca, cb = a.mean(0), b.mean(0)
            U, _, Vt = torch.linalg.svd((a - ca).T @ (b - cb))
            R = Vt.T @ U.T
            if torch.det(R) < 0:
                Vt[-1] *= -1
                R = Vt.T @ U.T
            t = cb - R @ ca
            x = x @ R.T + t
            step = torch.eye(4, dtype=torch.float64, device=self.dev)
            step[:3, :3], step[:3, 3] = R, t
            T = step @ T
        return T.cpu().numpy()

    def update(self, fs: FrameSet):
        dev, s = self.dev, self.stride
        cams = list(fs.images)
        cur = [(fs.images[c], fs.K[c], self.T_corr @ fs.T_world_ego_at_image[c] @ fs.T_ego_cam[c]) for c in cams]
        past = list(self.hist)[:: -self.past_every][: self.n_past]  # newest first, every k-th update
        views = [v for p in reversed(past) for v in p] + cur
        self.hist.append(cur)
        origin = cur[0][2][:3, 3].copy()  # local origin: no km-scale coordinates in the network

        def loc(T):
            T = T.copy()
            T[:3, 3] -= origin
            return T

        E = np.stack([se3_inv(loc(T)) for _, _, T in views]).astype(np.float32)
        K_in = np.stack([K for _, K, _ in views]).astype(np.float32)
        from rv.runtime.thermal import ensure_headroom

        ensure_headroom(25.0)  # DA3 Giant is a ~12 C GPU burst that cannot be paused once queued
        pred = self._infer(self.net, [im for im, _, _ in views], intrinsics=K_in, extrinsics=E, res=self.res)
        n0 = len(views) - len(cur)
        pts, cols, rads, views_D, views_T, views_K = [], [], [], [], [], []
        dpts, dcols, drads = [], [], []
        ego_z = float(fs.T_world_ego_at_tick[2, 3])
        grids = [torch.from_numpy(np.ascontiguousarray(im[::s, ::s][: im.shape[0] // s, : im.shape[1] // s])).to(dev).float() / 255
                 for im, _, _ in cur]
        seg_masks = self._dynamic_masks(grids) if self.seg is not None else [None] * len(cams)
        self.last_road = [m[2] for m in seg_masks] if self.seg is not None else None
        if self.white_balance:  # neutralise each camera's colour cast and make the cameras agree (colour consistency)
            for j, c in enumerate(cams):
                g = grids[j]
                ok = (g.mean(-1) > 0.08) & (g.mean(-1) < 0.92)
                m = g[ok].mean(0) if bool(ok.any()) else torch.ones(3, device=dev) * 0.5
                gain = (m.mean() / m.clamp(min=1e-3)).clamp(0.6, 1.6)
                self.wb[c] = gain if c not in self.wb else 0.9 * self.wb[c] + 0.1 * gain
                grids[j] = (g * self.wb[c]).clamp(0, 1)
        per_cam = []
        for j, c in enumerate(cams):
            img, K, T_wc_np = cur[j]
            H, W = img.shape[0] // s, img.shape[1] // s
            Ks = K.copy()
            Ks[:2] /= s
            d = torch.from_numpy(pred.depth[n0 + j]).to(dev).float()
            conf = torch.from_numpy(pred.conf[n0 + j]).to(dev).float()
            sky = torch.from_numpy(pred.sky[n0 + j]).to(dev).float() if pred.sky is not None else torch.zeros_like(d)
            up = lambda t, mode="bilinear": F.interpolate(t[None, None], size=(H, W), mode=mode,  # noqa: E731
                                                          align_corners=False if mode == "bilinear" else None)[0, 0]
            inv = up(1.0 / d.clamp(min=0.1))  # interpolate in inverse depth (edges stay sharper)
            depth = 1.0 / inv.clamp(min=1e-4)
            ok = (up(conf) > torch.quantile(conf.flatten(), self.conf_pct / 100)) & (up(sky) < 0.5)
            if self.flat_road and seg_masks[j] is not None:
                # flat-road prior (W40): camera-only depth puts the road at a different height every update (patchwork
                # road); road pixels go exactly onto the ground plane of the ego frame (rear axle on the ground)
                T_ec = torch.tensor(fs.T_ego_cam[cams[j]], dtype=torch.float32, device=dev)
                vv_, uu_ = torch.meshgrid(torch.arange(H, device=dev) + 0.5, torch.arange(W, device=dev) + 0.5, indexing="ij")
                ray_c = torch.stack([(uu_ - Ks[0, 2]) / Ks[0, 0], (vv_ - Ks[1, 2]) / Ks[1, 1], torch.ones_like(uu_)], -1)
                dz = ray_c @ T_ec[2, :3]
                d_plane = -T_ec[2, 3] / dz.clamp(max=-1e-4)
                rd = seg_masks[j][2] & (dz < -1e-3) & (d_plane < self.flat_road_m)
                depth = torch.where(rd, d_plane, depth)
                ok = ok | rd
            dmax = F.max_pool2d(depth[None, None], 3, 1, 1)[0, 0]
            dmin = -F.max_pool2d(-depth[None, None], 3, 1, 1)[0, 0]
            x = grids[j]
            valid = ok & (depth > 0.5) & (depth < self.max_range) & (dmax <= dmin * self.edge_ratio) & (x.mean(-1) > 0.04)
            T_wc = torch.tensor(T_wc_np, dtype=torch.float64, device=dev)
            vv, uu = torch.meshgrid(torch.arange(H, device=dev) + 0.5, torch.arange(W, device=dev) + 0.5, indexing="ij")
            ray = torch.stack([(uu - Ks[0, 2]) / Ks[0, 0], (vv - Ks[1, 2]) / Ks[1, 1], torch.ones_like(uu)], -1)
            dyn = seg_masks[j][0] if (seg_masks[j] is not None and self.class_movers) else torch.zeros_like(valid)
            if self.change_detect and self.map_ref is not None and len(self.map_ref.static):
                # category-free movers (W47): anything now in front of map surface seen earlier
                from rv.splat.change_detect import changed_mask, map_depth, map_points_near

                ego_t = torch.tensor(fs.T_world_ego_at_tick[:3, 3], dtype=torch.float32, device=dev)
                if j == 0 or self._chg_xyz is None:
                    self._chg_xyz = map_points_near(self.map_ref, ego_t, radius=60.0)
                Dm = map_depth(self._chg_xyz, torch.linalg.inv(T_wc_t := torch.tensor(T_wc_np, dtype=torch.float64, device=dev)).float(),
                               torch.tensor(Ks, dtype=torch.float32, device=dev), H, W)
                dyn = dyn | changed_mask(torch.where(valid, depth, torch.zeros_like(depth)), Dm, rel=0.2, abs_m=1.0)
            if self.mover_memory > 0 and seg_masks[j] is not None:  # a mask missed for one frame must not bake the
                hist = self.mov_hist.setdefault(cams[j], deque(maxlen=self.mover_memory))  # truck into the map (W41)
                dyn_now = dyn
                for m_old in hist:
                    if m_old.shape == dyn.shape:
                        dyn = dyn | m_old
                hist.append(dyn_now)
            if seg_masks[j] is not None:
                valid = valid & ~seg_masks[j][1]  # sky has no geometry
            per_cam.append((j, H, W, Ks, T_wc, ray, depth, valid, dyn, x))
        if self.tsdf is not None:  # W42: fuse every camera's depth into one surface, then use the fused depth
            self.tsdf.integrate([pc_[6] for pc_ in per_cam],
                                [torch.tensor(pc_[3], dtype=torch.float32, device=dev) for pc_ in per_cam],
                                [pc_[4] for pc_ in per_cam], fs.T_world_ego_at_tick[:3, 3],
                                [pc_[7] & ~pc_[8] for pc_ in per_cam])
            fused_cams, fr = [], []
            for (j, H, W, Ks, T_wc, ray, depth, valid, dyn, x) in per_cam:
                fd = self.tsdf.raycast(torch.tensor(Ks, dtype=torch.float32, device=dev), T_wc, H, W,
                                       torch.where(valid, depth, torch.zeros_like(depth)))
                use = (fd > 0) & ~dyn
                fused_cams.append((j, H, W, Ks, T_wc, ray, torch.where(use, fd, depth), valid, dyn, x))
                fr.append(float(use.float().sum() / (valid & ~dyn).float().sum().clamp(min=1)))
            per_cam = fused_cams
            self.fused_frac = sum(fr) / max(len(fr), 1)
            self.fused_hist.append(self.fused_frac)
        for (j, H, W, Ks, T_wc, ray, depth, valid, dyn, x) in per_cam:
            for target, sel in (("static", valid & ~dyn), ("dynamic", valid & dyn)):
                ii, jj = torch.nonzero(sel, as_tuple=True)
                z = depth[ii, jj]
                pc = (ray[ii, jj] * z[:, None]).double()
                pw = (pc @ T_wc[:3, :3].T + T_wc[:3, 3]).float()
                keep = pw[:, 2] - ego_z < 25.0
                # our own car (side / rear cameras see its body, bumper, mirrors): drop points inside its footprint
                # (ego frame = rear axle on the ground; Model Y ~ -1.05..3.85 m long, +-1.0 m wide, padded)
                T_ec = torch.tensor(fs.T_ego_cam[cams[j]], dtype=torch.float64, device=dev)
                pe = (pc @ T_ec[:3, :3].T + T_ec[:3, 3]).float()
                b0, b1, hw, hz = self.ego_box
                keep &= ~((pe[:, 0] > b0) & (pe[:, 0] < b1) & (pe[:, 1].abs() < hw) & (pe[:, 2] < hz))
                if target == "dynamic" and self.change_detect and bool(keep.any()):
                    # changed points that stay put for 3 updates are static after all (parked car, first-seen wall)
                    from rv.splat.oracle import _promote_static_impl

                    bx = _promote_static_impl(self, pw[keep], torch.full((int(keep.sum()),), -3, device=dev),
                                              count_update=(j == per_cam[0][0]))
                    steady = bx == -1
                    kidx = torch.nonzero(keep).squeeze(1)
                    pts.append(pw[kidx[steady]]); cols.append(x[ii, jj][kidx[steady]])
                    rads.append((z / Ks[0, 0] * 0.7)[kidx[steady]])
                    keep = keep.clone()
                    keep[kidx[steady]] = False
                (pts if target == "static" else dpts).append(pw[keep])
                (cols if target == "static" else dcols).append(x[ii, jj][keep])
                (rads if target == "static" else drads).append((z / Ks[0, 0] * 0.7)[keep])
            views_D.append(torch.where(valid, depth, torch.zeros_like(depth)))
            views_T.append(torch.linalg.inv(T_wc).float())
            views_K.append(torch.tensor(Ks, dtype=torch.float32, device=dev))
        GH = max(v.shape[0] for v in views_D)
        GW = max(v.shape[1] for v in views_D)
        D = torch.stack([F.pad(v, (0, GW - v.shape[1], 0, GH - v.shape[0])) for v in views_D])
        self.last_views = {"D": D, "T_cw": torch.stack(views_T), "K": torch.stack(views_K)}
        static = Gaussians(torch.cat(pts), torch.cat(cols), torch.cat(rads))
        if self.icp and len(static):  # odometry drift: align this update's static points to the previous update's
            near = static.xyz[(static.xyz[:, :2] - torch.tensor(origin[:2], device=dev, dtype=torch.float32)).norm(dim=1) < 30]
            sub = near[torch.randperm(near.shape[0], device=dev)[:20000]]
            if self.prev_static is not None and sub.shape[0] > 1000:
                o_t = torch.tensor(origin, device=dev, dtype=torch.float64)
                Tl = self._icp(sub.double() - o_t, self.prev_static.double() - o_t)  # in local coordinates
                if np.linalg.norm(Tl[:3, 3]) < 1.0 and np.degrees(np.arccos(np.clip((np.trace(Tl[:3, :3]) - 1) / 2, -1, 1))) < 3:
                    Ow = np.eye(4)
                    Ow[:3, 3] = origin
                    Tw = Ow @ Tl @ np.linalg.inv(Ow)
                    self.T_corr = Tw @ self.T_corr
                    R = torch.tensor(Tw[:3, :3], dtype=torch.float64, device=dev)
                    t = torch.tensor(Tw[:3, 3], dtype=torch.float64, device=dev)
                    fix = lambda q: (q.double() @ R.T + t).float()  # noqa: E731
                    static = Gaussians(fix(static.xyz), static.rgb, static.radius)
                    dpts = [fix(q) for q in dpts]
                    sub = fix(sub)
                    self.last_views["T_cw"] = torch.stack([(T.double() @ torch.linalg.inv(torch.tensor(Tw, device=dev))).float()
                                                           for T in self.last_views["T_cw"]])
            self.prev_static = sub
        return (static, Gaussians(torch.cat(dpts), torch.cat(dcols), torch.cat(drads)), None, fs.tick_ts_ns / 1e9)
