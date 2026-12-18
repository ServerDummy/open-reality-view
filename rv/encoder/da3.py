"""Depth Anything 3 (ByteDance-Seed) wrapper: multi-view consistent metric depth + camera poses + intrinsics.

Many views in, one consistent geometry out (cameras across the rig and across time), which single-image depth
cannot give: the fix for camera-only (Tesla) geometry. Install: `uv pip install --no-deps -e <Depth-Anything-3>`
plus einops/omegaconf/safetensors/imageio/trimesh/plyfile/e3nn/addict. Its export helpers import moviepy and
pycolmap at import time; we only run inference, so both are stubbed here.
Licences: DA3-BASE, DA3METRIC-LARGE Apache-2.0; LARGE / GIANT / NESTED CC-BY-NC-4.0 (research only).
"""

from __future__ import annotations

import sys
import types

import numpy as np
import torch


def _stub(name: str) -> None:
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        n = ".".join(parts[:i])
        if n not in sys.modules:
            sys.modules[n] = types.ModuleType(n)
        if i > 1:
            setattr(sys.modules[".".join(parts[: i - 1])], parts[i - 1], sys.modules[n])


def load(model: str = "depth-anything/DA3NESTED-GIANT-LARGE", device: str | torch.device = "cuda"):
    try:
        import moviepy.editor  # noqa: F401
    except ImportError:
        _stub("moviepy.editor")
    try:
        import pycolmap  # noqa: F401
    except ImportError:
        _stub("pycolmap")
    from depth_anything_3.api import DepthAnything3

    net = DepthAnything3.from_pretrained(model).to(device).eval()
    if torch.device(device).type == "cuda":
        # 12 GB GPUs: store the ViT backbones' Linear weights (~1.4B params) in bf16 (-2.9 GB). DA3 already runs them
        # under bf16 autocast; the hooks cover call paths without autocast (input -> bf16, output -> caller's dtype).
        def _pre(m, args):
            return (args[0].to(torch.bfloat16),) + args[1:]

        def _post(m, args, out):
            return out.to(m._in_dtype)

        def _remember(m, args):
            m._in_dtype = args[0].dtype

        for n, m in net.named_modules():
            if isinstance(m, torch.nn.Linear) and ".backbone." in f".{n}.":
                m.to(torch.bfloat16)
                m.register_forward_pre_hook(_remember)
                m.register_forward_pre_hook(_pre)
                m.register_forward_hook(_post)
    return net


@torch.inference_mode()
def infer(net, images: list[np.ndarray], intrinsics: np.ndarray | None = None, extrinsics: np.ndarray | None = None,
          res: int = 504):
    """images: list of HxWx3 uint8 RGB. Optional known intrinsics (N,3,3) / world-to-camera extrinsics (N,4,4).
    Returns the DA3 Prediction (depth N,h,w metric for metric models; extrinsics N,3x4 or 4x4 w2c; intrinsics at
    the processed resolution; sky; conf)."""
    # bf16 matmuls: 2x faster on a 12 GB laptop GPU (fp32 weights kept: a full .to(bf16) breaks DA3's layer norms)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
        return net.inference(images, intrinsics=intrinsics, extrinsics=extrinsics, process_res=res)


def _umeyama(src: np.ndarray, dst: np.ndarray):
    """Similarity (s, R, t) with dst ~ s R src + t (N x 3 point sets)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean()
    return s, R, mu_d - s * R @ mu_s


@torch.inference_mode()
def infer_gaussians(net, images: list[np.ndarray], intrinsics: np.ndarray, extrinsics: np.ndarray, res: int = 504):
    """DA3 with its Gaussian head, returned in OUR world frame (DA3 aligns depth/poses to the input cameras but
    leaves the Gaussians in its internal frame). extrinsics: world-to-camera (N,4,4). Returns (prediction, dict of
    means N3, quats wxyz N4, scales N3, opacities N, sh N K 3) as torch tensors on the model device."""
    pred = net.inference(images, intrinsics=intrinsics, extrinsics=extrinsics, infer_gs=True, process_res=res)

    # Each Gaussian belongs to one processed pixel. DA3's depth is aligned to OUR cameras, so the pixel's 3D point
    # in our world is known: fit the similarity (s, R, t) Gaussian frame -> our world on those correspondences
    # (exact, no assumptions about DA3's internal normalisation; verified: median residual reported).
    g = pred.gaussians
    dev = g.means.device
    N, hp, wp = pred.depth.shape
    Kp = np.asarray(pred.intrinsics, dtype=np.float64)  # at the processed resolution
    vv, uu = np.mgrid[0:hp, 0:wp]
    pts = []
    for i in range(N):
        d = pred.depth[i].astype(np.float64)
        x = (uu + 0.5 - Kp[i, 0, 2]) / Kp[i, 0, 0] * d
        y = (vv + 0.5 - Kp[i, 1, 2]) / Kp[i, 1, 1] * d
        Twc = np.linalg.inv(np.asarray(extrinsics[i], dtype=np.float64))
        pts.append(np.stack([x, y, d], -1).reshape(-1, 3) @ Twc[:3, :3].T + Twc[:3, 3])
    dst = np.concatenate(pts)
    src = g.means.reshape(-1, 3).double().cpu().numpy()
    conf = np.asarray(pred.conf).reshape(-1) if pred.conf is not None else np.ones(len(src))
    sel = np.nonzero((conf >= np.quantile(conf, 0.5)) & (np.asarray(pred.depth).reshape(-1) < 40))[0]
    sel = np.random.default_rng(0).choice(sel, min(20000, len(sel)), replace=False)
    s_, R, t = _umeyama(src[sel], dst[sel])
    for _ in range(2):  # trim outliers and refit
        r = np.linalg.norm(src[sel] * s_ @ R.T + t - dst[sel], axis=1)
        sel = sel[r < np.quantile(r, 0.8)]
        s_, R, t = _umeyama(src[sel], dst[sel])
    resid = float(np.median(np.linalg.norm(src[sel] * s_ @ R.T + t - dst[sel], axis=1)))
    Rt = torch.tensor(R, dtype=torch.float32, device=dev)
    # centres: exactly on each pixel's pose-aligned metric depth (the Gaussian head's own centres are ~0.7 m off);
    # shape / orientation / opacity / colour from the Gaussian head
    m = torch.from_numpy(dst).float().to(dev)
    # size bounded by the pixel footprint at that depth (per-pixel Gaussians: sigma 0.3 .. 1 pixel)
    fp = torch.from_numpy(np.concatenate([pred.depth[i].reshape(-1) / Kp[i, 0, 0] for i in range(N)])).float().to(dev)
    sc = torch.minimum(torch.maximum(g.scales.reshape(-1, 3).float() * float(s_), 0.3 * fp[:, None]), 1.0 * fp[:, None])
    from scipy.spatial.transform import Rotation

    qr = Rotation.from_matrix(R).as_quat()  # xyzw
    w1, x1, y1, z1 = qr[3], qr[0], qr[1], qr[2]
    w2, x2, y2, z2 = g.rotations.reshape(-1, 4).float().unbind(1)
    q = torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)
    pred.gs_fit = {"scale": float(s_), "resid_m": resid}
    sh = g.harmonics.float()
    sh = sh.reshape(-1, 3, sh.shape[-1]).permute(0, 2, 1).contiguous()  # N x K x 3 (view dependence is not rotated)
    return pred, {"means": m, "quats": q, "scales": sc, "opacities": g.opacities.reshape(-1).float(), "sh": sh}
