"""WiLoR hand-reconstruction network, inference only.

Adapted from WiLoR (Potamias et al., CVPR 2025, https://github.com/rolpotamias/WiLoR)
via WiLoR-mini (https://github.com/warmshao/WiLoR-mini). Module/parameter names
match the released checkpoint so its state dict loads directly. Changes from
those versions: training-only pieces (drop-path, checkpointing, hybrid embed)
removed, no timm / smplx / chumpy dependency (MANO skinning is reimplemented
below from smplx's lbs, reading a plain .npz), and the network takes BGR
uint8-range patches directly.

Output per hand: MANO 21 keypoints (OpenPose/MediaPipe order) in metres in a
camera-aligned frame, plus the weak-perspective crop camera (s, tx, ty).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

NUM_HAND_JOINTS = 15
# MANO's 16 skeleton joints + 5 fingertip vertices -> OpenPose / MediaPipe order
_TIP_VERTS = (744, 320, 443, 554, 671)  # thumb, index, middle, ring, pinky
_MANO_TO_OPENPOSE = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)


def rot6d_to_rotmat(x: torch.Tensor) -> torch.Tensor:
    """6D rotation representation (Zhou et al. 2019) -> (B, 3, 3)."""
    x = x.reshape(-1, 2, 3).permute(0, 2, 1).contiguous()
    a1, a2 = x[:, :, 0], x[:, :, 1]
    b1 = F.normalize(a1)
    b2 = F.normalize(a2 - torch.einsum("bi,bi->b", b1, a2).unsqueeze(-1) * b1)
    b3 = torch.linalg.cross(b1, b2)
    return torch.stack((b1, b2, b3), dim=-1)


# --------------------------------------------------------------------------
# ViT-H backbone (ViTPose-style, with MANO/camera query tokens)
# --------------------------------------------------------------------------
class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    def __init__(self, patch: int = 16, in_chans: int = 3, dim: int = 1280):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, dim, kernel_size=patch, stride=patch, padding=2)

    def forward(self, x):
        x = self.proj(x)
        hp, wp = x.shape[2], x.shape[3]
        return x.flatten(2).transpose(1, 2), (hp, wp)


class ViT(nn.Module):
    def __init__(self, mean_params: dict, img_size=(256, 192), patch=16, dim=1280, depth=32, heads=16):
        super().__init__()
        self.patch_embed = PatchEmbed(patch, 3, dim)
        num_patches = (img_size[0] // patch) * (img_size[1] // patch)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        self.register_buffer("init_cam", torch.from_numpy(mean_params["cam"].astype(np.float32))[None])
        self.register_buffer("init_hand_pose", torch.from_numpy(mean_params["pose"].astype(np.float32))[None])
        self.register_buffer("init_betas", torch.from_numpy(mean_params["shape"].astype(np.float32))[None])
        self.pose_emb = nn.Linear(6, dim)
        self.shape_emb = nn.Linear(10, dim)
        self.cam_emb = nn.Linear(3, dim)
        self.decpose = nn.Linear(dim, 6)
        self.decshape = nn.Linear(dim, 10)
        self.deccam = nn.Linear(dim, 3)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.last_norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x):
        B = x.shape[0]
        x, (hp, wp) = self.patch_embed(x)
        x = x + self.pos_embed[:, 1:] + self.pos_embed[:, :1]
        nj = NUM_HAND_JOINTS + 1
        pose_tok = self.pose_emb(self.init_hand_pose.reshape(1, nj, 6)).expand(B, -1, -1)
        shape_tok = self.shape_emb(self.init_betas).unsqueeze(1).expand(B, -1, -1)
        cam_tok = self.cam_emb(self.init_cam).unsqueeze(1).expand(B, -1, -1)
        x = torch.cat([pose_tok, shape_tok, cam_tok, x], 1)
        for blk in self.blocks:
            x = blk(x)
        x = self.last_norm(x)
        hand_pose = self.decpose(x[:, :nj]).reshape(B, -1) + self.init_hand_pose
        betas = self.decshape(x[:, nj:nj + 1]).reshape(B, -1) + self.init_betas
        cam = self.deccam(x[:, nj + 1:nj + 2]).reshape(B, -1) + self.init_cam
        img_feat = x[:, nj + 2:].reshape(B, hp, wp, -1).permute(0, 3, 1, 2)
        return hand_pose, betas, cam, img_feat


# --------------------------------------------------------------------------
# Refinement head
# --------------------------------------------------------------------------
def _conv(feat_dims, bnrelu_final=True):
    layers = []
    for i in range(len(feat_dims) - 1):
        layers.append(nn.Conv2d(feat_dims[i], feat_dims[i + 1], kernel_size=1, stride=1, padding=0))
        if i < len(feat_dims) - 2 or bnrelu_final:
            layers += [nn.BatchNorm2d(feat_dims[i + 1]), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


def _deconv(feat_dims):
    layers = []
    for i in range(len(feat_dims) - 1):
        layers += [nn.ConvTranspose2d(feat_dims[i], feat_dims[i + 1], 4, 2, 1, 0, bias=False),
                   nn.BatchNorm2d(feat_dims[i + 1]), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


class DeConvNet(nn.Module):
    def __init__(self, feat_dim=1280, upscale=3):
        super().__init__()
        d = feat_dim
        self.first_conv = _conv([d, d // 2], bnrelu_final=False)
        self.deconv = nn.ModuleList()
        for i in range(int(math.log2(upscale)) + 1):
            dims = [[d // 2, d // 4], [d // 2, d // 4, d // 8], [d // 2, d // 4, d // 8, d // 8]][i]
            self.deconv.append(_deconv(dims))

    def forward(self, x):
        x = self.first_conv(x)
        feats = [x] + [dc(x) for dc in self.deconv]
        return feats[::-1]


def _project(points, translation, focal):
    p = points + translation.unsqueeze(1)
    return p[..., :2] / p[..., 2:3] * focal.unsqueeze(1)


def _sample(img_feat, xy):
    h, w = img_feat.shape[2:]
    grid = torch.stack((xy[..., 0] / (w - 1) * 2 - 1, xy[..., 1] / (h - 1) * 2 - 1), 2)[:, :, None, :]
    return F.grid_sample(img_feat, grid, align_corners=True)[:, :, :, 0].permute(0, 2, 1)


class RefineNet(nn.Module):
    def __init__(self, feat_dim=1280, upscale=3):
        super().__init__()
        self.deconv = DeConvNet(feat_dim, upscale)
        out_dim = feat_dim // 8 + feat_dim // 4 + feat_dim // 2
        self.dec_pose = nn.Linear(out_dim, 96)
        self.dec_cam = nn.Linear(out_dim, 3)
        self.dec_shape = nn.Linear(out_dim, 10)

    def forward(self, img_feat, verts, cam, hand_pose, betas, focal):
        feats = self.deconv(img_feat)
        vf = []
        for f in feats:
            s = f.shape[2]
            t = torch.stack([cam[:, 1], cam[:, 2], 2 * focal[:, 0] / (s * cam[:, 0] + 1e-9)], dim=-1)
            v2d = _project(verts, t, focal / s)
            vf.append(_sample(f, v2d).max(1).values)
        vf = torch.cat(vf, dim=-1)
        return hand_pose + self.dec_pose(vf), betas + self.dec_shape(vf), cam + self.dec_cam(vf)


# --------------------------------------------------------------------------
# MANO (right hand) linear blend skinning, rotation-matrix input
# --------------------------------------------------------------------------
class Mano(nn.Module):
    def __init__(self, mano_npz: dict):
        super().__init__()
        f32 = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float32))
        self.register_buffer("v_template", f32(mano_npz["v_template"]))
        self.register_buffer("shapedirs", f32(mano_npz["shapedirs"]))              # (778, 3, 10)
        self.register_buffer("posedirs", f32(mano_npz["posedirs"]).reshape(-1, 135).T.contiguous())  # (135, 2334)
        self.register_buffer("J_regressor", f32(mano_npz["J_regressor"]))          # (16, 778)
        self.register_buffer("lbs_weights", f32(mano_npz["weights"]))              # (778, 16)
        self.parents = [int(p) for p in np.asarray(mano_npz["kintree_table"])[0]]
        self.parents[0] = -1
        self.register_buffer("parent_idx", torch.tensor(self.parents[1:], dtype=torch.long))  # GPU-side index (CUDA-graph safe)
        self.register_buffer("tip_idx", torch.tensor(_TIP_VERTS, dtype=torch.long))
        self.register_buffer("joint_map", torch.tensor(_MANO_TO_OPENPOSE, dtype=torch.long))

    def forward(self, rotmats: torch.Tensor, betas: torch.Tensor):
        """rotmats (B, 16, 3, 3) [global + 15 joints], betas (B, 10) ->
        vertices (B, 778, 3), keypoints (B, 21, 3)."""
        B = rotmats.shape[0]
        v_shaped = self.v_template + torch.einsum("bl,mkl->bmk", betas, self.shapedirs)
        J = torch.einsum("bik,ji->bjk", v_shaped, self.J_regressor)
        ident = torch.eye(3, dtype=rotmats.dtype, device=rotmats.device)
        pose_feat = (rotmats[:, 1:] - ident).reshape(B, -1)
        v_posed = v_shaped + (pose_feat @ self.posedirs).reshape(B, -1, 3)
        # forward kinematics
        rel = J.clone()
        rel[:, 1:] -= J[:, self.parent_idx]
        T = torch.zeros(B, 16, 4, 4, dtype=rotmats.dtype, device=rotmats.device)
        T[:, :, :3, :3] = rotmats
        T[:, :, :3, 3] = rel
        T[:, :, 3, 3] = 1.0
        chain = [T[:, 0]]
        for i in range(1, 16):
            chain.append(chain[self.parents[i]] @ T[:, i])
        G = torch.stack(chain, dim=1)
        joints = G[:, :, :3, 3]
        G = G.clone()
        G[:, :, :3, 3] -= (G[:, :, :3, :3] @ J.unsqueeze(-1)).squeeze(-1)
        Tv = torch.einsum("vj,bjxy->bvxy", self.lbs_weights, G)
        verts = (Tv[:, :, :3, :3] @ v_posed.unsqueeze(-1)).squeeze(-1) + Tv[:, :, :3, 3]
        kp = torch.cat([joints, verts[:, self.tip_idx]], dim=1)[:, self.joint_map]
        return verts, kp


# --------------------------------------------------------------------------
class WiLoR(nn.Module):
    FOCAL_LENGTH = 5000.0
    IMAGE_SIZE = 256

    def __init__(self, mean_params: dict, mano_npz: dict):
        super().__init__()
        self.backbone = ViT(mean_params)
        self.refine_net = RefineNet(feat_dim=1280, upscale=3)
        self.mano = Mano(mano_npz)
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1) * 255.0)
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1) * 255.0)

    def forward(self, patches_bgr: torch.Tensor):
        """patches_bgr: (B, 256, 256, 3) uint8 BGR crops (right-hand view).
        Returns keypoints (B, 21, 3) float32 metres and crop cam (B, 3)."""
        x = patches_bgr.permute(0, 3, 1, 2).to(self.img_mean.dtype)
        x = (x - self.img_mean) / self.img_std
        x = x[:, :, :, 32:-32].to(self.backbone.pos_embed.dtype)
        hand_pose, betas, cam, feat = self.backbone(x)
        B = x.shape[0]
        hand_pose, betas, cam, feat = hand_pose.float(), betas.float(), cam.float(), feat.float()
        verts0, _ = self.mano(rot6d_to_rotmat(hand_pose).view(B, 16, 3, 3), betas)
        focal = torch.full((B, 2), self.FOCAL_LENGTH, device=x.device)
        hand_pose, betas, cam = self.refine_net(feat, verts0, cam, hand_pose, betas, focal)
        _, kp = self.mano(rot6d_to_rotmat(hand_pose).view(B, 16, 3, 3), betas)
        return kp, cam
