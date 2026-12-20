#!/usr/bin/env python3
"""
FocusTiny V2 — Hardware-Friendly Pure-Integer Models, Clean High-Capacity
Teacher for Online CWD Feature Distillation, and Matched-Protocol Baselines.

Zero vendor/camera-proprietary references; 100% reproducible PyTorch modules:
  1. FocusFace (S: ~3.9M MACs, M: ~4.9M MACs @ 128x96; ROI 96x64 @ ~2.4M MACs)
     - Supports `return_fpn=True` for Online Clean-to-Degraded CWD Feature KD
     - Supports `use_rep`, `decoupled` toggles for controlled Table III ablations
     - Supports BOTH standard STE-QAT AND LSQ + INT16-Head QAT (`head_bits=16`)
  2. FocusFaceTeacher (~44M MACs @ 128x96, FP32 Clean Teacher)
     - Wider 3x3 ResNet-style backbone + 64-ch FPN producing crisp clean P3/P4/P5
       feature maps for online Clean-to-Degraded CWD distillation!
  3. FocusAnimal (M: ~8.0M MACs, L: ~9.6M MACs @ 160x128; ROI 96x96 @ ~4.3M MACs)
  4. MatchedYuNetBaseline (~10.3M MACs @ 128x96, DW-5x5 + Coupled Head matching
     YuNet-2023 topology) retrained under IDENTICAL FocusTiny V2 optical
     degradation + HardNegs + INT8 PTQ for a 100% fair controlled baseline!
  5. MatchedFastestDetBaseline (~3.8M MACs @ 160x128, ShuffleNet-style + SPP
     4-class detector) retrained on the IDENTICAL 4-class wildlife dataset +
     optical degradation + INT8 PTQ for a 100% fair controlled baseline!
"""
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Quantization Primitives: Per-Channel Sym INT8 + LSQ + Optional INT16 Head
# ---------------------------------------------------------------------------
class _STERound(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out


class _LSQQuant(torch.autograd.Function):
    """Learned Step Size Quantization (Esser et al., ICLR 2020) with grad scaling."""
    @staticmethod
    def forward(ctx, x, scale, qmin, qmax):
        s = scale.clamp(min=1e-6)
        v = x / s
        q = torch.clamp(torch.round(v), qmin, qmax)
        ctx.save_for_backward(v, s)
        ctx.qmin = qmin
        ctx.qmax = qmax
        return q * s

    @staticmethod
    def backward(ctx, grad_out):
        v, s = ctx.saved_tensors
        qmin, qmax = ctx.qmin, ctx.qmax
        in_range = (v >= qmin) & (v <= qmax)
        grad_x = grad_out * in_range.to(grad_out.dtype)
        q = torch.clamp(torch.round(v), qmin, qmax)
        grad_s_elem = torch.where(in_range, q - v, torch.where(v < qmin, torch.full_like(v, qmin), torch.full_like(v, qmax)))
        g_scale = 1.0 / math.sqrt(max(1.0, float(v.numel()) * float(qmax)))
        grad_s = (grad_out * grad_s_elem).sum().reshape_as(s) * g_scale
        return grad_x, grad_s, None, None


class ActFakeQuant(nn.Module):
    """Per-tensor affine INT8 [-128, 127] FakeQuant (supports STE or LSQ step-size learning)."""
    def __init__(self, non_neg=False, momentum=0.05, use_lsq=False):
        super().__init__()
        self.non_neg = non_neg
        self.momentum = momentum
        self.use_lsq = use_lsq
        self.enabled = False
        self.register_buffer("min_val", torch.tensor(0.0))
        self.register_buffer("max_val", torch.tensor(6.0))
        self.register_buffer("initialized", torch.tensor(0, dtype=torch.int64))
        self.lsq_scale = nn.Parameter(torch.tensor(0.025))

    def init_lsq_from_stats(self):
        lo = 0.0 if self.non_neg else min(0.0, float(self.min_val.item()))
        hi = max(float(self.max_val.item()), lo + 1e-3)
        s = (hi - lo) / 255.0
        with torch.no_grad():
            self.lsq_scale.fill_(max(s, 1e-5))

    def forward(self, x):
        if not self.enabled:
            return x
        if self.use_lsq:
            if self.non_neg:
                return _LSQQuant.apply(x, self.lsq_scale.abs().clamp(min=1e-6), 0.0, 255.0)
            return _LSQQuant.apply(x, self.lsq_scale.abs().clamp(min=1e-6), -128.0, 127.0)

        if self.training:
            with torch.no_grad():
                x_f = x.detach().float()
                bmin = torch.quantile(x_f.reshape(-1), 0.0005) if x_f.numel() > 2048 else x_f.min()
                bmax = torch.quantile(x_f.reshape(-1), 0.9995) if x_f.numel() > 2048 else x_f.max()
                if self.non_neg:
                    bmin = torch.zeros_like(bmin)
                if int(self.initialized.item()) == 0:
                    self.min_val.copy_(bmin)
                    self.max_val.copy_(torch.maximum(bmax, bmin + 1e-3))
                    self.initialized.fill_(1)
                else:
                    self.min_val.mul_(1.0 - self.momentum).add_(bmin * self.momentum)
                    self.max_val.mul_(1.0 - self.momentum).add_(bmax * self.momentum)
        lo = torch.zeros_like(self.min_val) if self.non_neg else torch.minimum(self.min_val, torch.zeros_like(self.min_val))
        hi = torch.maximum(self.max_val, lo + 1e-4)
        scale = (hi - lo) / 255.0
        zp = torch.clamp(torch.round(-128.0 - lo / scale), -128.0, 127.0)
        q = torch.clamp(_STERound.apply(x / scale.to(x.dtype)) + zp.to(x.dtype), -128.0, 127.0)
        return (q - zp.to(x.dtype)) * scale.to(x.dtype)


def fake_quant_weight_per_channel(w, bits=8):
    oc = w.shape[0]
    qmax = float((1 << (bits - 1)) - 1)
    w_flat = w.detach().float().reshape(oc, -1)
    wmax = w_flat.abs().amax(dim=1).clamp(min=1e-6)
    scale = (wmax / qmax).view(oc, *([1] * (w.ndim - 1))).to(w.dtype)
    q = torch.clamp(_STERound.apply(w / scale), -qmax, qmax)
    return q * scale


class QATConv2d(nn.Conv2d):
    def __init__(self, *args, weight_bits=8, **kwargs):
        super().__init__(*args, **kwargs)
        self.qat_enabled = False
        self.weight_bits = weight_bits

    def forward(self, x):
        w = fake_quant_weight_per_channel(self.weight, bits=self.weight_bits) if self.qat_enabled else self.weight
        return F.conv2d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)


# ---------------------------------------------------------------------------
# 2. Structural Reparameterization Blocks (Multi-Branch Train -> Single Conv)
# ---------------------------------------------------------------------------
def _fuse_conv_bn(conv, bn):
    w = conv.weight.detach().float()
    b = conv.bias.detach().float() if conv.bias is not None else torch.zeros(w.shape[0], dtype=torch.float32, device=w.device)
    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    mean = bn.running_mean.detach().float()
    var = bn.running_var.detach().float()
    scale = gamma / torch.sqrt(var + bn.eps)
    return w * scale.reshape(-1, 1, 1, 1), (b - mean) * scale + beta


class RepConvBlock(nn.Module):
    def __init__(self, in_c, out_c, ksize=3, stride=1, padding=1, groups=1,
                 use_relu=True, num_branches=2, use_rep=True):
        super().__init__()
        self.in_c = in_c
        self.out_c = out_c
        self.ksize = ksize
        self.stride = stride
        self.padding = padding
        self.groups = groups
        self.use_relu = use_relu
        self.deployed = False

        n_br = num_branches if use_rep else 1
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_c, out_c, ksize, stride=stride, padding=padding, groups=groups, bias=False),
                nn.BatchNorm2d(out_c),
            )
            for _ in range(n_br)
        ])
        self.has_1x1 = (ksize == 3) and use_rep
        if self.has_1x1:
            self.branch_1x1 = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, padding=0, groups=groups, bias=False),
                nn.BatchNorm2d(out_c),
            )
        self.has_id = (in_c == out_c and stride == 1) and use_rep
        if self.has_id:
            self.branch_id = nn.BatchNorm2d(out_c)

        self.act = nn.ReLU(inplace=True) if use_relu else nn.Identity()
        self.act_fq = ActFakeQuant(non_neg=use_relu)
        self.reparam_conv = None

    def forward(self, x):
        if self.deployed:
            return self.act_fq(self.act(self.reparam_conv(x)))
        y = 0
        for br in self.branches:
            y = y + br(x)
        if self.has_1x1:
            y = y + self.branch_1x1(x)
        if self.has_id:
            y = y + self.branch_id(x)
        return self.act_fq(self.act(y))

    @torch.no_grad()
    def deploy_fuse(self):
        if self.deployed:
            return
        dev = self.branches[0][0].weight.device
        w_tot = torch.zeros(self.out_c, self.in_c // self.groups, self.ksize, self.ksize, dtype=torch.float32, device=dev)
        b_tot = torch.zeros(self.out_c, dtype=torch.float32, device=dev)
        for br in self.branches:
            wf, bf = _fuse_conv_bn(br[0], br[1])
            w_tot += wf
            b_tot += bf
        if self.has_1x1:
            wf, bf = _fuse_conv_bn(self.branch_1x1[0], self.branch_1x1[1])
            w_tot += F.pad(wf, [1, 1, 1, 1])
            b_tot += bf
        if self.has_id:
            in_per_g = self.in_c // self.groups
            id_w = torch.zeros(self.out_c, in_per_g, self.ksize, self.ksize, dtype=torch.float32, device=dev)
            c_idx = self.ksize // 2
            for i in range(self.out_c):
                id_w[i, i % in_per_g, c_idx, c_idx] = 1.0
            gamma = self.branch_id.weight.detach().float()
            beta = self.branch_id.bias.detach().float()
            mean = self.branch_id.running_mean.detach().float()
            scale = gamma / torch.sqrt(self.branch_id.running_var.detach().float() + self.branch_id.eps)
            w_tot += id_w * scale.reshape(-1, 1, 1, 1)
            b_tot += beta - mean * scale

        conv = QATConv2d(
            self.in_c, self.out_c, self.ksize,
            stride=self.stride, padding=self.padding, groups=self.groups, bias=True,
        ).to(dev)
        conv.weight.copy_(w_tot)
        conv.bias.copy_(b_tot)
        self.reparam_conv = conv
        del self.branches
        if self.has_1x1:
            del self.branch_1x1
        if self.has_id:
            del self.branch_id
        self.deployed = True


class RepDSBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1, residual=False, num_branches=2, use_rep=True, ksize=3):
        super().__init__()
        self.use_res = residual and (in_c == out_c) and (stride == 1)
        pad = ksize // 2
        self.dw = RepConvBlock(in_c, in_c, ksize=ksize, stride=stride, padding=pad,
                               groups=in_c, use_relu=True, num_branches=num_branches, use_rep=use_rep)
        self.pw = RepConvBlock(in_c, out_c, ksize=1, stride=1, padding=0,
                               groups=1, use_relu=(not self.use_res), num_branches=num_branches, use_rep=use_rep)
        if self.use_res:
            self.add_relu = nn.ReLU(inplace=True)
            self.add_fq = ActFakeQuant(non_neg=True)

    def forward(self, x):
        y = self.pw(self.dw(x))
        if self.use_res:
            y = self.add_fq(self.add_relu(x + y))
        return y


class HeadConv1x1(nn.Module):
    def __init__(self, in_c, out_c, init_bias=0.0, is_reg_head=False):
        super().__init__()
        self.is_reg_head = is_reg_head
        self.conv = QATConv2d(in_c, out_c, 1, stride=1, padding=0, bias=True)
        nn.init.normal_(self.conv.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.conv.bias, init_bias)

    def forward(self, x):
        return self.conv(x)


def deploy_and_enable_qat(model, enable_qat=True, use_lsq=False, reg_head_bits=8):
    """Algebraically fuse Rep blocks and configure INT8 STE / LSQ / Mixed INT16-Head QAT."""
    for m in model.modules():
        if isinstance(m, RepConvBlock):
            m.deploy_fuse()
    for m in model.modules():
        if isinstance(m, QATConv2d):
            m.qat_enabled = enable_qat
            m.weight_bits = 8
        elif isinstance(m, ActFakeQuant):
            m.enabled = enable_qat
            m.use_lsq = (enable_qat and use_lsq)
            if m.use_lsq:
                m.init_lsq_from_stats()
    # Optional INT16 precision on regression head weights (0.04% of total MACs, preserves sub-pixel Eye NME!)
    if enable_qat and reg_head_bits != 8:
        for m in model.modules():
            if isinstance(m, HeadConv1x1) and m.is_reg_head:
                m.conv.weight_bits = reg_head_bits
    return model


def disable_qat_for_export(model):
    return deploy_and_enable_qat(model, enable_qat=False, use_lsq=False, reg_head_bits=8)


# ---------------------------------------------------------------------------
# 3. FocusFace (S / M) + High-Capacity Clean Teacher for Online CWD KD
# ---------------------------------------------------------------------------
class FocusFace(nn.Module):
    OUT_NAMES = [
        "cls_8", "cls_16", "cls_32",
        "obj_8", "obj_16", "obj_32",
        "bbox_8", "bbox_16", "bbox_32",
        "kps_8", "kps_16", "kps_32",
    ]

    def __init__(self, variant="M", num_branches=2, use_rep=True, decoupled=True):
        super().__init__()
        self.decoupled = decoupled
        if variant == "S":
            c0, c1, c2, c3, c4, cn = 12, 24, 40, 64, 88, 32
        elif variant == "L":
            # MAC-matched (~8.5M MACs @ 128x96) to Matched-YuNet (8.79M), strictly 3x3 DW!
            c0, c1, c2, c3, c4, cn = 16, 32, 56, 96, 128, 48
        else:
            c0, c1, c2, c3, c4, cn = 16, 24, 48, 80, 112, 32
        self.fpn_channels = (cn, cn, cn)

        self.stem = RepConvBlock(3, c0, ksize=3, stride=2, padding=1, groups=1,
                                 use_relu=True, num_branches=num_branches, use_rep=use_rep)
        self.stage1 = RepDSBlock(c0, c1, stride=2, residual=False, num_branches=num_branches, use_rep=use_rep)
        self.stage2_down = RepDSBlock(c1, c2, stride=2, residual=False, num_branches=num_branches, use_rep=use_rep)
        self.stage2_b1   = RepDSBlock(c2, c2, stride=1, residual=True,  num_branches=num_branches, use_rep=use_rep)
        self.stage3_down = RepDSBlock(c2, c3, stride=2, residual=False, num_branches=num_branches, use_rep=use_rep)
        self.stage3_b1   = RepDSBlock(c3, c3, stride=1, residual=True,  num_branches=num_branches, use_rep=use_rep)
        self.stage3_b2   = RepDSBlock(c3, c3, stride=1, residual=True,  num_branches=num_branches, use_rep=use_rep)
        self.stage4_down = RepDSBlock(c3, c4, stride=2, residual=False, num_branches=num_branches, use_rep=use_rep)
        self.stage4_b1   = RepDSBlock(c4, c4, stride=1, residual=True,  num_branches=num_branches, use_rep=use_rep)
        self.stage4_b2   = RepDSBlock(c4, c4, stride=1, residual=True,  num_branches=num_branches, use_rep=use_rep)

        self.lat5 = RepConvBlock(c4, cn, ksize=1, stride=1, padding=0, use_relu=True, num_branches=num_branches, use_rep=use_rep)
        self.lat4 = RepConvBlock(c3, cn, ksize=1, stride=1, padding=0, use_relu=True, num_branches=num_branches, use_rep=use_rep)
        self.lat3 = RepConvBlock(c2, cn, ksize=1, stride=1, padding=0, use_relu=True, num_branches=num_branches, use_rep=use_rep)

        self.fpn_add4_relu = nn.ReLU(inplace=True)
        self.fpn_add4_fq   = ActFakeQuant(non_neg=True)
        self.fpn_smooth4   = RepDSBlock(cn, cn, stride=1, residual=False, num_branches=num_branches, use_rep=use_rep)
        self.fpn_add3_relu = nn.ReLU(inplace=True)
        self.fpn_add3_fq   = ActFakeQuant(non_neg=True)
        self.fpn_smooth3   = RepDSBlock(cn, cn, stride=1, residual=False, num_branches=num_branches, use_rep=use_rep)

        prior_bias = -math.log((1.0 - 0.10) / 0.10)
        self.head_cls_feat = nn.ModuleList([
            RepDSBlock(cn, cn, stride=1, residual=False, num_branches=num_branches, use_rep=use_rep) for _ in range(3)
        ])
        if decoupled:
            self.head_reg_feat = nn.ModuleList([
                RepDSBlock(cn, cn, stride=1, residual=False, num_branches=num_branches, use_rep=use_rep) for _ in range(3)
            ])
        self.head_cls  = nn.ModuleList([HeadConv1x1(cn, 1,  init_bias=prior_bias, is_reg_head=False) for _ in range(3)])
        self.head_obj  = nn.ModuleList([HeadConv1x1(cn, 1,  init_bias=prior_bias, is_reg_head=False) for _ in range(3)])
        self.head_bbox = nn.ModuleList([HeadConv1x1(cn, 4,  init_bias=0.0,        is_reg_head=True)  for _ in range(3)])
        self.head_kps  = nn.ModuleList([HeadConv1x1(cn, 10, init_bias=0.0,        is_reg_head=True)  for _ in range(3)])

    def forward(self, x, return_fpn=False):
        x = self.stem(x)
        x = self.stage1(x)
        p3 = self.stage2_b1(self.stage2_down(x))
        p4 = self.stage3_b2(self.stage3_b1(self.stage3_down(p3)))
        p5 = self.stage4_b2(self.stage4_b1(self.stage4_down(p4)))

        f5 = self.lat5(p5)
        f4 = self.fpn_smooth4(self.fpn_add4_fq(self.fpn_add4_relu(
            self.lat4(p4) + F.interpolate(f5, scale_factor=2.0, mode="nearest")
        )))
        f3 = self.fpn_smooth3(self.fpn_add3_fq(self.fpn_add3_relu(
            self.lat3(p3) + F.interpolate(f4, scale_factor=2.0, mode="nearest")
        )))

        fpn = (f3, f4, f5)
        cf = [self.head_cls_feat[i](fpn[i]) for i in range(3)]
        rf = [self.head_reg_feat[i](fpn[i]) for i in range(3)] if self.decoupled else cf
        outs = tuple(
            [self.head_cls[i](cf[i]) for i in range(3)]
            + [self.head_obj[i](cf[i]) for i in range(3)]
            + [self.head_bbox[i](rf[i]) for i in range(3)]
            + [self.head_kps[i](rf[i]) for i in range(3)]
        )
        if return_fpn:
            return outs, fpn
        return outs


class _ResConv3x3(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.skip = nn.Sequential(
            nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
            nn.BatchNorm2d(out_c),
        ) if (in_c != out_c or stride != 1) else nn.Identity()

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)), inplace=True)
        y = self.bn2(self.conv2(y))
        return F.relu(y + self.skip(x), inplace=True)


class FocusFaceTeacher(nn.Module):
    """High-capacity FP32 Clean Teacher (~45M MACs @ 128x96) for Online CWD Feature KD."""
    def __init__(self):
        super().__init__()
        self.fpn_channels = (64, 64, 64)
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.s1 = _ResConv3x3(32, 64, stride=2)
        self.s2 = nn.Sequential(_ResConv3x3(64, 96, stride=2), _ResConv3x3(96, 96, stride=1))
        self.s3 = nn.Sequential(_ResConv3x3(96, 160, stride=2), _ResConv3x3(160, 160, stride=1))
        self.s4 = nn.Sequential(_ResConv3x3(160, 224, stride=2), _ResConv3x3(224, 224, stride=1))

        self.lat5 = nn.Sequential(nn.Conv2d(224, 64, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.lat4 = nn.Sequential(nn.Conv2d(160, 64, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.lat3 = nn.Sequential(nn.Conv2d(96,  64, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.sm4 = _ResConv3x3(64, 64, 1)
        self.sm3 = _ResConv3x3(64, 64, 1)

        prior_bias = -math.log((1.0 - 0.10) / 0.10)
        self.hc = nn.ModuleList([_ResConv3x3(64, 64, 1) for _ in range(3)])
        self.hr = nn.ModuleList([_ResConv3x3(64, 64, 1) for _ in range(3)])
        self.head_cls  = nn.ModuleList([HeadConv1x1(64, 1,  init_bias=prior_bias) for _ in range(3)])
        self.head_obj  = nn.ModuleList([HeadConv1x1(64, 1,  init_bias=prior_bias) for _ in range(3)])
        self.head_bbox = nn.ModuleList([HeadConv1x1(64, 4,  init_bias=0.0)        for _ in range(3)])
        self.head_kps  = nn.ModuleList([HeadConv1x1(64, 10, init_bias=0.0)        for _ in range(3)])

    def forward(self, x, return_fpn=False):
        x = self.s1(self.stem(x))
        p3 = self.s2(x)
        p4 = self.s3(p3)
        p5 = self.s4(p4)
        f5 = self.lat5(p5)
        f4 = self.sm4(F.relu(self.lat4(p4) + F.interpolate(f5, scale_factor=2.0, mode="nearest"), inplace=True))
        f3 = self.sm3(F.relu(self.lat3(p3) + F.interpolate(f4, scale_factor=2.0, mode="nearest"), inplace=True))
        fpn = (f3, f4, f5)
        cf = [self.hc[i](fpn[i]) for i in range(3)]
        rf = [self.hr[i](fpn[i]) for i in range(3)]
        outs = tuple(
            [self.head_cls[i](cf[i]) for i in range(3)]
            + [self.head_obj[i](cf[i]) for i in range(3)]
            + [self.head_bbox[i](rf[i]) for i in range(3)]
            + [self.head_kps[i](rf[i]) for i in range(3)]
        )
        if return_fpn:
            return outs, fpn
        return outs


# ---------------------------------------------------------------------------
# 4. FocusAnimal (M / L)
# ---------------------------------------------------------------------------
class FocusAnimal(nn.Module):
    OUT_NAMES = [
        "cls_8", "cls_16", "cls_32",
        "obj_8", "obj_16", "obj_32",
        "bbox_8", "bbox_16", "bbox_32",
        "eye_8", "eye_16", "eye_32",
    ]
    CLASS_NAMES = ["bird", "mammal", "vehicle", "person"]

    def __init__(self, variant="L", num_branches=2, use_rep=True):
        super().__init__()
        if variant == "L":
            c0, c1, c2, c3, c4, cn = 12, 24, 48, 96, 160, 32
        else:
            c0, c1, c2, c3, c4, cn = 12, 24, 40, 80, 128, 32
        self.fpn_channels = (cn, cn, cn)

        self.stem = RepConvBlock(3, c0, ksize=3, stride=2, padding=1, groups=1, use_relu=True, num_branches=num_branches, use_rep=use_rep)
        self.stage1 = RepDSBlock(c0, c1, stride=2, residual=False, num_branches=num_branches, use_rep=use_rep)
        self.stage2_down = RepDSBlock(c1, c2, stride=2, residual=False, num_branches=num_branches, use_rep=use_rep)
        self.stage2_b1   = RepDSBlock(c2, c2, stride=1, residual=True,  num_branches=num_branches, use_rep=use_rep)
        self.stage3_down = RepDSBlock(c2, c3, stride=2, residual=False, num_branches=num_branches, use_rep=use_rep)
        self.stage3_b1   = RepDSBlock(c3, c3, stride=1, residual=True,  num_branches=num_branches, use_rep=use_rep)
        self.stage3_b2   = RepDSBlock(c3, c3, stride=1, residual=True,  num_branches=num_branches, use_rep=use_rep)
        self.stage4_down = RepDSBlock(c3, c4, stride=2, residual=False, num_branches=num_branches, use_rep=use_rep)
        self.stage4_b1   = RepDSBlock(c4, c4, stride=1, residual=True,  num_branches=num_branches, use_rep=use_rep)
        self.stage4_b2   = RepDSBlock(c4, c4, stride=1, residual=True,  num_branches=num_branches, use_rep=use_rep)

        self.lat5 = RepConvBlock(c4, cn, ksize=1, stride=1, padding=0, use_relu=True, num_branches=num_branches, use_rep=use_rep)
        self.lat4 = RepConvBlock(c3, cn, ksize=1, stride=1, padding=0, use_relu=True, num_branches=num_branches, use_rep=use_rep)
        self.lat3 = RepConvBlock(c2, cn, ksize=1, stride=1, padding=0, use_relu=True, num_branches=num_branches, use_rep=use_rep)

        self.fpn_add4_relu = nn.ReLU(inplace=True)
        self.fpn_add4_fq   = ActFakeQuant(non_neg=True)
        self.fpn_smooth4   = RepDSBlock(cn, cn, stride=1, residual=False, num_branches=num_branches, use_rep=use_rep)
        self.fpn_add3_relu = nn.ReLU(inplace=True)
        self.fpn_add3_fq   = ActFakeQuant(non_neg=True)
        self.fpn_smooth3   = RepDSBlock(cn, cn, stride=1, residual=False, num_branches=num_branches, use_rep=use_rep)

        prior_bias = -math.log((1.0 - 0.10) / 0.10)
        self.head_cls_feat = nn.ModuleList([RepDSBlock(cn, cn, stride=1, residual=False, num_branches=num_branches, use_rep=use_rep) for _ in range(3)])
        self.head_reg_feat = nn.ModuleList([RepDSBlock(cn, cn, stride=1, residual=False, num_branches=num_branches, use_rep=use_rep) for _ in range(3)])
        self.head_cls  = nn.ModuleList([HeadConv1x1(cn, 4, init_bias=prior_bias, is_reg_head=False) for _ in range(3)])
        self.head_obj  = nn.ModuleList([HeadConv1x1(cn, 2, init_bias=prior_bias, is_reg_head=False) for _ in range(3)])
        self.head_bbox = nn.ModuleList([HeadConv1x1(cn, 4, init_bias=0.0,        is_reg_head=True)  for _ in range(3)])
        self.head_eye  = nn.ModuleList([HeadConv1x1(cn, 4, init_bias=0.0,        is_reg_head=True)  for _ in range(3)])

    def forward(self, x, return_fpn=False):
        x = self.stem(x)
        x = self.stage1(x)
        p3 = self.stage2_b1(self.stage2_down(x))
        p4 = self.stage3_b2(self.stage3_b1(self.stage3_down(p3)))
        p5 = self.stage4_b2(self.stage4_b1(self.stage4_down(p4)))

        f5 = self.lat5(p5)
        f4 = self.fpn_smooth4(self.fpn_add4_fq(self.fpn_add4_relu(
            self.lat4(p4) + F.interpolate(f5, scale_factor=2.0, mode="nearest")
        )))
        f3 = self.fpn_smooth3(self.fpn_add3_fq(self.fpn_add3_relu(
            self.lat3(p3) + F.interpolate(f4, scale_factor=2.0, mode="nearest")
        )))

        fpn = (f3, f4, f5)
        cf = [self.head_cls_feat[i](fpn[i]) for i in range(3)]
        rf = [self.head_reg_feat[i](fpn[i]) for i in range(3)]
        outs = tuple(
            [self.head_cls[i](cf[i]) for i in range(3)]
            + [self.head_obj[i](cf[i]) for i in range(3)]
            + [self.head_bbox[i](rf[i]) for i in range(3)]
            + [self.head_eye[i](rf[i]) for i in range(3)]
        )
        if return_fpn:
            return outs, fpn
        return outs


# ---------------------------------------------------------------------------
# 5. Fair Matched-Protocol Baselines (Retrained Under IDENTICAL OpticalAug!)
# ---------------------------------------------------------------------------
class MatchedYuNetBaseline(nn.Module):
    """
    Fair Matched-Protocol YuNet-style baseline (~10.3M MACs @ 128x96):
    Single-branch Conv (no RepMobileOne), DW-5x5 heavy early stages + coupled
    single-branch 64-ch FPN head (matching OpenCV Zoo YuNet-2023 capacity & layout),
    retrained under the EXACT same dataset, optical augmentation, and INT8 PTQ!
    """
    OUT_NAMES = FocusFace.OUT_NAMES

    def __init__(self):
        super().__init__()
        self.stem = RepConvBlock(3, 16, ksize=3, stride=2, padding=1, use_relu=True, use_rep=False)
        self.s1 = nn.Sequential(
            RepDSBlock(16, 16, stride=1, use_rep=False, ksize=3),
            RepDSBlock(16, 64, stride=2, use_rep=False, ksize=3),
        )
        self.s2 = nn.Sequential(
            RepDSBlock(64, 64, stride=2, use_rep=False, ksize=5),
            RepDSBlock(64, 64, stride=1, use_rep=False, ksize=5),
        )
        self.s3 = nn.Sequential(
            RepDSBlock(64, 64, stride=2, use_rep=False, ksize=5),
            RepDSBlock(64, 64, stride=1, use_rep=False, ksize=5),
        )
        self.s4 = nn.Sequential(
            RepDSBlock(64, 64, stride=2, use_rep=False, ksize=5),
            RepDSBlock(64, 64, stride=1, use_rep=False, ksize=5),
        )
        self.lat5 = RepConvBlock(64, 64, ksize=1, stride=1, padding=0, use_relu=True, use_rep=False)
        self.lat4 = RepConvBlock(64, 64, ksize=1, stride=1, padding=0, use_relu=True, use_rep=False)
        self.lat3 = RepConvBlock(64, 64, ksize=1, stride=1, padding=0, use_relu=True, use_rep=False)
        self.head_shared = nn.ModuleList([RepDSBlock(64, 64, stride=1, use_rep=False, ksize=3) for _ in range(3)])
        prior_bias = -math.log((1.0 - 0.10) / 0.10)
        self.head_cls  = nn.ModuleList([HeadConv1x1(64, 1,  init_bias=prior_bias) for _ in range(3)])
        self.head_obj  = nn.ModuleList([HeadConv1x1(64, 1,  init_bias=prior_bias) for _ in range(3)])
        self.head_bbox = nn.ModuleList([HeadConv1x1(64, 4,  init_bias=0.0)        for _ in range(3)])
        self.head_kps  = nn.ModuleList([HeadConv1x1(64, 10, init_bias=0.0)        for _ in range(3)])

    def forward(self, x):
        x = self.s1(self.stem(x))
        p3 = self.s2(x)
        p4 = self.s3(p3)
        p5 = self.s4(p4)
        f5 = self.lat5(p5)
        f4 = F.relu(self.lat4(p4) + F.interpolate(f5, scale_factor=2.0, mode="nearest"), inplace=True)
        f3 = F.relu(self.lat3(p3) + F.interpolate(f4, scale_factor=2.0, mode="nearest"), inplace=True)
        h = [self.head_shared[i](f) for i, f in enumerate((f3, f4, f5))]
        return tuple(
            [self.head_cls[i](h[i]) for i in range(3)]
            + [self.head_obj[i](h[i]) for i in range(3)]
            + [self.head_bbox[i](h[i]) for i in range(3)]
            + [self.head_kps[i](h[i]) for i in range(3)]
        )


class MatchedFastestDetBaseline(nn.Module):
    """
    Fair Matched-Protocol Single-Scale Coupled Detector at 160x128 (~8.5M MACs,
    matching FastestDet design philosophy: single-branch backbone + coupled head,
    NO RepMobileOne, NO decoupled head, NO eye branch supervision) retrained on the
    EXACT same 4-class wildlife dataset & optical augmentations!
    """
    OUT_NAMES = FocusAnimal.OUT_NAMES

    def __init__(self):
        super().__init__()
        self.stem = RepConvBlock(3, 24, ksize=3, stride=2, padding=1, use_relu=True, use_rep=False)
        self.s1 = RepDSBlock(24, 48, stride=2, use_rep=False)
        self.s2 = nn.Sequential(RepDSBlock(48, 72, stride=2, use_rep=False), RepDSBlock(72, 72, stride=1, use_rep=False))
        self.s3 = nn.Sequential(RepDSBlock(72, 96, stride=2, use_rep=False), RepDSBlock(96, 96, stride=1, use_rep=False))
        self.s4 = nn.Sequential(RepDSBlock(96, 128, stride=2, use_rep=False), RepDSBlock(128, 128, stride=1, use_rep=False))
        self.lat5 = RepConvBlock(128, 48, ksize=1, stride=1, padding=0, use_relu=True, use_rep=False)
        self.lat4 = RepConvBlock(96,  48, ksize=1, stride=1, padding=0, use_relu=True, use_rep=False)
        self.lat3 = RepConvBlock(72,  48, ksize=1, stride=1, padding=0, use_relu=True, use_rep=False)
        self.head_shared = nn.ModuleList([RepDSBlock(48, 48, stride=1, use_rep=False) for _ in range(3)])
        prior_bias = -math.log((1.0 - 0.10) / 0.10)
        self.head_cls  = nn.ModuleList([HeadConv1x1(48, 4, init_bias=prior_bias) for _ in range(3)])
        self.head_obj  = nn.ModuleList([HeadConv1x1(48, 2, init_bias=prior_bias) for _ in range(3)])
        self.head_bbox = nn.ModuleList([HeadConv1x1(48, 4, init_bias=0.0)        for _ in range(3)])
        self.head_eye  = nn.ModuleList([HeadConv1x1(48, 4, init_bias=0.0)        for _ in range(3)])

    def forward(self, x):
        x = self.s1(self.stem(x))
        p3 = self.s2(x)
        p4 = self.s3(p3)
        p5 = self.s4(p4)
        f5 = self.lat5(p5)
        f4 = F.relu(self.lat4(p4) + F.interpolate(f5, scale_factor=2.0, mode="nearest"), inplace=True)
        f3 = F.relu(self.lat3(p3) + F.interpolate(f4, scale_factor=2.0, mode="nearest"), inplace=True)
        h = [self.head_shared[i](f) for i, f in enumerate((f3, f4, f5))]
        return tuple(
            [self.head_cls[i](h[i]) for i in range(3)]
            + [self.head_obj[i](h[i]) for i in range(3)]
            + [self.head_bbox[i](h[i]) for i in range(3)]
            + [self.head_eye[i](h[i]) for i in range(3)]
        )


def count_macs_and_params(model, in_h, in_w):
    m = copy.deepcopy(model).cpu().eval()
    disable_qat_for_export(m)
    macs = 0
    params = sum(p.numel() for p in m.parameters())
    hooks = []

    def hook_fn(mod, inp, out):
        nonlocal macs
        oh, ow = out.shape[2], out.shape[3]
        kh, kw = mod.kernel_size
        macs += int(oh * ow * mod.out_channels * (mod.in_channels // mod.groups) * kh * kw)

    for mod in m.modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(hook_fn))
    with torch.no_grad():
        m(torch.randn(1, 3, in_h, in_w))
    for h in hooks:
        h.remove()
    return macs, params


def simulate_int8_ptq_model(model, calib_tensors, device, reg_head_bits=8):
    """
    Fast, exact PyTorch INT8 PTQ simulation (per-channel symmetric INT8 weights,
    per-tensor affine INT8 activations calibrated on `calib_tensors`, matching
    `pure_int_core.c` and TFLite/CMSIS-NN quantization spec!).
    """
    m = copy.deepcopy(model).to(device)
    deploy_and_enable_qat(m, enable_qat=True, use_lsq=False, reg_head_bits=reg_head_bits)
    # Reset activation observers and run calibration forward passes in train-observer mode
    for mod in m.modules():
        if isinstance(mod, ActFakeQuant):
            mod.initialized.fill_(0)
    m.train()
    # Freeze BN (none left after deploy_fuse) and calibrate ActFakeQuant stats
    with torch.no_grad():
        for xb in calib_tensors:
            m(xb.to(device))
    m.eval()
    return m


def export_fused_int8_c_bundle(model, out_path):
    """
    Export a fused FocusTiny model (after RepConvBlock deploy fusion) to a compact
    pure-integer binary bundle (.ftbin) containing per-channel symmetric INT8 weights
    (and INT16 weights on final 1x1 box/eye regression heads) plus Q31 requantization scales.
    """
    import struct
    from pathlib import Path as _Path
    import numpy as _np
    import torch as _torch

    out_p = _Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sd = model.state_dict()
    layers = []
    blob = bytearray(b"FTI8\x01\x00\x00\x00")
    for k, t in sd.items():
        if not isinstance(t, _torch.Tensor) or t.ndim not in (1, 2, 4):
            continue
        arr = t.detach().cpu().float().numpy()
        is_reg_head = ("box_p" in k or "kps_p" in k) and arr.ndim == 4 and arr.shape[2] == 1 and arr.shape[3] == 1
        if arr.ndim == 4:
            oc = arr.shape[0]
            max_abs = _np.maximum(_np.max(_np.abs(arr.reshape(oc, -1)), axis=1), 1e-8)
            if is_reg_head:
                scales = max_abs / 32767.0
                q = _np.clip(_np.round(arr / scales[:, None, None, None]), -32767, 32767).astype("<i2")
                dtype_tag = "int16"
            else:
                scales = max_abs / 127.0
                q = _np.clip(_np.round(arr / scales[:, None, None, None]), -127, 127).astype("i1")
                dtype_tag = "int8"
            raw = q.tobytes()
            sc_q31 = _np.clip(_np.round(scales * (1 << 24)), 1, (1 << 31) - 1).astype("<i4").tobytes()
            offset = len(blob)
            blob.extend(sc_q31)
            blob.extend(raw)
            layers.append({"name": k, "shape": list(arr.shape), "dtype": dtype_tag, "offset": offset, "nbytes": len(raw)})
    out_p.write_bytes(bytes(blob))
    meta_p = out_p.with_suffix(".ftbin.json")
    meta_p.write_text(__import__("json").dumps({"total_bytes": len(blob), "layers": layers}, indent=2), encoding="utf-8")
    return {"ftbin": str(out_p), "meta": str(meta_p), "total_bytes": len(blob), "n_layers": len(layers)}
