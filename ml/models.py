import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from features import emg_frontend_torch


def _fold_bn_params(w: torch.Tensor, b: torch.Tensor | None, bn: nn.BatchNorm1d | nn.BatchNorm2d):
    inv_std = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    shape = (-1,) + (1,) * (w.ndim - 1)
    w_f = w * inv_std.view(shape)
    b_in = torch.zeros_like(bn.running_mean) if b is None else b
    b_f = (b_in - bn.running_mean) * inv_std + bn.bias
    return w_f, b_f


class CircPadPod(nn.Module):
    def __init__(self, pad_p: int = 1):
        super().__init__()
        self.pad_p = pad_p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.pad(x, (self.pad_p, self.pad_p, 0, 0), mode="circular")  # wrap pod 7 to pod 0


class QARepVGGBlock1D_T(nn.Module):
    def __init__(self, c_in: int, c_out: int, k_t: int = 5, s_t: int = 1):
        super().__init__()
        self.c_in, self.c_out, self.k_t, self.s_t = c_in, c_out, k_t, s_t
        self.use_id = (c_in == c_out and s_t == 1)
        self.conv_k = nn.Conv2d(c_in, c_out, (k_t, 1), stride=(s_t, 1), padding=(k_t // 2, 0), bias=False)
        self.conv_3 = nn.Conv2d(c_in, c_out, (3, 1), stride=(s_t, 1), padding=(1, 0), bias=False) if k_t == 5 else None
        self.conv_1 = nn.Conv2d(c_in, c_out, (1, 1), stride=(s_t, 1), padding=(0, 0), bias=False)
        self.post_bn = nn.BatchNorm2d(c_out)  # single bn after branch sum for int8 stability
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv_k(x) + self.conv_1(x)
        if self.conv_3 is not None:
            out = out + self.conv_3(x)
        if self.use_id:
            out = out + x
        return self.act(self.post_bn(out))

    def to_folded(self) -> nn.Sequential:
        with torch.no_grad():
            w_eq = self.conv_k.weight.data.clone()
            mid = self.k_t // 2
            if self.conv_3 is not None:
                w_eq[:, :, 1:4, :] += self.conv_3.weight.data
            w_eq[:, :, mid : mid + 1, :] += self.conv_1.weight.data
            if self.use_id:
                eye = torch.eye(self.c_in, device=w_eq.device, dtype=w_eq.dtype).view(self.c_out, self.c_in, 1, 1)
                w_eq[:, :, mid : mid + 1, :] += eye
            w_f, b_f = _fold_bn_params(w_eq, None, self.post_bn)
            conv = nn.Conv2d(self.c_in, self.c_out, (self.k_t, 1), stride=(self.s_t, 1), padding=(mid, 0), bias=True).to(w_f.device)
            conv.weight.data.copy_(w_f)
            conv.bias.data.copy_(b_f)
        return nn.Sequential(conv, nn.ReLU6(inplace=True))


class QARepVGGBlock1D_Ring(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.c_in, self.c_out = c_in, c_out
        self.use_id = (c_in == c_out)
        self.circ_pad = CircPadPod(1)
        self.conv_3 = nn.Conv2d(c_in, c_out, (1, 3), bias=False)
        self.conv_1 = nn.Conv2d(c_in, c_out, (1, 1), bias=False)
        self.post_bn = nn.BatchNorm2d(c_out)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv_3(self.circ_pad(x)) + self.conv_1(x)
        if self.use_id:
            out = out + x
        return self.act(self.post_bn(out))

    def to_folded(self) -> nn.Sequential:
        with torch.no_grad():
            w_eq = self.conv_3.weight.data.clone()
            w_eq[:, :, :, 1:2] += self.conv_1.weight.data
            if self.use_id:
                eye = torch.eye(self.c_in, device=w_eq.device, dtype=w_eq.dtype).view(self.c_out, self.c_in, 1, 1)
                w_eq[:, :, :, 1:2] += eye
            w_f, b_f = _fold_bn_params(w_eq, None, self.post_bn)
            conv = nn.Conv2d(self.c_in, self.c_out, (1, 3), bias=True).to(w_f.device)
            conv.weight.data.copy_(w_f)
            conv.bias.data.copy_(b_f)
        return nn.Sequential(CircPadPod(1), conv, nn.ReLU6(inplace=True))


class QARepVGG1D_XS(nn.Module):
    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.backbone = nn.Sequential(
            QARepVGGBlock1D_T(4, 8, k_t=5, s_t=2),
            QARepVGGBlock1D_T(8, 8, k_t=3, s_t=2),
            QARepVGGBlock1D_T(8, 12, k_t=3, s_t=2),
            QARepVGGBlock1D_Ring(12, 8),
        )
        self.head_drop = nn.Dropout(0.05)
        self.head = nn.Sequential(
            nn.Linear(64, 48, bias=False),
            nn.BatchNorm1d(48),
            nn.ReLU6(inplace=True),
            nn.Linear(48, num_classes),
        )

    def extract_embed(self, x: torch.Tensor) -> torch.Tensor:
        h = self.backbone(emg_frontend_torch(x))
        return h.mean(dim=2).reshape(x.shape[0], -1)  # 8 ch by 8 pods 64

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.head_drop(self.extract_embed(x)))


class CircDSResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, k_t: int, k_p: int, s_t: int, d_t: int):
        super().__init__()
        pad_t = ((k_t - 1) * d_t) // 2
        self.dw = nn.Sequential(
            CircPadPod(k_p // 2) if k_p > 1 else nn.Identity(),
            nn.Conv2d(c_in, c_in, (k_t, k_p), stride=(s_t, 1), padding=(pad_t, 0), dilation=(d_t, 1), groups=c_in, bias=False),
            nn.BatchNorm2d(c_in),
            nn.ReLU6(inplace=True),
        )
        self.pw = nn.Sequential(
            nn.Conv2d(c_in, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out),
        )
        self.skip = nn.Identity() if (s_t == 1 and c_in == c_out) else nn.Sequential(
            nn.Conv2d(c_in, c_out, 1, stride=(s_t, 1), bias=False),
            nn.BatchNorm2d(c_out),
        )
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.pw(self.dw(x)) + self.skip(x))


class BaselineEMGCNN(nn.Module):
    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(4, 8, (5, 1), stride=(2, 1), padding=(2, 0), bias=False),
            nn.BatchNorm2d(8),
            nn.ReLU6(inplace=True),
        )
        self.blocks = nn.Sequential(
            CircDSResBlock(8, 16, k_t=5, k_p=1, s_t=2, d_t=1),
            CircDSResBlock(16, 16, k_t=3, k_p=1, s_t=1, d_t=2),
            CircDSResBlock(16, 24, k_t=3, k_p=3, s_t=2, d_t=1),
        )
        self.bottleneck = nn.Sequential(
            CircPadPod(1),
            nn.Conv2d(24, 12, (1, 3), bias=False),
            nn.BatchNorm2d(12),
            nn.ReLU6(inplace=True),
        )
        self.head_drop = nn.Dropout(0.05)
        self.head = nn.Sequential(
            nn.Linear(96, 48, bias=False),
            nn.BatchNorm1d(48),
            nn.ReLU6(inplace=True),
            nn.Linear(48, num_classes),
        )

    def extract_embed(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bottleneck(self.blocks(self.stem(emg_frontend_torch(x))))
        return h.mean(dim=2).reshape(x.shape[0], -1)  # 12 ch by 8 pods 96

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.head_drop(self.extract_embed(x)))


class EmgMLP(nn.Module):
    def __init__(self, use_fe: bool = True, window_len: int = 32, num_classes: int = 5):
        super().__init__()
        self.use_fe = use_fe
        in_dim = window_len * 8 * (4 if use_fe else 1)  # 1024 fe mlp or 256 raw mlp
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, 64, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU6(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(64, 64, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU6(inplace=True),
        )
        self.head = nn.Linear(64, num_classes)

    def extract_embed(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_fe:
            feat = emg_frontend_torch(x).permute(0, 2, 3, 1).reshape(x.shape[0], -1)
        else:
            feat = ((x - x.mean(dim=1, keepdim=True)) / 32.0).reshape(x.shape[0], -1)
        return self.backbone(feat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_embed(x))


def fold_model(model: nn.Module) -> nn.Module:
    m = copy.deepcopy(model).eval()

    def _fold_qarep(parent: nn.Module):
        for name, child in list(parent.named_children()):
            if isinstance(child, (QARepVGGBlock1D_T, QARepVGGBlock1D_Ring)):
                setattr(parent, name, child.to_folded())
            else:
                _fold_qarep(child)

    def _fold_seq_bn(parent: nn.Module):
        for name, child in list(parent.named_children()):
            _fold_seq_bn(child)
            if isinstance(child, nn.Sequential):
                layers = list(child.children())
                out = []
                i = 0
                while i < len(layers):
                    cur = layers[i]
                    nxt = layers[i + 1] if i + 1 < len(layers) else None
                    if isinstance(cur, (nn.Conv2d, nn.Linear)) and isinstance(nxt, (nn.BatchNorm2d, nn.BatchNorm1d)):
                        w_f, b_f = _fold_bn_params(cur.weight.data, cur.bias.data if cur.bias is not None else None, nxt)
                        if isinstance(cur, nn.Conv2d):
                            fused = nn.Conv2d(cur.in_channels, cur.out_channels, cur.kernel_size, cur.stride, cur.padding, cur.dilation, cur.groups, bias=True).to(w_f.device)
                        else:
                            fused = nn.Linear(cur.in_features, cur.out_features, bias=True).to(w_f.device)
                        fused.weight.data.copy_(w_f)
                        fused.bias.data.copy_(b_f)
                        out.append(fused)
                        i += 2
                    else:
                        out.append(cur)
                        i += 1
                setattr(parent, name, nn.Sequential(*out))

    _fold_qarep(m)
    _fold_seq_bn(m)
    return m.eval()
