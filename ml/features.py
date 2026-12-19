import numpy as np
import torch

CLASS_ORIG_IDS = (0, 5, 6, 2, 4)  # stop fwd rev turbo uturn
FE_IN_ZP = -5
FE_M128 = 58637
FE_M256 = 29319


def dc_remove_torch(x: torch.Tensor) -> torch.Tensor:
    t_len = x.shape[1]
    mult = float(round(32768.0 / float(t_len)))  # matches q15 int shift on rp2040
    dc_mean = torch.round(x.sum(dim=1, keepdim=True) * (mult / 32768.0))
    return x - dc_mean


def emg_frontend_torch(x: torch.Tensor) -> torch.Tensor:
    x_dc = dc_remove_torch(x)
    x_raw = x_dc * (1.0 / 128.0)
    x_abs = x_raw.abs()
    x_rel = x_abs - x_abs.mean(dim=-1, keepdim=True)
    diff = torch.zeros_like(x_dc)
    diff[:, 1:, :] = (x_dc[:, 1:, :] - x_dc[:, :-1, :]).abs()
    x_wl = diff * (1.0 / 256.0)
    return torch.stack([x_raw, x_abs, x_rel, x_wl], dim=1)  # b 4 t 8


def emg_frontend_nhwc_f32(windows_int8: np.ndarray) -> np.ndarray:
    w_f = windows_int8.astype(np.float32)
    t_len = w_f.shape[1]
    mult = float(round(32768.0 / float(t_len)))
    x_dc = w_f - np.round(w_f.sum(axis=1, keepdims=True) * (mult / 32768.0))
    ch0 = x_dc * (1.0 / 128.0)
    ch1 = np.abs(ch0)
    ch2 = ch1 - ch1.mean(axis=2, keepdims=True)
    dx = np.zeros_like(x_dc)
    dx[:, 1:, :] = np.abs(x_dc[:, 1:, :] - x_dc[:, :-1, :])
    ch3 = dx * (1.0 / 256.0)
    return np.stack([ch0, ch1, ch2, ch3], axis=-1).astype(np.float32)


def emg_frontend_q16_np(win_int8: np.ndarray) -> np.ndarray:
    w = win_int8.astype(np.int32)
    t_len = w.shape[0]
    s = w.sum(axis=0, keepdims=True)
    m = np.trunc((s + np.where(s >= 0, t_len // 2, -(t_len // 2))) / t_len).astype(np.int32)  # c trunc div
    dc = w - m
    av = np.abs(dc)
    rm = av.sum(axis=1, keepdims=True) >> 3  # div by 8 pods
    dv = np.zeros_like(dc)
    dv[1:] = np.abs(dc[1:] - dc[:-1])

    def _q16(val: np.ndarray, mult: int) -> np.ndarray:
        return np.clip(((val * mult + 32768) >> 16) + FE_IN_ZP, -128, 127).astype(np.int8)

    return np.stack([
        _q16(dc, FE_M128),
        _q16(av, FE_M128),
        _q16(av - rm, FE_M128),
        _q16(dv, FE_M256),
    ], axis=-1)


def augment_emg(x: torch.Tensor) -> torch.Tensor:
    b, t_len, p = x.shape
    dev = x.device
    g_global = torch.exp(torch.empty((b, 1, 1), device=dev).uniform_(-0.70, 0.70))  # half to 2x force
    g_pod = torch.empty((b, 1, p), device=dev).uniform_(0.75, 1.25)  # skin impedance jitter
    out = x * (g_global * g_pod)

    delta = (torch.rand((b, 1, 1), device=dev) * 2.0 - 1.0) * 0.40
    delta = delta * (torch.rand((b, 1, 1), device=dev) < 0.50).float()  # sub pod rotation
    w = delta.abs()
    out = torch.where(
        delta >= 0,
        (1.0 - w) * out + w * torch.roll(out, 1, dims=-1),
        (1.0 - w) * out + w * torch.roll(out, -1, dims=-1),
    )

    t_shift = int(torch.randint(-4, 5, (1,)).item())
    if t_shift != 0:
        out = torch.roll(out, t_shift, dims=1)

    if torch.rand(1).item() < 0.30:
        cut_w = int(torch.randint(3, 8, (1,)).item())
        t0 = int(torch.randint(0, t_len - cut_w + 1, (1,)).item())
        out = out.clone()
        out[:, t0 : t0 + cut_w, :] = 0.0

    sigma = torch.empty((b, 1, 1), device=dev).uniform_(0.0, 3.0)
    return out + torch.randn_like(out) * sigma
