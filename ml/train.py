import argparse
import copy
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from features import CLASS_ORIG_IDS, augment_emg
from models import BaselineEMGCNN, EmgMLP, QARepVGG1D_XS, fold_model


def ste_weight_quant(w: torch.Tensor) -> torch.Tensor:
    dims = tuple(range(1, w.ndim))
    scale = w.detach().abs().amax(dim=dims, keepdim=True).clamp(min=1e-8) / 127.0
    w_q = torch.clamp(torch.round(w / scale), -127.0, 127.0) * scale
    return w + (w_q - w).detach()  # straight through estimator


def ste_act_quant(x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        rmin = torch.minimum(x.min(), torch.zeros((), device=x.device, dtype=x.dtype))
        rmax = torch.maximum(x.max(), torch.zeros((), device=x.device, dtype=x.dtype))
        scale = ((rmax - rmin) / 255.0).clamp(min=1e-7)
        zp = torch.clamp(torch.round(-128.0 - rmin / scale), -128.0, 127.0)
    x_q = (torch.clamp(torch.round(x / scale) + zp, -128.0, 127.0) - zp) * scale
    return x + (x_q - x).detach()


class QATConv2d(nn.Module):
    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        self.conv = conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = ste_weight_quant(self.conv.weight)
        y = F.conv2d(x, w, self.conv.bias, self.conv.stride, self.conv.padding, self.conv.dilation, self.conv.groups)
        return ste_act_quant(y)


class QATLinear(nn.Module):
    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.lin = lin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ste_act_quant(F.linear(x, ste_weight_quant(self.lin.weight), self.lin.bias))


class QATReLU6(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ste_act_quant(F.relu6(x))


def wrap_qat(clean_folded: nn.Module) -> nn.Module:
    m = copy.deepcopy(clean_folded)

    def _rec(parent: nn.Module):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Conv2d):
                setattr(parent, name, QATConv2d(child))
            elif isinstance(child, nn.Linear):
                setattr(parent, name, QATLinear(child))
            elif isinstance(child, nn.ReLU6):
                setattr(parent, name, QATReLU6())
            else:
                _rec(child)

    _rec(m)
    return m


def unwrap_qat(qat_model: nn.Module) -> nn.Module:
    m = copy.deepcopy(qat_model).cpu().eval()

    def _rec(parent: nn.Module):
        for name, child in list(parent.named_children()):
            if isinstance(child, QATConv2d):
                setattr(parent, name, child.conv)
            elif isinstance(child, QATLinear):
                setattr(parent, name, child.lin)
            elif isinstance(child, QATReLU6):
                setattr(parent, name, nn.ReLU6(inplace=True))
            else:
                _rec(child)

    _rec(m)
    return m.eval()


def fit_diag_lda(z: np.ndarray, y: np.ndarray, lam: float = 0.40) -> tuple[np.ndarray, np.ndarray]:
    k, d = 5, z.shape[1]
    mu = np.zeros((k, d), dtype=np.float64)
    var = np.zeros(d, dtype=np.float64)
    for c in range(k):
        zc = z[y == c].astype(np.float64)
        mu[c] = zc.mean(axis=0)
        var += np.maximum(zc.var(axis=0), 0.0)
    var /= float(k)
    dm = max(float(var.mean()), 1e-2)
    iv = 1.0 / ((1.0 - lam) * var + lam * dm)  # diagonal shrinkage
    w = mu * iv[None, :]
    b = -0.5 * np.sum(mu * w, axis=1)
    return w.astype(np.float32), b.astype(np.float32)


def load_cache(cache_path: Path, window_len: int) -> dict[str, np.ndarray]:
    raw = dict(np.load(cache_path))
    lut = np.full(int(raw["pre_train_y"].max()) + 1, -1, dtype=np.int64)
    for new_id, orig_id in enumerate(CLASS_ORIG_IDS):
        lut[orig_id] = new_id

    out: dict[str, np.ndarray] = {}
    for split in ("pre_train", "pre_val", "eval_tr", "eval_t0", "eval_t1"):
        mask = np.isin(raw[f"{split}_y"], CLASS_ORIG_IDS)
        xs = raw[f"{split}_x"][mask]
        if window_len < xs.shape[1]:
            xs = xs[:, -window_len:, :]
        out[f"{split}_x"] = xs
        out[f"{split}_y"] = lut[raw[f"{split}_y"][mask]]
        out[f"{split}_sub"] = raw[f"{split}_sub"][mask]
        if f"{split}_cycle" in raw:
            out[f"{split}_cycle"] = raw[f"{split}_cycle"][mask]
    return out


@torch.no_grad()
def eval_acc(model: nn.Module, x: torch.Tensor, y: torch.Tensor, dev: torch.device) -> float:
    model.eval()
    correct = 0
    for s in range(0, len(y), 512):
        preds = model(x[s : s + 512].to(dev)).argmax(dim=1).cpu()
        correct += int((preds == y[s : s + 512]).sum().item())
    return correct / float(len(y))


@torch.no_grad()
def eval_unseen_diag_lda(model: nn.Module, data: dict[str, np.ndarray], dev: torch.device) -> float:
    model.eval()

    def _embed(arr: np.ndarray) -> np.ndarray:
        chunks = []
        for s in range(0, len(arr), 512):
            xb = torch.from_numpy(arr[s : s + 512]).float().to(dev)
            chunks.append(model.extract_embed(xb).cpu().numpy())
        return np.concatenate(chunks, axis=0)

    e_tr = _embed(data["eval_tr_x"])
    e_te = np.concatenate([_embed(data["eval_t0_x"]), _embed(data["eval_t1_x"])], axis=0)
    y_te = np.concatenate([data["eval_t0_y"], data["eval_t1_y"]], axis=0)
    sub_te = np.concatenate([data["eval_t0_sub"], data["eval_t1_sub"]], axis=0)

    accs = []
    for sid in np.unique(sub_te):
        cal_mask = (data["eval_tr_sub"] == sid) & (data["eval_tr_cycle"] == 0)
        w, b = fit_diag_lda(e_tr[cal_mask], data["eval_tr_y"][cal_mask], lam=0.40)
        te_mask = sub_te == sid
        preds = np.argmax(e_te[te_mask] @ w.T + b, axis=1)
        accs.append(float(np.mean(preds == y_te[te_mask])))
    return float(np.mean(accs))


def build_model(arch: str, window_len: int) -> nn.Module:
    if arch == "xs":
        return QARepVGG1D_XS()
    if arch == "baseline":
        return BaselineEMGCNN()
    if arch == "fe_mlp":
        return EmgMLP(use_fe=True, window_len=window_len)
    if arch == "raw_mlp":
        return EmgMLP(use_fe=False, window_len=window_len)
    raise ValueError(f"unknown arch {arch}")


def train_and_qat(arch: str, data: dict[str, np.ndarray], window_len: int, out_path: Path, seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))

    x_tr = torch.from_numpy(data["pre_train_x"]).float()
    y_tr = torch.from_numpy(data["pre_train_y"]).long()
    x_va = torch.from_numpy(data["pre_val_x"]).float()
    y_va = torch.from_numpy(data["pre_val_y"]).long()

    model = build_model(arch, window_len).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=32, eta_min=5e-5)

    best_val, best_state = -1.0, None
    for _ in range(32):
        model.train()
        perm = torch.randperm(len(y_tr))
        for s in range(0, len(y_tr), 512):
            idx = perm[s : s + 512]
            xb = augment_emg(x_tr[idx].to(dev))
            yb = y_tr[idx].to(dev)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        va = eval_acc(model, x_va, y_va, dev)
        if va > best_val:
            best_val = va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    folded = fold_model(model.cpu().eval())  # collapse repvgg branches and bn before qat

    qat = wrap_qat(folded).to(dev)
    fp32_ref = copy.deepcopy(folded).to(dev).eval()
    opt_q = torch.optim.AdamW(qat.parameters(), lr=2.5e-4, weight_decay=2e-3)
    sched_q = torch.optim.lr_scheduler.LambdaLR(
        opt_q,
        lr_lambda=lambda ep: (0.25 + 0.75 * (ep + 1) / 2.0) if ep < 2 else (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * (ep - 2) / 12.0))),
    )

    best_q, best_q_state = -1.0, None
    for _ in range(14):
        qat.train()
        perm = torch.randperm(len(y_tr))
        for s in range(0, len(y_tr), 384):
            idx = perm[s : s + 384]
            xb = augment_emg(x_tr[idx].to(dev))
            yb = y_tr[idx].to(dev)
            with torch.no_grad():
                t_logits = fp32_ref(xb)
            opt_q.zero_grad(set_to_none=True)
            logits = qat(xb)
            ce = F.cross_entropy(logits, yb, label_smoothing=0.03)
            kd = F.kl_div(F.log_softmax(logits / 2.5, dim=1), F.softmax(t_logits / 2.5, dim=1), reduction="batchmean") * (2.5 * 2.5)
            (0.5 * ce + 0.5 * kd).backward()  # self distillation keeps int8 close to fp32
            torch.nn.utils.clip_grad_norm_(qat.parameters(), 2.0)
            opt_q.step()
        sched_q.step()
        va = eval_acc(qat, x_va, y_va, dev)
        if va > best_q:
            best_q = va
            best_q_state = {k: v.detach().cpu().clone() for k, v in qat.state_dict().items()}

    qat.load_state_dict(best_q_state)
    clean = unwrap_qat(qat)
    lda_acc = eval_unseen_diag_lda(clean.to(dev), data, dev)
    np.savez(out_path, **{k: v.cpu().numpy() for k, v in clean.state_dict().items()})
    print(f"[{arch}] fp32_val={best_val*100:.2f}% qat_val={best_q*100:.2f}% unseen18_diaglda={lda_acc*100:.2f}% -> {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=("xs", "baseline", "fe_mlp", "raw_mlp"), default="xs")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--window", type=int, default=32)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    out = args.out if args.out is not None else Path(f"{args.arch}_w{args.window}_weights.npz")
    train_and_qat(args.arch, load_cache(args.cache, args.window), args.window, out, args.seed)
