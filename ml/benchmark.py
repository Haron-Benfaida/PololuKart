import argparse
from pathlib import Path

import numpy as np
import torch

from models import fold_model
from train import build_model, fit_diag_lda, load_cache

ARCHS = ("xs", "baseline", "fe_mlp", "raw_mlp")


def load_folded_model(arch: str, weights_path: Path, window_len: int, dev: torch.device) -> torch.nn.Module:
    model = fold_model(build_model(arch, window_len))
    raw = np.load(weights_path)
    state = {k: torch.from_numpy(raw[k]) for k in raw.files}
    model.load_state_dict(state)
    return model.to(dev).eval()


def count_backbone_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for n, p in model.named_parameters() if not n.startswith("head"))


@torch.no_grad()
def embed_all(model: torch.nn.Module, arr: np.ndarray, dev: torch.device) -> np.ndarray:
    chunks = []
    for s in range(0, len(arr), 512):
        xb = torch.from_numpy(arr[s : s + 512]).float().to(dev)
        chunks.append(model.extract_embed(xb).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def eval_model(model: torch.nn.Module, data: dict[str, np.ndarray], dev: torch.device, lam: float = 0.40) -> dict[str, float]:
    e_tr = embed_all(model, data["eval_tr_x"], dev)
    e_te = np.concatenate([embed_all(model, data["eval_t0_x"], dev), embed_all(model, data["eval_t1_x"], dev)], axis=0)
    y_te = np.concatenate([data["eval_t0_y"], data["eval_t1_y"]], axis=0)
    sub_te = np.concatenate([data["eval_t0_sub"], data["eval_t1_sub"]], axis=0)

    sub_accs = []
    all_preds = np.empty_like(y_te)
    for sid in np.unique(sub_te):
        cal = (data["eval_tr_sub"] == sid) & (data["eval_tr_cycle"] == 0)  # single hold calibration
        w, b = fit_diag_lda(e_tr[cal], data["eval_tr_y"][cal], lam=lam)
        te = sub_te == sid
        preds = np.argmax(e_te[te] @ w.T + b, axis=1)
        all_preds[te] = preds
        sub_accs.append(float(np.mean(preds == y_te[te])))

    active = y_te != 0  # non stop frames for safety tail errors
    false_turbo = float(np.mean((all_preds[active] == 3) & (y_te[active] != 3)))
    false_uturn = float(np.mean((all_preds[active] == 4) & (y_te[active] != 4)))
    return {
        "mean_acc": float(np.mean(sub_accs)),
        "median_acc": float(np.median(sub_accs)),
        "worst_acc": float(np.min(sub_accs)),
        "false_turbo": false_turbo,
        "false_uturn": false_uturn,
        "params": float(count_backbone_params(model)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--weights-dir", type=Path, required=True)
    p.add_argument("--window", type=int, default=32)
    p.add_argument("--lam", type=float, default=0.40)
    p.add_argument("--archs", nargs="+", choices=ARCHS, default=list(ARCHS))
    args = p.parse_args()

    dev = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    data = load_cache(args.cache, args.window)

    print(f"{'arch':<10} {'params':>8} {'mean':>7} {'median':>7} {'worst':>7} {'f_turbo':>8} {'f_uturn':>8}")
    for arch in args.archs:
        wpath = args.weights_dir / f"{arch}_w{args.window}_weights.npz"
        if not wpath.exists():
            print(f"{arch:<10} missing {wpath}")
            continue
        m = load_folded_model(arch, wpath, args.window, dev)
        r = eval_model(m, data, dev, lam=args.lam)
        print(
            f"{arch:<10} {int(r['params']):>8d} "
            f"{r['mean_acc']*100:>6.2f}% {r['median_acc']*100:>6.2f}% {r['worst_acc']*100:>6.2f}% "
            f"{r['false_turbo']*100:>7.2f}% {r['false_uturn']*100:>7.2f}%"
        )


if __name__ == "__main__":
    main()
