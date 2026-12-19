"""Check kartnet.py against the firmware code.

    python check_kartnet.py

1. features() against emg_dsp_build_fe() from src/hal/emg_dsp.c, compiled with gcc: every
   feature byte and the MAV must be identical, on real windows and on edge cases.
2. The batched backbone against batch-1 calls (the robot runs batch 1): identical embeddings.
3. lda_fit()/lda_scores() against emg_dsp_lda_accum/fit/score in C on 100 windows per class
   (the on-device calibration size): same predicted class.
"""
import ctypes
import subprocess
import time

import numpy as np

import kartnet as kn
from common import DATA_DIR, KART_DIR, MOTIONS, ground_truth_npz

C_SOURCE = KART_DIR / "src" / "hal" / "emg_dsp.c"
DLL = DATA_DIR / "build" / "emg_dsp.dll"


class EmgLda(ctypes.Structure):
    _fields_ = [("sum", ctypes.c_int32 * kn.D * 5), ("sq", ctypes.c_int32 * kn.D * 5), ("n", ctypes.c_int32 * 5),
                ("w", ctypes.c_float * kn.D * 5), ("b", ctypes.c_float * 5)]


def load_c():
    DLL.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["gcc", "-O2", "-shared", "-o", str(DLL), str(C_SOURCE)], check=True)
    lib = ctypes.CDLL(str(DLL))
    i8p = ctypes.POINTER(ctypes.c_int8)
    lib.emg_dsp_build_fe.argtypes, lib.emg_dsp_build_fe.restype = [i8p, i8p], ctypes.c_float
    lib.emg_dsp_lda_reset_all.argtypes = [ctypes.POINTER(EmgLda)]
    lib.emg_dsp_lda_accum.argtypes = [ctypes.POINTER(EmgLda), ctypes.c_int, i8p]
    lib.emg_dsp_lda_fit.argtypes = [ctypes.POINTER(EmgLda)]
    lib.emg_dsp_lda_score.argtypes, lib.emg_dsp_lda_score.restype = [ctypes.POINTER(EmgLda), i8p, ctypes.c_uint8], ctypes.c_uint8
    return lib, i8p


def test_windows(gt, rng):
    real = []
    for key in rng.choice(sorted(k for k in gt.files if k != "_source"), 60, replace=False):
        w = kn.windows(gt[key], 0)
        real.append(w[rng.choice(len(w), min(len(w), 100), replace=False)])
    edge = [rng.integers(-128, 128, (2000, kn.W, 8)).astype(np.int8),       # full-scale noise
            np.full((1, kn.W, 8), -128, np.int8), np.full((1, kn.W, 8), 127, np.int8),
            np.tile(np.array([-128, 127], np.int8).repeat(8).reshape(2, 8), (16, 1))[None],   # max slope
            rng.integers(-3, 4, (500, kn.W, 8)).astype(np.int8)]            # near rest: rounding of the mean
    return np.concatenate(real + edge)


def main():
    rng = np.random.default_rng(1)
    gt = np.load(ground_truth_npz())
    lib, i8p = load_c()

    win = test_windows(gt, rng)
    fe, mav = kn.features(win)
    fe_c = np.empty_like(fe)
    mav_c = np.empty(len(win), np.float32)
    for i in range(len(win)):
        mav_c[i] = lib.emg_dsp_build_fe(win[i].ctypes.data_as(i8p), fe_c[i].ctypes.data_as(i8p))
    print(f"1. features: {len(win)} windows, feature bytes different: {int((fe != fe_c).sum())}, "
          f"MAV different: {int((mav != mav_c).sum())}")
    assert (fe == fe_c).all() and (mav == mav_c).all()

    backbone = kn.Backbone()
    t = time.perf_counter()
    emb = backbone(fe)
    per_window = (time.perf_counter() - t) / len(fe) * 1e6
    sub = rng.choice(len(fe), 1500, replace=False)
    single = np.stack([backbone.single(fe[i]) for i in sub])
    print(f"2. backbone: batched vs batch-1 on {len(sub)} windows, different bytes: {int((emb[sub] != single).sum())} "
          f"({per_window:.1f} us/window batched)")
    assert (emb[sub] == single).all()

    # 3. LDA on 100 windows per class from one eval subject, as the robot calibrates
    subject = "eval_male0"
    lda_c = EmgLda()
    lib.emg_dsp_lda_reset_all(ctypes.byref(lda_c))
    stats, test_emb, test_y = kn.LdaStats(5), [], []
    for cls, motion in enumerate(("rest", "fist", "hand_open", "wrist_flexion", "wrist_extension")):
        e_cal, _ = kn.embed(backbone, gt[f"{subject}/{motion}/0"], 60)
        e_cal = np.ascontiguousarray(e_cal[:kn.DEVICE_CAL_WINDOWS])
        for row in e_cal:
            lib.emg_dsp_lda_accum(ctypes.byref(lda_c), cls, row.ctypes.data_as(i8p))
        stats.add(cls, e_cal)
        e_test, _ = kn.embed(backbone, gt[f"{subject}/{motion}/5"], 60)
        test_emb.append(e_test)
        test_y += [cls] * len(e_test)
    lib.emg_dsp_lda_fit(ctypes.byref(lda_c))
    model = kn.lda_fit(stats)
    w_c = np.array([[lda_c.w[c][d] for d in range(kn.D)] for c in range(5)])
    test_emb = np.ascontiguousarray(np.concatenate(test_emb))
    pred = kn.lda_scores(model, test_emb).argmax(axis=1)
    pred_c = np.array([lib.emg_dsp_lda_score(ctypes.byref(lda_c), row.ctypes.data_as(i8p), 255) for row in test_emb])
    rel = np.abs(model[0] - w_c).max() / np.abs(w_c).max()
    print(f"3. LDA: max relative weight difference {rel:.2e}, predictions different: {int((pred != pred_c).sum())} "
          f"of {len(pred)} (accuracy on 1 held-out rep: {np.mean(pred == np.array(test_y)):.3f})")
    assert (pred == pred_c).all()
    print("All checks passed.")


if __name__ == "__main__":
    main()
