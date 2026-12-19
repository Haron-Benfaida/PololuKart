"""Offline model of the PoluluKart EMG classifier, matching the firmware.

- features(): numpy port of emg_dsp_build_fe() (src/hal/emg_dsp.c), integer-exact.
- Backbone: the int8 TFLite model from src/hal/model_xs_5c_w32.h, run with the LiteRT reference
  kernels (the robot runs TFLM with CMSIS-NN, which is built to match them for int8; TFLM itself
  is not run here because the pico-tflmicro submodule is not checked out).
- LdaStats / lda_fit(): emg_dsp_lda_accum/fit (shrinkage LDA, lambda 0.4) from sufficient statistics,
  in float64 (the robot uses int32 sums and float32).
- lda_scores(): emg_dsp_lda_score without the hysteresis term.
- DeviceLogic: the INFER-mode decision logic of EmgClassifier.lf (MAV gate, hysteresis, U-turn and
  forward/reverse guards, debounce), with the arm assumed horizontal.
check_kartnet.py verifies features() against the C code and the batched backbone against single calls.
"""
import re

import numpy as np

from common import MODEL_HEADER

W = 32                  # EMG_DSP_W: window, samples
STRIDE = 4              # one classification per 20 ms tick at 200 Hz
D = 64                  # EMG_DSP_D: embedding size
OUT_ZP = -128           # EMG_DSP_OUT_ZP
FE_IN_ZP = -5
FE_M128, FE_M256 = 58637, 29319
LDA_LAM = 0.40
HYST_STAY = 16.0        # EMG_DSP_HYST_STAY
MAV_FLOOR = 1.4         # CLF_MAV_FLOOR
DEVICE_CAL_WINDOWS = 100   # ticks recorded per pose during on-device calibration


# ---------------------------------------------------------------- windows and features

def windows(recording, start=0, stride=STRIDE):
    """(N, 32, 8) int8 windows of one recording, window starts at start, start+stride, ..."""
    if len(recording) - start < W:
        return np.empty((0, W, 8), np.int8)
    view = np.lib.stride_tricks.sliding_window_view(recording[start:], W, axis=0)[::stride]
    return np.ascontiguousarray(view.transpose(0, 2, 1))


def features(win):
    """emg_dsp_build_fe for a batch: (N, 32, 8) int8 -> ((N, 32, 8, 4) int8 NHWC, (N,) float32 MAV)."""
    x = win.astype(np.int32)
    s = x.sum(axis=1)                                                  # (N, 8)
    m = np.fix((s + np.where(s >= 0, 16, -16)) / W).astype(np.int32)  # C division truncates toward 0
    dc = x - m[:, None, :]
    av = np.abs(dc)
    sav = av.sum(axis=2)                                               # (N, 32)
    rm = sav >> 3
    dv = np.zeros_like(dc)
    dv[:, 1:] = np.abs(dc[:, 1:] - dc[:, :-1])

    def q16_clip(value, mult):
        return np.clip(((value * mult + 32768) >> 16) + FE_IN_ZP, -128, 127).astype(np.int8)

    fe = np.stack([q16_clip(dc, FE_M128), q16_clip(av, FE_M128),
                   q16_clip(av - rm[..., None], FE_M128), q16_clip(dv, FE_M256)], axis=-1)
    mav = sav.sum(axis=1).astype(np.float32) / np.float32(W * 8)
    return fe, mav


# ---------------------------------------------------------------- backbone

def model_bytes(header=MODEL_HEADER):
    text = header.read_text()
    body = text[text.index("{", text.index("kModelXs5cW32")):text.rindex("}")]
    return bytes(int(h, 16) for h in re.findall(r"0x([0-9a-fA-F]{2})", body))


class Backbone:
    """The int8 TFLite backbone. __call__ takes (N, 32, 8, 4) int8 and returns (N, 64) int8."""

    def __init__(self, batch=512):
        # Reference kernels: TFLM (and CMSIS-NN in it) is built to match them bit for bit. LiteRT's
        # default optimized kernels and XNNPACK round some requantizations differently (+-1 LSB
        # from the first conv on, ~6 % of embedding bytes).
        from ai_edge_litert.interpreter import Interpreter, OpResolverType
        self.batch = batch
        self.interpreter = Interpreter(model_content=model_bytes(), num_threads=1,
                                       experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
        self.input_index = self.interpreter.get_input_details()[0]["index"]
        self.output_index = self.interpreter.get_output_details()[0]["index"]
        self.size = None

    def _resize(self, n):
        if n != self.size:
            self.interpreter.resize_tensor_input(self.input_index, [n, W, 8, 4], strict=False)
            self.interpreter.allocate_tensors()
            self.size = n

    def __call__(self, fe):
        out = np.empty((len(fe), D), np.int8)
        for start in range(0, len(fe), self.batch):
            chunk = fe[start:start + self.batch]
            self._resize(len(chunk))
            self.interpreter.set_tensor(self.input_index, chunk)
            self.interpreter.invoke()
            out[start:start + len(chunk)] = self.interpreter.get_tensor(self.output_index).reshape(len(chunk), D)
        return out

    def single(self, fe1):
        """One window through a batch-1 interpreter, as on the robot."""
        self._resize(1)
        self.interpreter.set_tensor(self.input_index, fe1[None])
        self.interpreter.invoke()
        return self.interpreter.get_tensor(self.output_index).reshape(D).copy()


def embed(backbone, recording, start, stride=STRIDE):
    """(embeddings (N, 64) int8, MAV (N,)) of the windows of one recording."""
    fe, mav = features(windows(recording, start, stride))
    return backbone(fe), mav


# ---------------------------------------------------------------- LDA head

class LdaStats:
    """Per-class sufficient statistics of u = embedding - OUT_ZP (emg_dsp_lda_accum)."""

    def __init__(self, n_classes):
        self.n = np.zeros(n_classes)
        self.sum = np.zeros((n_classes, D))
        self.sq = np.zeros((n_classes, D))

    def add(self, cls, emb):
        u = emb.astype(np.float64) - OUT_ZP
        self.n[cls] += len(u)
        self.sum[cls] += u.sum(axis=0)
        self.sq[cls] += (u * u).sum(axis=0)
        return self

    def __iadd__(self, other):
        self.n += other.n
        self.sum += other.sum
        self.sq += other.sq
        return self

    def copy(self):
        new = LdaStats(len(self.n))
        new += self
        return new


def lda_fit(stats):
    """emg_dsp_lda_fit: (w (K, 64), b (K,)). Variance is the per-class variance averaged over the K classes."""
    k = len(stats.n)
    n = np.maximum(stats.n, 1)[:, None]
    mu = stats.sum / n
    v = stats.sq / n - mu * mu
    var = np.where(v > 0, v, 0).sum(axis=0) / k
    dm = max(var.mean(), 1e-2)
    w = mu / ((1 - LDA_LAM) * var + LDA_LAM * dm)
    b = -0.5 * (mu * w).sum(axis=1)
    return w, b


def lda_scores(model, emb):
    w, b = model
    return (emb.astype(np.float64) - OUT_ZP) @ w.T + b


# ---------------------------------------------------------------- device decision logic

class DeviceLogic:
    """INFER mode of EmgClassifier.lf, one call per 20 ms tick. step() returns a kart class
    (0 stop/rest, 1 fwd, 2 rev, 3 turbo, 4 uturn). `kart_of_class[i]` is the kart class of LDA
    class i; with all 5 classes in kart order this is the firmware exactly. Needs a rest class:
    the MAV gate outputs class 0."""

    def __init__(self, mav_rest, kart_of_class):
        self.mav_rest = mav_rest
        self.kart_of_class = np.asarray(kart_of_class)
        assert 0 in self.kart_of_class, "the MAV gate needs a rest class"
        self.cur = self.cand = 0
        self.cand_cnt = self.fwd_rev_lock = 0

    def run(self, scores, mav):
        """Kart class per tick for a stream: scores = lda_scores() of each tick's window, mav its MAV."""
        return np.array([self.step(s, m) for s, m in zip(scores, mav)], np.int8)

    def step(self, scores, mav):
        if self.fwd_rev_lock > 0:
            self.fwd_rev_lock -= 1
        if self.cur in (1, 3):
            self.fwd_rev_lock = 12
        if mav < self.mav_rest + MAV_FLOOR:
            p = 0
        else:
            s = scores.copy()
            s[self.kart_of_class == self.cur] += HYST_STAY
            p = int(self.kart_of_class[np.argmax(s)])
        if p == 2 and self.fwd_rev_lock > 0:
            p = 0
        if p == self.cur:
            self.cand, self.cand_cnt = self.cur, 0
        else:
            if p == self.cand:
                self.cand_cnt += 1
            else:
                self.cand, self.cand_cnt = p, 1
            if self.cand_cnt >= (8 if p == 4 else 2):
                self.cur, self.cand_cnt = p, 0
        return self.cur
