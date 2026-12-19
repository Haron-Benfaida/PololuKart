"""Calibration experiment for the PoluluKart EMG classifier.

    python run_experiment.py [--trials 3] [--workers 12] [--out results/NAME] [--targets a,b]

Each target is a subject with >= MIN_TARGET_REPS reps of each motion it has (the 18 MyoArmband
evaluation subjects with 5 motions, Tomas with 4, Ben with 3). Per target and trial, each motion's
reps are shuffled: CALIBRATION_REPS (2) are the calibration reps, all other reps are the test reps.
Every method is scored on the same test reps. The target, and any subject holding copies of its
recordings, is never in the population or donor set.

The backbone network is fixed in every method; a method only decides what data the robot's
shrinkage LDA head (emg_dsp_lda_fit) is fitted on:

  none         no data from the target: the LDA is fitted on all windows of the other subjects.
  device       the on-device procedure: 100 consecutive 20 ms ticks of one hold per pose
               (first calibration rep, from 0.3 s), as EmgClassifier.lf records them.
  device_2rep  the same LDA on all windows of both calibration reps: the real data method 3 gets.
  synthetic    method 3 (ee149 emg_calibration.generate, unchanged): 3 covariance-matched donors
               transported onto the target's calibration covariances, 100 synthetic reps per
               motion, plus the 2 calibration reps (S+C); the LDA is fitted on all their windows.

Metrics on the test reps (windows of 32 samples every 4 samples = every 20 ms tick, starting 0.3 s
into a rep, as ee149 scores):
  window_*   the LDA's decision per window (argmax, no temporal logic).
  stream_*   the test reps concatenated in random order and run through the firmware's decision
             logic (MAV rest gate, hysteresis, debounce, fwd/rev guard), ticks scored when the
             window lies inside one rep from 0.3 s on. Needs a rest class (not Ben).
  *_acc is accuracy, *_bal_acc the mean per-class recall.
"""
import argparse
import ctypes
import hashlib
import json
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import kartnet as kn
from common import (EMB_NPZ, GT_NPZ, HOLD_START_FRAMES, KART_CLASS_OF_MOTION, MOTIONS, RESULTS_DIR,
                    SELF_COLLECTED, ground_truth_npz, import_ee149)

cal, _ = import_ee149()

METHODS = ("none", "device", "device_2rep", "synthetic")
MIN_TARGET_REPS = 12
CALIBRATION_REPS = cal.CALIBRATION_REPS
SCORE_FROM = HOLD_START_FRAMES + kn.W - 1     # a tick is scored once its window starts >= 0.3 s into the rep
COMPARISONS = [("device", "none"), ("device_2rep", "device"), ("synthetic", "device_2rep"),
               ("synthetic", "device"), ("synthetic", "none")]


# ---------------------------------------------------------------- data

def load_ground_truth(refresh=True):
    """{subject: {motion: [recording, ...]}} of ground_truth/ in file-name order, read from the GT_NPZ cache
    (refreshed first unless refresh=False, as in the workers, which start after the main process did it)."""
    archive = np.load(ground_truth_npz() if refresh else GT_NPZ)
    data = {}
    for key in archive.files:
        if key == "_source":
            continue
        subject, motion, index = key.split("/")
        data.setdefault(subject, {m: {} for m in MOTIONS})[motion][int(index)] = archive[key]
    return {s: {m: [reps[i] for i in sorted(reps)] for m, reps in d.items()} for s, d in data.items()}


def digest(*parts):
    """sha256 over bytes and file contents (Path)."""
    h = hashlib.sha256()
    for part in parts:
        h.update(part if isinstance(part, bytes) else Path(part).read_bytes())
    return h.hexdigest()


def real_embeddings(data):
    """{(subject, motion, rep): (embeddings, MAV)} of every rep's windows from 0.3 s on, cached in EMB_NPZ."""
    with np.load(GT_NPZ) as archive:
        source = str(archive["_source"]).encode()           # hash of the ground_truth/ CSVs
    key = digest(source, kn.MODEL_HEADER, Path(kn.__file__))
    if EMB_NPZ.exists():
        cached = np.load(EMB_NPZ)
        if str(cached["key"]) == key:
            return {tuple(k.split("/")[:2]) + (int(k.split("/")[2]),): (cached[k], cached[k[:-4] + "/mav"])
                    for k in cached.files if k.endswith("/emb")}
    print("Computing the embeddings of the real recordings (one time)", flush=True)
    backbone, out = kn.Backbone(), {"key": np.array(key)}
    for subject, recordings in data.items():
        for motion, reps in recordings.items():
            for index, recording in enumerate(reps):
                emb, mav = kn.embed(backbone, recording, HOLD_START_FRAMES)
                out[f"{subject}/{motion}/{index}/emb"], out[f"{subject}/{motion}/{index}/mav"] = emb, mav
    np.savez(EMB_NPZ, **out)
    return real_embeddings(data)


def fingerprints(recordings):
    return {r.tobytes() for reps in recordings.values() for r in reps}


def target_motions(recordings, min_reps=MIN_TARGET_REPS):
    """The motions with enough reps, in kart class order (all 5 -> LDA class index == kart class)."""
    return sorted((m for m in MOTIONS if len(recordings[m]) >= min_reps), key=KART_CLASS_OF_MOTION.get)


# ---------------------------------------------------------------- one target

def _init_worker():
    if sys.platform == "win32":     # below normal priority, so the machine stays usable
        kernel32 = ctypes.windll.kernel32
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000)
    global DATA, EMB, BACKBONE
    DATA = load_ground_truth(refresh=False)
    EMB = real_embeddings(DATA)
    BACKBONE = kn.Backbone()


def recall_scores(truth, pred, classes):
    recalls = [np.mean(pred[truth == c] == c) for c in classes if np.any(truth == c)]
    return float(np.mean(truth == pred)), float(np.mean(recalls))


def run_target(task):
    name, n_trials = task
    started = time.perf_counter()
    target = DATA[name]
    motions = target_motions(target)
    k = len(motions)
    kart = np.array([KART_CLASS_OF_MOTION[m] for m in motions])
    has_rest = "rest" in motions

    own = fingerprints(target)
    others = {u: r for u, r in DATA.items() if u != name and not own & fingerprints(r)}
    excluded = sorted(set(DATA) - set(others) - {name})
    population = sorted(u for u, r in others.items() if all(r[m] for m in motions))

    # method "none": LDA on every window of the population, rest gate from the population's median rest MAV
    pop_stats = kn.LdaStats(k)
    for u in population:
        for c, m in enumerate(motions):
            for i in range(len(DATA[u][m])):
                pop_stats.add(c, EMB[u, m, i][0])
    pop_mav_rest = (float(np.median([np.mean(np.concatenate([EMB[u, "rest", i][1] for i in range(len(DATA[u]["rest"]))]))
                                     for u in population])) if has_rest else np.nan)
    model_none = kn.lda_fit(pop_stats)
    donors = cal.prepare_donors({u: others[u] for u in population})

    rows, confusion = [], []
    for trial in range(n_trials):
        seed = [trial, zlib.crc32(name.encode())]
        rng = np.random.default_rng(seed)
        split = {}
        for m in MOTIONS:                                   # ee149 order, so splits use the ee149 seeding scheme
            if m in motions:
                order = rng.permutation(len(target[m])).tolist()
                split[m] = (order[:CALIBRATION_REPS], order[CALIBRATION_REPS:])

        dev, two = kn.LdaStats(k), kn.LdaStats(k)
        for c, m in enumerate(motions):
            first = split[m][0][0]
            dev.add(c, EMB[name, m, first][0][:kn.DEVICE_CAL_WINDOWS])
            for i in split[m][0]:
                two.add(c, EMB[name, m, i][0])
        if has_rest:
            mav_rest_dev = float(np.mean(EMB[name, "rest", split["rest"][0][0]][1][:kn.DEVICE_CAL_WINDOWS]))
            mav_rest_two = float(np.mean(np.concatenate([EMB[name, "rest", i][1] for i in split["rest"][0]])))
        else:
            mav_rest_dev = mav_rest_two = np.nan

        calibration = {m: [target[m][i] for i in split[m][0]] for m in motions}
        synthetic, report = cal.generate(calibration, donors, np.random.default_rng(seed))
        syn = two.copy()
        for c, m in enumerate(motions):
            fe, _ = kn.features(np.concatenate([kn.windows(r, HOLD_START_FRAMES) for r in synthetic[m]]))
            syn.add(c, BACKBONE(fe))

        models = {"none": (model_none, pop_mav_rest), "device": (kn.lda_fit(dev), mav_rest_dev),
                  "device_2rep": (kn.lda_fit(two), mav_rest_two), "synthetic": (kn.lda_fit(syn), mav_rest_two)}

        # test windows, per rep
        test_emb = np.concatenate([EMB[name, m, i][0] for m in motions for i in split[m][1]])
        test_y = np.concatenate([np.full(len(EMB[name, m, i][0]), c) for c, m in enumerate(motions) for i in split[m][1]])

        # test stream: the test reps in random order, one tick every 4 samples
        order = [(m, i) for m in motions for i in split[m][1]]
        order = [order[j] for j in np.random.default_rng(seed + [1]).permutation(len(order))]
        stream = np.concatenate([target[m][i] for m, i in order])
        label = np.concatenate([np.full(len(target[m][i]), KART_CLASS_OF_MOTION[m]) for m, i in order])
        offset = np.concatenate([np.arange(len(target[m][i])) for m, i in order])
        fe, stream_mav = kn.features(kn.windows(stream, 0))
        stream_emb = BACKBONE(fe)
        newest = np.arange(len(fe)) * kn.STRIDE + kn.W - 1
        scored = offset[newest] >= SCORE_FROM
        truth = label[newest][scored]

        for method, (model, mav_rest) in models.items():
            pred = kn.lda_scores(model, test_emb).argmax(axis=1)
            w_acc, w_bal = recall_scores(test_y, pred, range(k))
            s_acc = s_bal = np.nan
            if has_rest:
                decided = kn.DeviceLogic(mav_rest, kart).run(kn.lda_scores(model, stream_emb), stream_mav)[scored]
                s_acc, s_bal = recall_scores(truth, decided, kart)
                pairs, counts = np.unique(np.stack([truth, decided], axis=1), axis=0, return_counts=True)
                confusion += [(name, trial, method, "stream", int(t), int(p), int(n)) for (t, p), n in zip(pairs, counts)]
            pairs, counts = np.unique(np.stack([kart[test_y], kart[pred]], axis=1), axis=0, return_counts=True)
            confusion += [(name, trial, method, "window", int(t), int(p), int(n)) for (t, p), n in zip(pairs, counts)]
            rows.append({"target": name, "group": "self" if name in SELF_COLLECTED else name.split("_")[0],
                         "n_classes": k, "trial": trial, "method": method,
                         "window_acc": w_acc, "window_bal_acc": w_bal, "stream_acc": s_acc, "stream_bal_acc": s_bal,
                         "test_windows": len(test_y), "stream_ticks_scored": int(scored.sum()), "mav_rest": mav_rest,
                         "calibration_reps": json.dumps({m: split[m][0] for m in motions}),
                         "donors": json.dumps([d["user"] for d in report["donors"]]) if method == "synthetic" else ""})
    info = {"target": name, "motions": motions, "population": len(population), "excluded_copies": excluded,
            "seconds": round(time.perf_counter() - started, 1)}
    return rows, confusion, info


# ---------------------------------------------------------------- summary

def summarize(per_trial):
    metrics = ["window_acc", "window_bal_acc", "stream_acc", "stream_bal_acc"]
    per_target = per_trial.groupby(["target", "group", "n_classes", "method"], sort=False)[metrics].agg(["mean", "std"])
    per_target.columns = [f"{a}_{b}" for a, b in per_target.columns]
    per_target = per_target.reset_index()

    rows = []
    sets = {"all targets": per_target, "5-class targets": per_target[per_target.n_classes == 5],
            "self-collected": per_target[per_target.group == "self"]}
    for set_name, frame in sets.items():
        for metric in metrics:
            wide = frame.pivot(index="target", columns="method", values=f"{metric}_mean")
            for method in METHODS:
                values = wide[method].dropna()
                if len(values):
                    rows.append({"set": set_name, "metric": metric, "comparison": method, "targets": len(values),
                                 "mean": values.mean(), "median": values.median(), "min": values.min(),
                                 "better_in": None, "worse_in": None, "wilcoxon_p": None})
            for a, b in COMPARISONS:
                diff = (wide[a] - wide[b]).dropna()
                if len(diff) == 0:
                    continue
                p = wilcoxon(diff).pvalue if len(diff) >= 6 and np.any(diff != 0) else np.nan
                rows.append({"set": set_name, "metric": metric, "comparison": f"{a} - {b}", "targets": len(diff),
                             "mean": diff.mean(), "median": diff.median(), "min": diff.min(),
                             "better_in": int((diff > 0).sum()), "worse_in": int((diff < 0).sum()), "wilcoxon_p": p})
    return per_target, pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--targets", help="comma-separated subset of targets")
    parser.add_argument("--out", type=Path, help="output folder (default results/trials<N>)")
    args = parser.parse_args()
    out = args.out or RESULTS_DIR / f"trials{args.trials}"
    out.mkdir(parents=True, exist_ok=True)

    data = load_ground_truth()
    real_embeddings(data)                                    # build the cache before the workers start
    targets = [s for s in sorted(data) if len(target_motions(data[s])) >= 2]
    if args.targets:
        targets = [t for t in targets if t in args.targets.split(",")]
    print(f"{len(data)} subjects, {len(targets)} targets, {args.trials} trials, methods: {', '.join(METHODS)}", flush=True)

    started = time.perf_counter()
    rows, confusion = [], []
    with ProcessPoolExecutor(min(args.workers, len(targets)), initializer=_init_worker) as pool:
        for target_rows, target_confusion, info in pool.map(run_target, [(t, args.trials) for t in targets]):
            rows += target_rows
            confusion += target_confusion
            print(f"{info['target']}: {len(info['motions'])} motions, population {info['population']}, "
                  f"excluded copies {info['excluded_copies'] or 'none'}, {info['seconds']} s", flush=True)

    per_trial = pd.DataFrame(rows)
    per_target, summary = summarize(per_trial)
    per_trial.to_csv(out / "per_trial.csv", index=False)
    per_target.to_csv(out / "per_target.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(confusion, columns=["target", "trial", "method", "metric", "true_class", "pred_class", "count"]
                 ).to_csv(out / "confusion.csv", index=False)
    config = {"trials": args.trials, "targets": targets, "methods": METHODS, "min_target_reps": MIN_TARGET_REPS,
              "calibration_reps": CALIBRATION_REPS, "kart_class_of_motion": KART_CLASS_OF_MOTION,
              "device_cal_windows": kn.DEVICE_CAL_WINDOWS, "stride": kn.STRIDE, "window": kn.W,
              "score_from_frame": SCORE_FROM, "lda_lambda": kn.LDA_LAM, "hysteresis": kn.HYST_STAY,
              "mav_floor": kn.MAV_FLOOR, "model_sha256": hashlib.sha256(kn.model_bytes()).hexdigest(),
              "ee149": {n: getattr(cal, n) for n in ("COV_SIGMA", "GAIN_RANGE", "NUM_DONORS", "SYNTHETIC_PER_MOTION",
                                                      "SHRINKAGE", "HOLD_START_SECONDS")},
              "minutes": round((time.perf_counter() - started) / 60, 1)}
    (out / "run_config.json").write_text(json.dumps(config, indent=2))
    pd.set_option("display.width", 200)
    print(summary[summary.metric.isin(["window_acc", "stream_acc"])].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
