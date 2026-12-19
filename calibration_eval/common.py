"""Paths and constants shared by the calibration experiment scripts."""
import hashlib
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KART_DIR = HERE.parent                                       # PoluluKart
MODEL_HEADER = KART_DIR / "src" / "hal" / "model_xs_5c_w32.h"

GT_DIR = HERE / "ground_truth"                               # <subject>/<motion>_<n>.csv, one 5 s rep per file
GT_MANIFEST = GT_DIR / "manifest.csv"
GT_LICENSE = GT_DIR / "LICENSE_MyoArmbandDataset.txt"
RESULTS_DIR = HERE / "results"

DATA_DIR = HERE / "data"                                     # local caches, not in git
GT_NPZ = DATA_DIR / "ground_truth.npz"                       # ground_truth/ as int8 arrays
EMB_NPZ = DATA_DIR / "embeddings_real.npz"

# Sources of ground_truth/, read only by build_ground_truth.py
EE149_DIR = KART_DIR.parent / "ee149project"
MYOARMBAND_CLONE = EE149_DIR / "data" / "MyoArmbandDataset"  # github.com/UlysseCoteAllard/MyoArmbandDataset @ 4de3efe
EE149_DATASET = EE149_DIR / "data" / "dataset"               # ee149 final-evaluation data (4 motions)

SELF_COLLECTED = ("ben", "tomas")

# The kart's 5 calibration poses (EmgClassifier.lf: REST, FIST, OPEN, TURB, UTRN) and the motion
# recorded for each. hand_open is the "reverse" class in the ee149 pipeline. Which wrist motion is
# turbo and which is U-turn is an assumption; it only matters for the device decision logic
# (U-turn needs 8 ticks to switch, the others 2).
KART_CLASS_OF_MOTION = {"rest": 0, "fist": 1, "hand_open": 2, "wrist_flexion": 3, "wrist_extension": 4}
MOTIONS = ("wrist_flexion", "wrist_extension", "fist", "rest", "hand_open")   # ee149 order

SAMPLE_RATE_HZ = 200
HOLD_START_FRAMES = 60          # 0.3 s: first frames of a rep are reaction time, not scored (same as ee149)


def import_ee149():
    """The ee149 calibration modules, copied unchanged from ee149project/pyomyo/examples/emg_calibration."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import emg_calibration
    import convert_myoarmband
    return emg_calibration, convert_myoarmband


def ground_truth_hash():
    """sha256 over the names and bytes of every ground_truth/<subject>/*.csv."""
    h = hashlib.sha256()
    for path in sorted(GT_DIR.glob("*/*.csv")):
        h.update(path.relative_to(GT_DIR).as_posix().encode() + b"\0")
        h.update(path.read_bytes())
    return h.hexdigest()


def ground_truth_npz():
    """GT_NPZ, rebuilt from ground_truth/ when the CSVs changed. Keys subject/motion/index (file-name
    order, the same as ee149) and _source (ground_truth_hash())."""
    source = ground_truth_hash()
    if GT_NPZ.exists():
        with np.load(GT_NPZ) as archive:
            if "_source" in archive.files and str(archive["_source"]) == source:
                return GT_NPZ
    print(f"Reading {GT_DIR} into {GT_NPZ}", flush=True)
    cal, _ = import_ee149()
    arrays = {"_source": np.array(source)}
    for subject_dir in sorted(p for p in GT_DIR.iterdir() if p.is_dir()):
        recordings = cal.load_recordings(subject_dir)
        for motion in MOTIONS:
            for index, recording in enumerate(recordings[motion]):
                arrays[f"{subject_dir.name}/{motion}/{index}"] = recording
    DATA_DIR.mkdir(exist_ok=True)
    np.savez_compressed(GT_NPZ, **arrays)
    return GT_NPZ
