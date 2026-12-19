"""Download UlysseCoteAllard/MyoArmbandDataset and convert it into the donor dataset.

    python convert_myoarmband.py [DATASET_DIR] [--zip FILE]

DATASET_DIR is data/dataset in the folder of this file if you do not give it. The other
scripts do this step on their first run. The download is the GitHub zip of COMMIT, the
version that the evaluation used. If the download fails, download ARCHIVE_URL in a browser
and give the file with --zip.

Only the classe_*.dat files are read, directly from the zip. Nothing else in the download
is written to disk or run. Each classe_<k>.dat is one ~5 s recording: little-endian int16,
8 channels interleaved per frame, values in the int8 range, no header. Its gesture is k % 7.
Gestures 0 (neutral), 2 (wrist flexion), 4 (wrist extension), 5 (hand close) and 6 (hand
open) become rest, wrist_flexion, wrist_extension, fist and hand_open. Other gestures are not
used. Writes
DATASET_DIR/<eval|pre>_<subject>/<motion>_<nnn>.csv. The files are read directly because
the dataset's own load_pre_training_dataset.py loads class 0 for every Female file (it
resets i=0 inside the loop).

The download holds the 3 sessions of EvaluationDataset/Female0 again as
PreTrainingDataset/Female7, Female8 and Female9. The converter skips a recording that it
already wrote, so those 3 subjects are not written, and the dataset has 37 subjects.
"""
import argparse
import hashlib
import io
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

import emg_calibration as cal

COMMIT = "4de3efef85356fbf565d96a150f386d99165cfee"
ARCHIVE_URL = f"https://github.com/UlysseCoteAllard/MyoArmbandDataset/archive/{COMMIT}.zip"
RECORDING = re.compile(r"[^/]+/(EvaluationDataset|PreTrainingDataset)/([^/]+)/(.*/)?classe_(\d+)\.dat")
GESTURES = {0: "rest", 2: "wrist_flexion", 4: "wrist_extension", 5: "fist", 6: "hand_open"}
PARTS = {"EvaluationDataset": "eval", "PreTrainingDataset": "pre"}


def convert(archive, out):
    """Write the used gestures of each subject in `archive` (a ZipFile) to out/<eval|pre>_<subject>/."""
    files = {}                          # (part, subject) -> [(session folder, class index, member name)]
    for name in archive.namelist():
        match = RECORDING.fullmatch(name)
        if match:
            part, subject, folder, index = match.groups()
            files.setdefault((part, subject), []).append((folder or "", int(index), name))
    written = set()                     # digests of the recordings written so far
    for part, prefix in PARTS.items():
        for subject in sorted(subject for p, subject in files if p == part):
            recordings = {motion: [] for motion in GESTURES.values()}
            for _, index, name in sorted(files[part, subject]):
                motion = GESTURES.get(index % 7)
                data = archive.read(name) if motion else b""
                digest = hashlib.sha256(data).digest()
                if data and digest not in written:
                    written.add(digest)
                    values = np.frombuffer(data, dtype="<i2")
                    recordings[motion].append(cal.to_int8(values[:len(values) // 8 * 8].reshape(-1, 8)))
            name = f"{prefix}_{subject.lower()}"
            if any(recordings.values()):
                cal.save_recordings(Path(out) / name, recordings)
            print(name, {motion: len(r) for motion, r in recordings.items()})


def ensure(dataset, zip_file=None):
    """Download and convert the donors into `dataset`, unless it holds all their motions. True if it did.

    A dataset from an older converter, without a motion of GESTURES, is converted again. Subject
    folders that do not come from MyoArmbandDataset (ben, tomas) stay as they are.
    """
    dataset = Path(dataset)
    if all(any(dataset.glob(f"eval_*/{motion}_*.csv")) for motion in GESTURES.values()):
        return False
    source = zip_file
    if source is None:
        print(f"Downloading the donor recordings (MyoArmbandDataset) for {dataset}")
        try:
            with urllib.request.urlopen(ARCHIVE_URL, timeout=60) as response:
                source = io.BytesIO(response.read())
        except OSError as error:
            raise SystemExit(f"The download failed ({error}). Download {ARCHIVE_URL} in a browser, "
                             f"then run: python convert_myoarmband.py --zip FILE")
    partial = dataset.with_name(dataset.name + "_partial")     # an interrupted run starts again
    shutil.rmtree(partial, ignore_errors=True)
    with zipfile.ZipFile(source) as archive:
        convert(archive, partial)
    dataset.mkdir(parents=True, exist_ok=True)
    for subject in partial.iterdir():
        shutil.rmtree(dataset / subject.name, ignore_errors=True)   # an older conversion of this subject
        subject.rename(dataset / subject.name)
    partial.rmdir()
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", nargs="?", default=cal.DATASET_DIR, help="output folder (default: data/dataset)")
    parser.add_argument("--zip", help="the zip of the repository, if you downloaded it yourself")
    arguments = parser.parse_args()
    if not ensure(arguments.dataset, arguments.zip):
        print(f"{arguments.dataset} already holds the donors. To convert again, delete it first.")
