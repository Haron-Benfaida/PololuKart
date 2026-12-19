"""Rebuild ground_truth/ from its sources. Not needed to run the experiment: ground_truth/ is in git.

    python build_ground_truth.py

Writes ground_truth/<subject>/<motion>_<n>.csv (one ~5 s rep of one held motion per file,
label = file name), ground_truth/manifest.csv and ground_truth/LICENSE_MyoArmbandDataset.txt.

Sources (in ../../ee149project, next to PoluluKart):
- 37 MyoArmbandDataset subjects from the local clone (commit 4de3efe, GPL-3.0), converted with the
  ee149 converter unchanged: rest, wrist_flexion, wrist_extension, fist and hand_open. The 4 motions
  that ee149project/data/dataset already holds are checked byte for byte against it.
- ben and tomas (self-collected), copied from ee149project/data/dataset.
"""
import csv
import filecmp
import io
import shutil
import zipfile

import numpy as np

from common import (EE149_DATASET, GT_DIR, GT_LICENSE, GT_MANIFEST, MOTIONS, MYOARMBAND_CLONE,
                    SELF_COLLECTED, ground_truth_npz, import_ee149)

cal, conv = import_ee149()


def clone_as_zip(clone):
    """The clone's classe_*.dat files in a zip laid out like the GitHub archive the converter reads."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
        for part in ("EvaluationDataset", "PreTrainingDataset"):
            for path in sorted((clone / part).rglob("classe_*.dat")):
                archive.write(path, f"MyoArmbandDataset-{conv.COMMIT}/{path.relative_to(clone).as_posix()}")
    buffer.seek(0)
    return zipfile.ZipFile(buffer)


def check_against_ee149(converted_dir):
    """Every file the ee149 dataset holds for a MyoArmband subject must be identical here."""
    checked, missing, different = 0, [], []
    for subject_dir in sorted(EE149_DATASET.iterdir()):
        if not subject_dir.is_dir() or subject_dir.name in SELF_COLLECTED:
            continue
        for path in sorted(subject_dir.glob("*.csv")):
            ours = converted_dir / subject_dir.name / path.name
            if not ours.exists():
                missing.append(str(ours))
            elif not filecmp.cmp(path, ours, shallow=False):
                different.append(path.name)
            checked += 1
    return checked, missing, different


def main():
    for source in (MYOARMBAND_CLONE, EE149_DATASET):
        if not source.is_dir():
            raise SystemExit(f"Missing source {source}: ground_truth/ can only be rebuilt with ee149project next to PoluluKart")
    if GT_DIR.exists():
        shutil.rmtree(GT_DIR)
    GT_DIR.mkdir(parents=True)

    print(f"Converting {MYOARMBAND_CLONE}")
    conv.convert(clone_as_zip(MYOARMBAND_CLONE), GT_DIR)

    checked, missing, different = check_against_ee149(GT_DIR)
    print(f"Check against {EE149_DATASET}: {checked} files compared, {len(missing)} missing, {len(different)} different")
    if missing or different:
        raise SystemExit(f"Converted data does not match the ee149 dataset: {missing[:5]} {different[:5]}")

    for subject in SELF_COLLECTED:
        shutil.copytree(EE149_DATASET / subject, GT_DIR / subject)
    shutil.copyfile(MYOARMBAND_CLONE / "LICENSE", GT_LICENSE)

    rows = []
    for subject_dir in sorted(p for p in GT_DIR.iterdir() if p.is_dir()):
        subject = subject_dir.name
        recordings = cal.load_recordings(subject_dir)          # file-name order, the same as ee149
        group = "self" if subject in SELF_COLLECTED else subject.split("_")[0]
        for motion in MOTIONS:
            lengths = [len(r) for r in recordings[motion]] or [0]
            rows.append({"subject": subject, "group": group, "motion": motion, "reps": len(recordings[motion]),
                         "frames_min": min(lengths), "frames_median": int(np.median(lengths)),
                         "frames_max": max(lengths)})
    with open(GT_MANIFEST, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {sum(r['reps'] for r in rows)} recordings of {len(rows) // len(MOTIONS)} subjects to {GT_DIR}")
    ground_truth_npz()


if __name__ == "__main__":
    main()
