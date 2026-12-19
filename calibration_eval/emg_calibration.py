"""Cross-user EMG calibration by covariance-matched donor data.

Implements emg_calibration_procedure.tex without its orientation step: per-motion
covariances, donor matching, transport of donor recordings onto the new user's
covariances. The channels of the new user and of the donors are used as recorded: there
is no correction for the rotation of the armband. NumPy only, no hardware access.

    python emg_calibration.py --user NAME

reads data/calibration/NAME and writes data/nn_input/NAME, in the folder of this file. On
the first run, convert_myoarmband.py downloads the donors into data/dataset. --calibration,
--dataset and --out override these folders.

Data format: one recording per CSV file, one row per frame, raw int8 EMG at 200 Hz.
Only the Channel_1..Channel_8 columns are read, so extra columns (Timestamp, movement,
rep) are ignored. A dataset is DIR/<user>/<motion>_<n>.csv. The network input is one
CSV file per motion (save_nn_input).
"""
import argparse
import json
from pathlib import Path

import numpy as np

SAMPLE_RATE_HZ = 200          # pyomyo emg_mode.RAW and the nRF52840 firmware: 2 samples per BLE notify, 200 Hz
RECORDING_SECONDS = 5
CALIBRATION_REPS = 2
HOLD_START_SECONDS = 0.3      # reps hold the contraction from the start, so this only drops the reaction time
SHRINKAGE = 0.05
NUM_DONORS = 3
SYNTHETIC_PER_MOTION = 100
GAIN_RANGE = (0.6, 1.67)      # wider than 0.8-1.25: best held-out accuracy on Ben in the sweep (README, Results)
COV_SIGMA = 0.15              # a 2-rep covariance is ~20% off the user's true one (emg_evaluation/COV_NOISE.md)
SEED = 0

NUM_CHANNELS = 8
HOLD_START_FRAMES = int(HOLD_START_SECONDS * SAMPLE_RATE_HZ)
MOTIONS = ("wrist_flexion", "wrist_extension", "fist", "rest", "hand_open")   # hand_open is the "reverse" class
CHANNEL_NAMES = [f"Channel_{i}" for i in range(1, NUM_CHANNELS + 1)]

DATA_DIR = Path(__file__).resolve().parent / "data"   # made on the first run, next to the scripts
DATASET_DIR = DATA_DIR / "dataset"                    # donors: <subject>/<motion>_<n>.csv
CALIBRATION_DIR = DATA_DIR / "calibration"            # <user>/<motion>_<n>.csv, as recorded
NN_INPUT_DIR = DATA_DIR / "nn_input"                  # <user>/<motion>.csv, for the network training


# ---------------------------------------------------------------- file format

def load_recording(path):
    """One CSV file -> (frames, 8) int8, from the Channel_1..8 columns only."""
    with open(path) as file:
        header = file.readline().strip().split(",")
    columns = [header.index(name) for name in CHANNEL_NAMES]
    return np.loadtxt(path, delimiter=",", skiprows=1, usecols=columns, ndmin=2).astype(np.int8)


def load_recordings(directory):
    """{motion: [recording, ...]} for one user, in file-name order. A motion with no files gets []."""
    directory = Path(directory)
    return {motion: [load_recording(path) for path in sorted(directory.glob(f"{motion}_*.csv"))]
            for motion in MOTIONS}


def load_dataset(directory):
    """{user: {motion: [recording, ...]}} for every user folder."""
    return {user_dir.name: load_recordings(user_dir)
            for user_dir in sorted(Path(directory).iterdir()) if user_dir.is_dir()}


def save_recordings(directory, recordings):
    """Write {motion: [recording, ...]} as <motion>_<nnn>.csv with a Channel_1..8 header."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for motion, motion_recordings in recordings.items():
        for index, recording in enumerate(motion_recordings):
            np.savetxt(directory / f"{motion}_{index:03d}.csv", recording, delimiter=",",
                       header=",".join(CHANNEL_NAMES), comments="", fmt="%d")


def save_nn_input(directory, sources):
    """Write {source: {motion: [recording, ...]}} as one <motion>.csv per motion, for the network.

    Columns: Channel_1..8, movement, rep (recording number in the file, from 1), sample (frame
    number in the recording, from 0), source ("cal" = recorded, "syn" = synthetic). The rows of
    one recording are consecutive.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for motion in MOTIONS:
        recordings = [(source, recording) for source, by_motion in sources.items() for recording in by_motion.get(motion, [])]
        if not recordings:
            continue
        with open(directory / f"{motion}.csv", "w") as file:
            file.write(",".join(CHANNEL_NAMES + ["movement", "rep", "sample", "source"]) + "\n")
            for rep, (source, recording) in enumerate(recordings, 1):
                row = ",".join(["%d"] * NUM_CHANNELS) + f",{motion},{rep},%d,{source}"
                np.savetxt(file, np.column_stack([recording, np.arange(len(recording))]), fmt=row)


def to_int8(recording):
    """Round and clip to the Myo's raw range."""
    return np.clip(np.round(recording), -128, 127).astype(np.int8)


# ---------------------------------------------------------------- 1. covariance

def hold_frames(recording):
    """Frames after HOLD_START_SECONDS, channel means removed."""
    hold = recording[HOLD_START_FRAMES:].astype(float)
    return hold - hold.mean(axis=0)


def shrunk_covariance(hold, shrinkage=SHRINKAGE):
    covariance = hold.T @ hold / len(hold)
    return (1 - shrinkage) * covariance + shrinkage * np.trace(covariance) / NUM_CHANNELS * np.eye(NUM_CHANNELS)


def motion_covariances(recordings, shrinkage=SHRINKAGE):
    """{motion: 8x8 covariance of the pooled hold frames} for each motion that has recordings.

    The donor distance uses the shrunk covariance. The transport uses shrinkage=0: it acts on raw
    donor frames, so only the unshrunk donor covariance makes the output covariance equal the target.
    """
    return {motion: shrunk_covariance(np.vstack([hold_frames(recording) for recording in motion_recordings]), shrinkage)
            for motion, motion_recordings in recordings.items() if motion_recordings}


# ---------------------------------------------------------------- 2. distance

def matrix_function(covariance, function):
    """Apply `function` to the eigenvalues of one symmetric matrix or of a stack."""
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    return (eigenvectors * function(eigenvalues)[..., None, :]) @ np.swapaxes(eigenvectors, -1, -2)


def matrix_power(covariance, exponent):
    return matrix_function(covariance, lambda eigenvalues: eigenvalues ** exponent)


def covariance_distance(target, candidate):
    """Log-Euclidean distance summed over the target's motions, after removing each user's overall gain."""
    def gain_normalized_logs(covariances):
        mean_trace = np.mean([np.trace(covariances[motion]) for motion in target])
        return [matrix_function(covariances[motion] / mean_trace, np.log) for motion in target]

    return float(sum(np.linalg.norm(a - b) ** 2
                     for a, b in zip(gain_normalized_logs(target), gain_normalized_logs(candidate))))


# ---------------------------------------------------------------- 3. donors

def select_donors(new_covariances, dataset_covariances):
    """(the NUM_DONORS nearest users, their weights, {user: distance}).

    Only users with every motion of the new user qualify. Weights are proportional to 1/distance.
    """
    distances = {user: covariance_distance(new_covariances, covariances)
                 for user, covariances in dataset_covariances.items() if set(new_covariances) <= set(covariances)}
    if not distances:
        raise ValueError(f"no dataset user has recordings of all of {sorted(new_covariances)}")
    nearest = sorted(distances, key=distances.get)[:NUM_DONORS]
    inverse = np.array([1 / distances[user] for user in nearest])
    return nearest, (inverse / inverse.sum()).tolist(), distances


def prepare_donors(dataset):
    """Recordings and per-motion covariances of every dataset user. Depends on the dataset only."""
    return {"recordings": dataset,
            "covariances": {user: motion_covariances(recordings) for user, recordings in dataset.items()},
            "raw_covariances": {user: motion_covariances(recordings, 0.0) for user, recordings in dataset.items()}}


# ---------------------------------------------------------------- 4. transport

def transport_map(source_covariance, target_covariance):
    """Symmetric A with A @ S @ A.T == T that moves the donor signal the least."""
    root, inverse_root = matrix_power(source_covariance, 0.5), matrix_power(source_covariance, -0.5)
    return inverse_root @ matrix_power(root @ target_covariance @ root, 0.5) @ inverse_root


def perturb(covariance, sigma, rng):
    """T^(1/2) expm(sigma W) T^(1/2), W random symmetric and trace-free: stays SPD and keeps det(T)."""
    a = rng.standard_normal((NUM_CHANNELS, NUM_CHANNELS))
    w = (a + a.T) / 2
    w -= np.trace(w) / NUM_CHANNELS * np.eye(NUM_CHANNELS)
    root = matrix_power(covariance, 0.5)
    return root @ matrix_function(sigma * w, np.exp) @ root


# ---------------------------------------------------------------- 5. generation

def generate(calibration, donors, rng, sigma=COV_SIGMA, gain_range=GAIN_RANGE):
    """Synthetic {motion: [recording, ...]} for every motion the new user calibrated, and a report.

    `calibration` is the new user's {motion: [recording, ...]} as recorded. `donors` is
    prepare_donors() output. Each synthetic recording gets its own random gain and its own
    perturbed target covariance.
    """
    users, weights, distances = select_donors(motion_covariances(calibration), donors["covariances"])

    synthetic = {}
    for motion, target in motion_covariances(calibration, 0.0).items():
        synthetic[motion] = []
        for _ in range(SYNTHETIC_PER_MOTION):
            user = users[rng.choice(len(users), p=weights)]
            source = donors["recordings"][user][motion]
            recording = source[rng.integers(len(source))]
            gain = np.exp(rng.uniform(*np.log(gain_range)))
            transport = transport_map(donors["raw_covariances"][user][motion], perturb(target, sigma, rng))
            synthetic[motion].append(to_int8(gain * (recording @ transport.T)))

    parameters = {name: globals()[name] for name in (
        "SAMPLE_RATE_HZ", "RECORDING_SECONDS", "CALIBRATION_REPS", "HOLD_START_SECONDS", "SHRINKAGE",
        "NUM_DONORS", "SYNTHETIC_PER_MOTION", "SEED")}
    parameters.update(COV_SIGMA=sigma, GAIN_RANGE=list(gain_range))
    report = {
        "donors": [{"user": user, "distance": distances[user], "weight": weight} for user, weight in zip(users, weights)],
        "all_distances": distances,
        "parameters": parameters,
        "counts": {motion: len(recordings) for motion, recordings in synthetic.items()},
    }
    return synthetic, report


def run(calibration_dir, dataset_dir, out_dir):
    """Load, generate, write the network input (recorded + synthetic) and calibration.json, print a summary."""
    calibration = load_recordings(calibration_dir)
    synthetic, report = generate(calibration, prepare_donors(load_dataset(dataset_dir)), np.random.default_rng(SEED))

    save_nn_input(out_dir, {"cal": calibration, "syn": synthetic})
    Path(out_dir, "calibration.json").write_text(json.dumps(report, indent=2))

    for donor in report["donors"]:
        print(f"Donor {donor['user']}: distance {donor['distance']:.3f}, weight {donor['weight']:.3f}")
    print(f"Wrote the network input to {out_dir}: per motion the recorded reps and {SYNTHETIC_PER_MOTION} synthetic recordings")
    return report


if __name__ == "__main__":
    import convert_myoarmband                            # it imports this file, so not at the top

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--user", help="reads data/calibration/USER, writes data/nn_input/USER")
    parser.add_argument("--calibration", help="override: the new user's calibration recordings")
    parser.add_argument("--dataset", default=DATASET_DIR, help="override: donor dataset, one folder per user")
    parser.add_argument("--out", help="override: output folder")
    arguments = parser.parse_args()
    if not (arguments.user or arguments.calibration and arguments.out):
        parser.error("give --user NAME, or --calibration and --out")
    convert_myoarmband.ensure(arguments.dataset)
    run(arguments.calibration or CALIBRATION_DIR / arguments.user, arguments.dataset,
        arguments.out or NN_INPUT_DIR / arguments.user)
