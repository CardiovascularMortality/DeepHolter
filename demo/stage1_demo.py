"""Exercise the released dataset loader and Stage 1 inference on a synthetic case."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

DEMO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO_DIR.parent / "DeepHolter" / "Stage1"))
from MyDataset_BC import MyDataset
from model import Model_All

BAGS = 360
FEATURES = 1656
LEADS = 12
SAMPLES = 2000
SAMPLE_RATE_HZ = 200
HOURS = 24


def write_inputs(folder, case):
    patient_id = case["patient_id"]
    waveforms = folder / "waveforms"
    features = folder / "features"
    times = folder / "times"
    for path in (waveforms / patient_id, features, times):
        path.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(case["seed"])
    t = np.arange(SAMPLES, dtype=np.float32) / SAMPLE_RATE_HZ
    frequency = case["waveform_frequency_hz"]
    phase = np.arange(LEADS, dtype=np.float32)[:, None] * 0.15
    waveform = np.sin(2 * np.pi * frequency * t + phase).astype(np.float32)
    names = [f"{patient_id}_{i}.npy" for i in range(BAGS)]
    for i, name in enumerate(names):
        np.save(waveforms / patient_id / name, waveform * np.float32(1 + i / 1000))

    values = rng.uniform(-0.2, 0.2, size=(BAGS, FEATURES)).round(5)
    columns = [f"demo_feature_{i:04d}" for i in range(FEATURES)]
    pd.DataFrame(values, columns=columns).to_csv(features / f"{patient_id}.csv", index=False)
    recording_times = pd.date_range(case["recording_start"], periods=BAGS, freq="10s")
    pd.DataFrame({"Hour": recording_times}).to_excel(times / f"{patient_id}_timeinfo.xlsx", index=False)
    metadata = pd.DataFrame([{
        "ID": patient_id,
        "Group": case["outcome_label"],
        "Hospital": case["hospital"],
        "Age": case["age_years"],
        "Sex": case["sex_category"],
    }])
    metadata_path = folder / "patients.xlsx"
    metadata.to_excel(metadata_path, index=False)
    return waveforms, features, times, names, metadata_path


def load_demo(folder, case):
    waveforms, features, times, filenames, metadata_path = write_inputs(folder, case)
    metadata = pd.read_excel(metadata_path)
    # One complete synthetic hour gives one valid segment in every candidate bag.
    hour = pd.Timestamp(case["recording_start"]).hour
    hour_encoding = [(1 if i == hour else 0) for i in range(HOURS)]
    bags = [[[name] for name in filenames]]
    positions = [[[hour_encoding] for _ in filenames]]
    # Age/dummy values illustrate the postprocessed input shape; no cohort is fitted.
    sex = case["sex_category"]
    demographics = pd.DataFrame([{
        "ID": case["patient_id"], "Age": 0.5, "Sex_0": int(sex == 0), "Sex_1": int(sex == 1),
    }])
    dataset = MyDataset(
        waveforms, metadata[["ID", "Group"]], bags, positions, demographics,
        features, times, bag_mask=[[1] * BAGS],
    )
    return dataset[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for generated inputs and result.json.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Install a compatible PyTorch/CUDA build or use --device cpu.")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    case = json.loads((DEMO_DIR / "stage1_patient.json").read_text(encoding="utf-8"))

    if args.device == "cpu":
        torch.set_num_threads(4)
    torch.manual_seed(case["seed"])
    device = torch.device(args.device)
    started = time.perf_counter()
    tensors = load_demo(args.output_dir / "input", case)
    inputs = [tensor.unsqueeze(0).to(device) for tensor in tensors[:-1]]
    if tuple(inputs[0].shape) != (1, BAGS, HOURS, SAMPLES, LEADS):
        raise RuntimeError(f"Unexpected waveform tensor shape: {tuple(inputs[0].shape)}")
    model = Model_All().to(device).eval()
    with torch.inference_mode():
        score = model(*inputs, bc_only=True).item()

    if not math.isfinite(score) or not 0 <= score <= 1:
        raise RuntimeError(f"Expected a finite model output in [0, 1], got {score!r}")
    report = {
        "patient_id": case["patient_id"],
        "device": args.device,
        "candidate_bags": BAGS,
        "selected_bags": model.elector.num_selected,
        "waveform_input_shape": list(inputs[0].shape),
        "untrained_model_output": score,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    output = json.dumps(report, indent=2) + "\n"
    (args.output_dir / "result.json").write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
