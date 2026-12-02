# DeepHolter software demonstration

This directory includes a compact synthetic Stage 1 patient fixture and an
independent Stage 2 reporting fixture. All values are invented.

## Stage 1 model forward pass

Install the dependencies from the [repository setup guide](../README.md#setup).
From the repository root, run:

```bash
python demo/stage1_demo.py --device cpu --output-dir demo-cpu-run
# Optional: run the same demonstration with a compatible NVIDIA GPU.
python demo/stage1_demo.py --device cuda --output-dir demo-cuda-run
```

Choose a new output directory each time. The script expands
[stage1_patient.json](stage1_patient.json) into one synthetic hour of
12-lead waveform arrays, 1,656 simulated features per segment, a recording-time
workbook and a patient metadata workbook under `input/`. The data loader
packs the segments into 360 candidate bags. The released Stage 1 model selects
six bags and runs a forward pass with seeded, randomly initialized weights.
A single synthetic hour is sufficient for this software check; it does not
meet the study's recording-duration criteria. This demo does not train a
model or simulate an end-to-end clinical workflow.

### Expected output

The command prints JSON and writes the same record to `result.json`. The
record has patient ID `DEMO001`, 360 candidate bags, six selected bags, a
waveform input of shape `[1, 360, 24, 2000, 12]`, an untrained output in
`[0, 1]` and the elapsed time. See
[the recorded CPU example](stage1_expected.json). The scalar in this file is
for checking that the forward pass works. Exact values can vary by software
or hardware, and the scalar has no clinical interpretation.

### Measured running time

On a Windows x64 workstation-class laptop (build 22635, Ryzen 7 4800H,
16 GB RAM), three CPU runs took **13.0 to 13.8 seconds** from launch to
exit (median 13.7 seconds; four PyTorch CPU threads). One run on the same machine with an
RTX 2060 (6 GB, driver 566.03) took **11.2 seconds** for the script's timed
portion. The in-script timer covers synthetic data creation, data loading,
model initialization and inference, starting after imports. The CPU
launch-to-exit measurement also includes imports. These figures cover the
synthetic Stage 1 exercise and exclude installation and Stage 2 API calls.

## Stage 2 reporting notebook

Use an absolute path to this directory's `stage2/` folder in the
[notebook](../DeepHolter/Stage2/deepseek.ipynb). The provided input is
[patients.csv](stage2/patients.csv) and the matching UTF-8 prompt is
[DEMO001.md](stage2/prompts/DEMO001.md). From the repository root:

```bash
jupyter notebook DeepHolter/Stage2/deepseek.ipynb
```

In the report-generation cell, replace the data path, prompt directory and
report path placeholders with the equivalents below. Set `DEEPSEEK_API_KEY`
in the local environment before launching Jupyter, and keep credentials out of
the notebook.

```python
from pathlib import Path

demo_root = Path(r"/absolute/path/to/DeepHolter/demo/stage2")
pred_excel = pd.read_csv(demo_root / "patients.csv")
use_excel = pred_excel[pred_excel["type"] == "external_valid"]
in_context_learning_path = str(demo_root / "prompts")
save_path = str(demo_root / "reports")
os.makedirs(save_path, exist_ok=True)
client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"],
                base_url="https://api.deepseek.com")
```

Keep the report-generation loop and run all cells. The notebook writes
`reports/DEMO001.md` containing the generated text. Its prompt requests that
the supplied low-risk class be preserved and asks for a self-reported
confidence value. Text and runtime depend on the API. The local check
exercised the notebook's CSV/Markdown input and output using an offline
substitute for the API; live report quality and response time were not
measured. The provided prompt is a prepared fixture and can be used
independently of the Stage 1 synthetic demonstration.
