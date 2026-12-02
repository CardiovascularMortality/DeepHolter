# DeepHolter: Cardiovascular Mortality Prediction from 12-Lead 24-Hour Holter ECGs

[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/framework-PyTorch-red)](https://pytorch.org/)

DeepHolter is a two-stage multimodal framework for predicting **two-year cardiovascular mortality** from 12-lead, 24-hour Holter electrocardiograms (ECGs) and generating individualized explanatory reports. The study included **7,102 patients** from five medical centers, comprising a retrospective development and internal-test cohort (Center A) and an independent prospective external cohort (Centers B–E), with **59,925,744 ten-second ECG segments**.

**Stage 1** produces a patient-level cardiovascular mortality risk score from raw ECG signals, automatically extracted ECG features and patient demographics. **Stage 2** retrieves reference cases and uses a large language model (LLM) to present the Stage 1 risk classification and feature attributions in a structured report. The LLM provides **self-reported confidence** in the assigned risk classification; this is not a calibrated probability and does **not** alter the Stage 1 risk score or classification threshold.

## Repository structure

Paths below are relative to the **repository root**, which contains a second directory named `DeepHolter`:

```text
DeepHolter/                         # repository root
├── README.md
├── requirements.txt                # Linux study Conda package export
├── requirements-linux.txt          # Direct versions from the Linux environment
├── requirements-runtime.txt        # Direct dependencies for the Windows demo
├── demo/                           # Synthetic Stage 1 and Stage 2 examples
├── docs/                           # Instructions for prepared user data
└── DeepHolter/
    ├── Stage1/
    │   ├── main.py                 # Stage 1 training/evaluation entry point
    │   ├── model.py                # Multi-bag aggregation and model wrapper
    │   ├── model_BC.py             # Signal/feature encoding and fusion
    │   ├── ECGElector.py           # Temporal bag scoring and selection
    │   ├── MyDataset_BC.py         # Input dataset and feature imputation
    │   ├── SignalEmbedding.py
    │   ├── Featurelayer.py
    │   └── TransformerEncoderlayer.py
    └── Stage2/
        └── deepseek.ipynb           # LLM report-generation notebook
```

Direct links: [Stage 1 entry point](DeepHolter/Stage1/main.py) · [Stage 1 model](DeepHolter/Stage1/model.py) · [Temporal selector](DeepHolter/Stage1/ECGElector.py) · [Stage 2 notebook](DeepHolter/Stage2/deepseek.ipynb).

## Setup

### Linux environment used for the pre-upload simulation

The pre-upload simulation checked that the code could run with simulated
inputs in the following Linux environment. API credentials are not included
in the repository and must be configured separately for a live Stage 2 call.

| Component | Version or hardware |
|---|---|
| Operating system | Ubuntu 20.04.6 LTS, x86_64 |
| Python | 3.10.14 |
| PyTorch / torchvision | 2.9.1 / 0.24.1+cu128 |
| PyTorch CUDA build | 12.8 |
| NVIDIA driver | 570.133.07 |
| GPU | Tesla V100-PCIE, 32 GB per GPU |
| NumPy / pandas | 2.2.6 / 2.2.2 |
| scikit-learn / openpyxl | 1.5.1 / 3.1.5 |
| tensorboard / tqdm / joblib | 2.18.0 / 4.66.6 / 1.4.2 |
| info-nce-pytorch | 0.1.4 |
| Jupyter / Notebook / OpenAI client | 1.1.1 / 7.2.2 / 2.14.0 |

The reported CUDA 12.8 is the CUDA version of the installed PyTorch build.
The system's `nvcc` toolkit version was not available in the supplied
environment record. The original Linux Conda package export is retained in
[requirements.txt](requirements.txt); it contains both Conda and pip records
and is not a pip requirements file.

### Installation

For Linux x86_64 with a compatible NVIDIA driver, start from the repository
root and create a new Conda environment. These commands reproduce the
recorded direct package versions; installation from a clean environment has
not yet been measured.

```bash
git clone https://github.com/CardiovascularMortality/DeepHolter.git
cd DeepHolter
conda create -n deepholter python=3.10.14 pip -y
conda activate deepholter

python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-linux.txt

python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA build:', torch.version.cuda, 'CUDA available:', torch.cuda.is_available())"
```

[requirements-linux.txt](requirements-linux.txt) records the direct versions
listed above. A compatible CUDA-capable GPU is required by the released Stage 1
training entry point. The paper reports training on two Tesla V100 GPUs and
inference profiling on one 32 GB Tesla V100. For Stage 2, configure a DeepSeek
API credential locally.

## Demo

For the Stage 1 synthetic forward pass, from the repository root run:

```bash
python demo/stage1_demo.py --device cuda --output-dir demo-run
```

Choose a new output directory for each run. The command uses an invented
patient specification, generates synthetic waveform arrays and features,
then runs the released Stage 1 model with randomly initialized weights. It
writes the generated files under `demo-run/input/` and an output record to
`demo-run/result.json`. The expected JSON includes patient ID `DEMO001`,
360 candidate bags, six selected bags, waveform input shape
`[1, 360, 24, 2000, 12]`, an untrained model output in `[0, 1]` and elapsed
seconds. The exact scalar may vary across environments and is not a clinical
prediction.

The [demo guide](demo/README.md) contains detailed Stage 1 instructions,
an example output and a separate Stage 2 example. Stage 2 reads a patient CSV
and preassembled per-patient prompts and writes one Markdown report per
selected patient. The output text depends on the API response; the supplied
risk classification is passed to the prompt.

## Run on your own data

Stage 1 requires a patient workbook with `ID`, `Group`, `Hospital`, `Age`
and `Sex` columns, 12-lead segment arrays, a 1,656-column ECG-feature CSV
and a recording-time workbook per patient. Align the waveform, feature and
time rows for each 10-second segment. Configure the patient workbook and six
outcome-specific waveform, feature and time paths in
[main.py](DeepHolter/Stage1/main.py), then run:

```bash
cd DeepHolter/Stage1
python main.py
```

The script trains and evaluates with labeled inputs. It saves checkpoints and
logs under `pth/<expname>/`. The [input format guide](docs/input-format.md)
details file naming, shapes, cohort labels, configuration and the Stage 2
CSV and prompt inputs. Before scientific inference with released code or
checkpoints, verify the waveform axis layout described in that guide against
the original training implementation.


## Input data and temporal bag selection

Stage 1 uses 12-lead Holter voltage data sampled at **200 Hz**, **1,656 ECG features** per 10-second segment (12 leads × 23 measurements × 6 statistics), and patient age and sex. Recordings are partitioned into consecutive, non-overlapping 10-second segments, with acquisition-hour information retained.

For each patient, the released preprocessing constructs temporal bags as follows:

1. Group the segments by recording hour, considering up to the first 24 hourly groups. Each complete hour contains **360 ten-second segment positions**.
2. Form **360 candidate temporal bags** by collecting segments at the *same within-hour position* across the retained hours. Each candidate bag contains at most one segment per hour, or **up to 24 segments**. Shorter bags are padded and masked.
3. Divide the **360 candidate bags** into **six consecutive groups of 60 bags**, corresponding to the six non-overlapping **10-minute intervals within an hour**.
4. Score candidate bags with the learnable selection module and select **the highest-scoring candidate in each group**, masking invalid bags and segments during scoring. When each group has at least one valid candidate, this yields **six representative bags per patient**, with up to **144 valid ten-second segments** in total.

**The model selects one bag per 10-minute interval, not six bags per interval.** Each selected bag gathers observations from corresponding positions across the retained hours; it is not a single continuous 10-minute recording. The implementation is in [`ECGElector.py`](DeepHolter/Stage1/ECGElector.py), with data organization in [`main.py`](DeepHolter/Stage1/main.py). **Implementation limitation:** the released selector does not explicitly handle a group with no valid candidate; inputs should be checked for at least one valid candidate in each of the six groups.

### Stage 1: cardiovascular mortality prediction

The Stage 1 network includes a **1D ResNet-50 signal encoder**, a **12-layer Transformer feature encoder** (four attention heads per layer), sinusoidal temporal positional encoding based on acquisition hour, and a **six-layer cross-attention fusion Transformer** (eight heads per layer). Gated attention combines the six selected bag representations; a two-layer Transformer and prediction head produce the patient-level risk score.

**Entry point:** [`DeepHolter/Stage1/main.py`](DeepHolter/Stage1/main.py). After preparing the study-specific input files and updating the path placeholders in that script, the command from the repository root is:

```bash
cd DeepHolter/Stage1
python main.py
```

The script expects a patient metadata spreadsheet and separate locations for ECG segment arrays (`.npy`), per-patient ECG-feature tables (`.csv`) and recording-time tables (`*_timeinfo.xlsx`), with distinct paths for the outcome groups. In `main.py`, configure `file_paths`, `chara_paths`, `timeinfo_paths`, `cvd_file_paths`, `cvd_chara_paths`, `cvd_timeinfo_paths` and the placeholder spreadsheet path in `pd.read_excel(".xlsx")`. The code uses CUDA as written and saves model checkpoints/logs during training.

The publication reports three patient-level training/test partitions; **the released entry point contains one configured split and does not automatically reproduce all three evaluations**. The original study data, split definitions and checkpoints are needed for numerical reproduction of the published results. The repository also does not supply the upstream preprocessing and feature-extraction scripts needed to produce the expected `.npy` segment files and 1,656-feature `.csv` tables from raw Holter recordings.

### Stage 2: reference-case retrieval and LLM reporting

Stage 2 uses patient representations learned by Stage 1 to identify the **three training-set reference cases with the highest cosine similarity** to each target patient. The reporting prompt includes the target patient and reference cases, their Stage 1 risk classifications, demographics, selected ECG measurements and GradientSHAP-based feature and time-of-day attributions. The LLM is instructed to preserve the target patient's Stage 1 risk classification and explain the supplied evidence.

The LLM's reported confidence (0–100%) is a **self-reported assessment of the supplied information**, not a value computed from retrieval cosine similarity, not a Stage 1 probability, and not a calibrated measure of correctness. Reference retrieval supports the context supplied to the LLM; it does not modify the Stage 1 prediction.

**Available report-generation notebook:** [`DeepHolter/Stage2/deepseek.ipynb`](DeepHolter/Stage2/deepseek.ipynb). Open it from the repository root using Jupyter:

```bash
jupyter notebook DeepHolter/Stage2/deepseek.ipynb
```

Before running the notebook, configure its input CSV, the directory of **preassembled per-patient prompt files**, the report output directory and the DeepSeek API credentials. The notebook uses the `openai` client with the DeepSeek API endpoint and requests `model="deepseek-chat"`; the exact backend model version depends on the API service configuration. The manuscript identifies the DeepSeek-V3 model used in the study; the released API call does not pin that exact model snapshot.

**Scope of the released notebook:** it implements LLM report generation from prepared inputs; it does **not** itself construct the retrieval index, generate Stage 1 predictions or assemble the complete patient/reference-case prompt files. These upstream inputs must be prepared separately. The study evaluated three independently generated reports per patient (753 reports for 251 external-cohort patients); the notebook processes each patient once per execution and does not automate the three-repeat evaluation. 

## Data and code availability

The source files listed above are publicly accessible in this repository. The clinical data supporting the study are not redistributed here; requests for access should be directed to the corresponding author and remain subject to institutional approval and patient-confidentiality requirements.

The released code exposes key Stage 1 components and the Stage 2 report-generation notebook, but **does not constitute a turnkey reproduction package**: study-specific data paths must be configured and the original data, split definitions, trained model parameters, raw-data preprocessing/feature-extraction pipeline and Stage 2 retrieval/prompt-preparation inputs are not provided. This distinction should be considered when comparing available source code with the manuscript's *Code availability* statement.

This software is licensed under the [MIT License](LICENSE).
