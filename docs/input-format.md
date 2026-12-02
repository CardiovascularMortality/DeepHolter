# Run DeepHolter with prepared input data

The released entry points start with prepared waveforms, ECG features, recording times and prompts. Align all Stage 1 files to the same per-patient segment order. The manuscript describes upstream ECG feature extraction. The repository does not include the upstream extraction tool.

## Stage 1 training and evaluation

| Input | Naming and format |
|---|---|
| Patient spreadsheet | XLSX with `ID`, `Group`, `Hospital`, `Age` and `Sex`. Store IDs as text and avoid underscores because the loader splits segment filenames on underscores. |
| Outcomes and cohorts | `Group` is 0 or 1 for the two-year cardiovascular-death endpoint. `Hospital` 0 denotes the development/internal cohort and nonzero values denote external cohorts. Provide both outcome classes in each evaluated cohort for AUROC and enough internal cases of each class for a nonempty internal test set. |
| Sex and age | Use consistent category codes, with the two expected sex categories represented in the metadata. The released entry point one-hot encodes sex and fits age imputation and scaling on training patients. |
| Segment waveforms | Within the appropriate outcome-specific waveform directory, name each file `<ID>/<ID>_<i>.npy`. `i` is the zero-based segment row. Use finite numeric arrays of shape `(12, 2000)` for 12 leads and 2,000 samples (10 s at 200 Hz). The loader transposes the stored array for the temporal selector. |
| ECG features | One `<ID>.csv` per patient, with exactly 1,656 numeric feature columns and no extra index column. Use identical feature names and definitions across all patients. Row `i` corresponds to waveform `<ID>_<i>.npy`. The fitted feature means require an observed training value for each column. |
| Acquisition times | One `<ID>_timeinfo.xlsx` per patient with an `Hour` column containing a parseable timestamp for each segment. Row `i` corresponds to the same waveform and feature row. Use recording order and retain dates and hours. |

Set the six waveform, feature and time directory paths and the patient workbook path in [Stage 1 main.py](../DeepHolter/Stage1/main.py). The non-CVD and CVD paths correspond to the label in `Group`. Each group of 60 candidate bags must contain at least one valid candidate. Verify this property on your data before running the current selector. The released entry point uses CUDA and one configured patient allocation. From the repository root:

```bash
cd DeepHolter/Stage1
python main.py
```

Look under `pth/<expname>/` for checkpoints and the training log. The entry point logs loss, accuracy, precision, recall, F1, AUROC and confusion counts. Applying a trained model to new unlabeled data requires a checkpoint, matching preprocessing parameters and an inference entry point.

**Waveform layout to confirm before scientific reuse:** The synthetic demo exercises the current code with a `(12, 2000)` stored waveform and a `(2000, 12)` tensor after the loader transpose. In [model_BC.py](../DeepHolter/Stage1/model_BC.py), the signal branch uses `contiguous().view(-1, 12, 2000)`, which reshapes the values without exchanging the sample and lead axes. Confirm the input layout and the implementation used for the study checkpoints before scientific inference.

## Stage 2 reports from prepared inputs

Supply a CSV with `ID` and `type` columns. Use `external_valid` in `type` for rows to process, unique patient IDs and one UTF-8 `<ID>.md` prompt per selected row. Include the supplied Stage 1 classification and attributions and three previously retrieved reference cases in each prompt. Choose a separate output folder. Follow the [notebook instructions](../demo/README.md#stage-2-reporting-notebook). The notebook writes one Markdown report per selected row. Retrieval, attribution computation and prompt assembly precede this entry point.
