# Synthetic input for the DeepHolter reporting notebook

Every value in this example is invented for software demonstration.

## Target case DEMO001

- Age: 62 years
- Sex: female
- Supplied Stage 1 risk classification: low
- Simulated recording-hour attribution: 18:00, mean absolute SHAP 5.0e-13
- Illustrative features, in descending mean absolute SHAP: RR interval 830 ms (signed SHAP -5.0e-13); PR interval 160 ms (signed SHAP 2.0e-13); QT interval 390 ms (signed SHAP -1.0e-13).
- This abbreviated example contains three illustrative features and one recording hour.

## Supplied reference cases

| Case | Age | Sex | Supplied risk | Highest-ranked feature (signed SHAP) | Illustrative recording-hour attribution |
|---|---:|---|---|---|---|
| REF001 | 60 | female | low | RR (-4.5e-13) | 18:00 (4.0e-13) |
| REF002 | 64 | male | low | PR (1.8e-13) | 19:00 (3.0e-13) |
| REF003 | 67 | female | high | QT (2.0e-13) | 18:00 (3.5e-13) |

Summarize the supplied information. Keep the supplied low-risk classification,
and describe any confidence value as self-reported by the language model.
