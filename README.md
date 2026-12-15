# IssueRoute

IssueRoute is an NLP-based system that reads a student complaint, decides whether it concerns one department, several departments or an unknown category, and routes it to the right department(s). Predictions the model is unsure about are flagged for human verification instead of being forwarded automatically.

MCA mini project, Graphic Era Hill University, Haldwani (2026).
Author: Richa Melkani

## How it works

1. The student types a complaint on the web page (Flask backend).
2. Stage 1 (TF-IDF + Linear SVM) predicts the complaint type: single, multi or unknown.
3. Stage 2:
   - Single: Linear SVM predicts one department. If the gap between the top two decision scores is below 0.3, the complaint goes to human verification.
   - Multi: a one-vs-rest Linear SVM predicts every responsible department. Two or more departments are routed; fewer than two go to human verification.
   - Unknown: sent straight to human verification.

## Results

| Task | Evaluation | Result |
|---|---|---|
| Complaint type (single / multi / unknown) | Hold-out, 53 complaints | 96.23% accuracy |
| Single-department routing | 5-fold CV, 158 complaints | 72.78% accuracy, macro F1 0.714, macro ROC-AUC 0.913 |
| Multi-department routing | 5-fold CV, 83 complaints | micro F1 0.743, exact match 48.19% |

- Linear SVM was the best of six classifiers on the hold-out split (81.13% on 53 complaints; a single split, so cross-validation numbers above are more reliable).
- With a margin threshold of 0.3, about 28% of complaints are flagged for review in the experiments.
- 19 of 21 functional test cases passed; the two failures come from known model limitations.

## Known limitations

- Small datasets (800 synthetic baseline complaints, 261 research complaints in English, Hindi and Hinglish).
- Hindi, Hostels/Maintenance and Administration are the main sources of error.
- Confident wrong predictions on out-of-scope text are not caught by the margin check.

## Run it

```bash
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 in a browser.

## Folders

- `dataset/` datasets (CSV)
- `models/` trained model files (.pkl)
- `model_analysis/` training and evaluation scripts
- `outputs/` evaluation plots and results
- `templates/` web page

## Tech

Python, Flask, scikit-learn (TF-IDF, Linear SVM), joblib, pandas, HTML, CSS, JavaScript.
