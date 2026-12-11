# Sawab (صواب) — AI Arabic Spelling Tutor

**Arabthon Hackathon · 2026 · Recognized among the top projects**

Sawab is an educational system that detects and corrects common Arabic spelling errors, then explains the rule behind each mistake. The goal is to turn automatic correction into a learning experience for Arabic learners.

## How it works

```
User sentence
   │
   ▼
Error-type classifier (fine-tuned CAMeLBERT)
   │   predicts: hamza / ta_ha / none
   ▼
Confidence < 0.70 ?  ──►  rule-based fallback label
   │
   ├── hamza  ──► Hamza correction module
   ├── ta_ha  ──► Taa marbuta (ة) / Ha (ه) correction module
   └── none   ──► sentence is kept as is
   │
   ▼
Educational explanation (rule + what changed + before/after)
```

- **Classifier:** [`CAMeL-Lab/bert-base-arabic-camelbert-msa`](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-msa) fine-tuned for 3-class sequence classification with Hugging Face `Trainer`, using a class-weighted cross-entropy loss to handle class imbalance.
- **Hybrid design:** low-confidence predictions fall back to rule-based heuristics.
- **Correction modules:** candidate detection and correction for hamza errors and for ة / ه confusion.
- **Explanation module:** uses `difflib` to list the exact changes and returns a short Arabic explanation of the spelling rule.

## Example

```
INPUT:  ذهبت الى المدرسه اليوم
OUTPUT: ذهبت الى المدرسة اليوم
EXPLANATION: التاء المربوطة (ة) تأتي غالبًا في نهاية الاسم المؤنث، وتُنطق (ه) عند الوقف و(ت) عند الوصل.
```

## Dataset

`sawab_dataset.csv` — 100 Arabic sentences labelled `hamza` (40), `ta_ha` (40) and `none` (20). Split 69 / 16 / 15 for train / validation / test, stratified.

## Results (prototype)

On the 15-sentence test set:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| hamza | 0.86 | 1.00 | 0.92 |
| ta_ha | 0.71 | 0.83 | 0.77 |
| none | 0.00 | 0.00 | 0.00 |

Overall accuracy: 0.73. The test set is very small, so these numbers are indicative only. The model handles hamza errors well but does not yet recognize correct sentences (`none`), which the rule-based layer partly compensates for.

## Future work

- Add more error types (alif maqsura, diacritics)
- Expand the dataset to improve accuracy and the `none` class
- Build web and mobile interfaces

## Files

| File | Description |
|---|---|
| `sawab_project.ipynb` | Full notebook: training, correction modules, explanation module and pipeline demo |
| `sawab_dataset.csv` | Labelled dataset |
| `sawab_poster.pdf` | Hackathon poster |

## Run it

Open the notebook in Google Colab, upload `sawab_dataset.csv`, and run all cells. Requires `transformers`, `datasets`, `accelerate`, `evaluate` and `scikit-learn`.

## Team

Leen Ahmed Alsanad · Aryam Mohammed Alqahtani · Alaa Zaki Bayashot · Bayan Abdulsalam Almukhlfi · Shouq Mohammed
