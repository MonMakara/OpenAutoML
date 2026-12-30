# Project Requirements

## Target Users

Beginners, students, data analysts, and developers who want to explore tabular datasets and train, compare, export, and use supervised ML models without writing boilerplate training code.

---

## Guided End-to-End User Workflow (Target v1.0)

1. Upload CSV or Excel (`.xlsx`) dataset
2. Preview dataset rows and columns
3. Understand dataset (types, missing values, duplicates, descriptive stats)
4. Select prediction target explicitly
5. Configure preprocessing (with sensible defaults and visibility)
6. Configure experiment (classification or regression, evaluation metric, candidate models)
7. Train candidate models with visible progress and cancellation support
8. Evaluate held-out performance with beginner-friendly explanations
9. Compare candidate models side-by-side and inspect the selected best model
10. Export the complete preprocessing + estimator pipeline
11. Run single or batch predictions using the trained model

---

## Non-Functional Requirements

- **Local-first usability:** Must run smoothly on a standard Linux/Ubuntu laptop without paid cloud services.
- **Security by design:** Treat all uploaded datasets as untrusted input; never deserialize untrusted models.
- **ML reliability:** Prevent data leakage; keep test data strictly held out; show honest metrics and baseline comparisons.
- **Accessibility:** Clean, uncluttered UI adhering to WCAG 2.2 AA basics.
- **Maintainability:** Modular monolith with strict boundaries, automated CI checks, and accurate documentation.
