# CairoGo: From Data to Decision

**Course:** Machine Learning Project — Fall 2026 (FCAI, Cairo University)  
**Repository Visibility:** Private (Team Members Only)  
**Team Leader:** Mohammed Yasser (`@Mohammeddddd5`)  
**Assigned Data Pack:** `CairoGo_pack_v15` (0365 % 25 = 15)

---

## Project Overview
CairoGo is a two-stage machine learning and decision optimization pipeline built to reduce ride-hailing request failures (`request_failed = 1`) across Cairo:
1. **Failure Risk Prediction & Ranking (Part 1):** Audit historical trip logs, resolve schema/unit shifts and missingness patterns, train chronologically validated classifiers using strictly request-time features, and rank incoming requests by predicted failure probability (`p_fail`).
2. **Constrained Intervention Policy (Part 2):** Assign operational interventions (`NO_ACTION`, `CONTACT_CUSTOMER`, `REASSIGN_DRIVER`, `OFFER_INCENTIVE`) to maximize simulated incremental benefit while respecting a **15% batch intervention capacity** and a **3 EGP/request average budget**.
3. **Service & Manager Dashboard (Part 3):** Expose predictions and policy decisions via a containerized FastAPI service (`GET /health`, `POST /predict`, `POST /decide`) and an interactive manager dashboard.

---

## Final Model & Policy Summary

**Task 3b model choice:** `HistGradientBoostingClassifier` (`hgb`), frozen from the chronological Task 3 validation comparison. It has the highest conventional-model Recall@15 (0.6804), with AUC 0.9575, Brier 0.0586, and normalized cost 0.1713. The scaled MLP's Recall@15 is 0.6206, so `nn_decision` is `do_not_deploy`.

The final HGB pipeline has been refit on all 26,530 labelled trips and exported to `models/model.joblib` with the contract-pinned Python 3.13 / scikit-learn 1.8.0 environment. `predict.py` writes one `p_fail` per holdout request to `holdout_predictions.csv`; `self_reported_holdout_recall` (0.6804) is the validation Recall@15 estimate, not hidden holdout performance. Holdout labels are not used for model selection or tuning.

The predictor applies the known `est_fare` unit change from 2026-08-26 and uses the derived driver, customer, and zone lookups in `models/predictor_lookups.json`. Run it from the repository root with `python predict.py --input <requests.csv> --output <predictions.csv>`.

---

## Team Roster & Task Division
Every team member contributes directly to the core machine learning and decision tasks in Parts 1–2:

| Role | Name & GitHub | University ID | Assigned Tasks & Responsibilities |
| :--- | :--- | :--- | :--- |
| **Leader (Option 1)** | Mohammed Yasser | 20230365 | **Part 1:** Task 1 (Data Audit: join loss, unit shift, leakage, confounding), Task 2 (Missingness analysis), shared chronological train/val split, Task 3 (`MLPClassifier` scaled/unscaled + early stopping), Task 8 (`predict.py` reproducible predictor), and final merge/validation of `results.json`, `team_analysis.ipynb`, and `T_<leaderID>.zip`. |
| **Member 2 (Option 2)** | Mohammed Nabil | 20231219 | **Part 1:** Task 3 (`Logistic Regression` baseline).<br>**Part 2:** Complete Decision Layer (`build_history.py`, `policy.py` optimization, `decisions.csv`, 3 baseline comparisons, segment-informed policy test, validation calibration, uncertainty intervals, and zone-type misses). |
| **Member 3 (Option 3)** | Abdellatif | 20230598 | **Part 1:** Task 3 (`KNN` scaled/unscaled), Task 5 (`Local-k` research benchmark across 5+ forward-in-time resamples, zone-type $k_i$ analysis, and 3 misclassified trip explanations), and Task 6 (Recent period shift diagnosis & repair). |
| **Member 4 (Option 4)** | Abdullah | 20231104 | **Part 1:** Task 3 (`HistGradientBoostingClassifier` / GB Tree), Task 3b (`holdout_predictions.csv` & validation recall estimate), and Task 7 (Reviews NLP: `Naive Bayes` & `Linear SVM` with 5+ disagreement explanations). |
| **Member 5 (Option 5)** | Abdullah El-Sharaawy | 20230522 | **Part 1:** Task 4 (`K-means` customer clustering, silhouette/stability diagnostics, `segments.csv`, and cluster profiles).<br>**Part 3:** FastAPI endpoints (`service/`), Docker image build/verification, and manager dashboard (`dashboard/summary.json` & `dashboard.png`). |

---

## Repository & Submission Structure
```text
├── README.md                  # Project overview, repo link, final model/policy, member tasks
├── team.csv                   # 5 student IDs 
├── results.json               # All validated audit, model, NLP, segment & decision metrics
├── team_analysis.ipynb        # Master reproducible analysis notebook (Tasks 1–7 & Part 2)
├── predict.py                 # Standalone CLI predictor (loads saved model & applies repairs)
├── policy.py                  # Standalone CLI decision optimizer
├── DECISION_RULES.json        # Unchanged simulation cost/effectiveness parameters
├── customer_history.csv       # Generated via build_history.py
├── holdout_predictions.csv    # Predicted p_fail for holdout_inputs.csv
├── segments.csv               # Customer cluster assignments (customer_id, cluster)
├── decisions.csv              # Final action assignments for holdout requests
├── CairoGo_pack_v15/          # Data folder
├── models/                    # model.joblib and derived lookup config required by predict.py
├── service/
│   ├── app.py
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── test_request.py
│   └── README_SERVICE.md
└── dashboard/
    ├── app.py
    ├── summary.json
    └── dashboard.png
