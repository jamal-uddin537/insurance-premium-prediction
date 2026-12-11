# Dataset card — SYNTHETIC DEMONSTRATION DATA

## Decision and source review (2026-12-11)

No suitably licensed observed dataset covering all seven requested inputs and the requested premium labels was verified in the sources reviewed. This is a bounded search finding, not a claim that no such dataset exists anywhere.

| Candidate | Source and verified status | Decision |
|---|---|---|
| CampusX course reference | https://github.com/campusx-official/insurance-premium-prediction-fastapi — GitHub API reported no declared license; revision `0de966516d2b6e3a5d31a728f17af03355bc9422` | Referenced for the requested project concept; no source code, dataset or model copied. Public visibility is not redistribution permission. |
| Medical Cost Personal Datasets, Miri Choi | https://www.kaggle.com/mirichoi0218/insurance — publisher page lists **Database: Open Database, Contents: Database Contents**. Fields: age, sex, BMI, children, smoker, region, charges. | Not used: lacks separate height/weight, income, occupation and city; charges are billed medical costs, not observed Low/Medium/High premium categories. No claim that it is CC0. |

The implementation follows the user's expressly permitted synthetic-data fallback. It does **not** use invented height, income or occupation values to disguise an incomplete observed dataset.

## Actual dataset used

- Source: original generator `premium/data.py`, included with this project.
- Kind: entirely synthetic demonstration data, not real policyholders or actuarial observations.
- Seed: 42; 6,000 generated rows plus 30 intentionally repeated rows for a duplicate-cleaning exercise.
- Redistribution: this original synthetic CSV is dedicated under CC0 1.0; see `DATA_LICENSE.md`.
- Reproduction: `python -m premium.data`. The SHA-256 fingerprint is recorded in `artifacts/metadata.json` and `reports/split_indices.json`.
- No names, identifiers, contact details, credentials or individual records were collected from anyone.

## Variables and units

Age is years, weight kilograms, height meters, income `income_lpa` is INR lakh per annum (one lakh = 100,000 INR), smoker is Boolean, city is an Indian city label, and occupation is one of seven demo categories. No currency conversion is performed. Cities and occupations are sampled independently; their relationships to age and income are intentionally not claimed as realistic.

## Invented target mechanism

For generation only, calculate `bmi = weight / height**2` and:

```text
score = 0.035*(age-35) + 0.10*(bmi-25) + 1.7*smoker
      + 0.18*log(1+income_lpa) + 0.2*is_demo_tier_1
      + 0.25*is_business_owner + 0.10*is_freelancer
      + Gaussian noise (mean 0, standard deviation 0.75)
Low: score < 0.8
Medium: 0.8 <= score < 2.0
High: score >= 2.0
```

All coefficients, cutoffs, demographic distributions and occupational effects are **invented pedagogical assumptions**. The score is never a training feature. These labels do not correspond to currency amounts, premium quotes, claims probabilities or actual insurer decisions. Noise represents unobserved variation for the exercise, not measured actuarial uncertainty.

Two percent of each of weight, income and city are deliberately set missing after labels are generated. Thirty rows are duplicated. These are controlled quality exercises, not discovered flaws in a real source. Duplicates are removed before splitting; missing numeric values are imputed inside each training fold. IQR outliers are reported, not automatically discarded.

## Validity and privacy

Reported model scores reflect how well algorithms approximate this invented process. They provide no evidence of generalization to actual applicants. A new, lawfully collected and licensed dataset plus domain validation would be needed for that purpose. Do not send real personal data to this educational API. Requests are processed in memory; the project does not persist applicant data or deliberately log request bodies.
