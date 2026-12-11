# Model card: 1.0.0-demo

## Intended use

Local educational demonstration of reproducible classification and FastAPI serving. Not suitable for setting premiums, underwriting, eligibility, diagnosis or advice. All records and labels are synthetic; there is no population to which these results can be generalized.

## Model and evaluation

Logistic Regression was selected from four fixed configurations by five-fold training macro-F1 (0.6640). The full pipeline includes deterministic feature engineering, training-fitted median imputation, scaling and one-hot encoding. Deduplication preceded the stratified 80/20 split. The 1,200-row held-out test set yielded accuracy 0.6775, macro precision 0.6823, recall 0.6800 and F1 0.6811. Detailed parameters and versions are in artifacts/metadata.json. No post-test tuning was performed. The saved model remains fitted on the training partition, so the published evaluation corresponds to that artifact.

## Scope and failure modes

Low, Medium and High describe thresholds on an invented noisy score, not monetary premium bands. The schema is India-inspired (income in lakh INR and illustrative city groups), but records are not sampled from India or any real population. Accepted ranges do not guarantee adequate training support. Missing training inputs are handled, but the API requires all fields. New cities map to an explicit other/unknown group. Future distributions, adversarial inputs and real insurance outcomes are untested. Model probabilities are uncalibrated.

## Fairness

The synthetic generator assigns effects to age, smoking, BMI, income, city and occupation; these assumptions can encode stereotypes. Income, geography and occupation may proxy protected attributes. No causal relationship is established. Subgroup metrics include sample sizes for age band, smoking, illustrative city group and occupation, but only describe this invented test population. Gender, ethnicity, disability and other protected attributes are absent; their absence does not establish fairness. No claim of legal compliance, equal opportunity or demographic parity is made. Meaningful assessment requires relevant observed outcomes, domain expertise, affected-community input and appropriate governance.

## Privacy and operational limits

No real data is bundled. Send fictional inputs only. The code does not store requests or log applicant bodies; validation responses may echo invalid values and surrounding clients/infrastructure have their own behavior. There is no authentication or cloud deployment. Artifact checksum checks detect accidental mismatches, not attacks; joblib files must be trusted. Use the pinned environment because scikit-learn model portability across versions is not guaranteed.

## Next steps

Obtain permissioned representative observations and a well-defined target; predefine an evaluation protocol, assess leakage and shift, validate externally, calibrate probabilities, assess subgroup error with uncertainty, review proxy features and harms, and add appropriate security and monitoring only if moving beyond a local demonstration.
