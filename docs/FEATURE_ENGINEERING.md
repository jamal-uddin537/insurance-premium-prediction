# Shared feature engineering

`FeatureEngineer` is the first step of the serialized scikit-learn pipeline. FastAPI passes raw validated input directly to it. There is no separate implementation of feature rules in the API.

| Feature | Rule | Teaching rationale and limitation |
|---|---|---|
| BMI | kg / meters squared; retain full precision | Demonstrates combining measurements. It is not a clinical assessment or a validated insurance risk score. |
| Age group | 18–29, 30–44, 45–59, 60–80 | Fixed illustrative bins create a categorical feature. Cutoffs were chosen before evaluation and are not insurance rules. Raw age is also retained. |
| Lifestyle risk | Four combinations of smoker yes/no and BMI below/at least 30; unknown when either component is unavailable | Demonstrates an interaction. The name is retained for the course requirement; labels describe inputs rather than declaring a person healthy/unhealthy. |
| City tier | Six named cities in demo tier 1, four in demo tier 2, everything else unknown/other | An explicitly illustrative geographic grouping, not an official Indian classification. No automatic claim that an unfamiliar city is tier 3. |
| Annual income | Raw `income_lpa`, then median imputation and standard scaling | Income is a socioeconomic proxy. Included for the course schema, not a justification for real pricing. |
| Occupation | Strip whitespace, lowercase and one-hot encode | A nominal category, never an ordinal ranking. The API accepts seven documented categories. |

Demo tier 1: Mumbai, Delhi, Bengaluru, Chennai, Kolkata, Hyderabad. Demo tier 2: Pune, Jaipur, Lucknow, Indore. Case and surrounding/internal whitespace are normalized; Bangalore maps to Bengaluru and New Delhi to Delhi. Unseen cities use `other_or_unknown`.

Numeric inputs entering preprocessing are age, BMI and income. Numeric medians and StandardScaler means/standard deviations are fitted on training data **inside each CV fold**. Categorical data includes smoker, age group, lifestyle risk, city tier and occupation. OneHotEncoder learns categories inside each fold and ignores previously unseen categories at inference. Missing raw city and occupation have explicit unknown handling. Input height and weight contribute through BMI rather than being separately duplicated as model features.

The full sequence is `FeatureEngineer → ColumnTransformer → classifier`. Raw labels and the generator's internal score never enter this sequence. Fixed rules do not learn statistics from the test set.

Application validation limits are age 18–80, weight 30–200 kg, height 1.3–2.1 m, income 0–150 LPA, strict Boolean smoker, nonblank city and one of the occupation options. These are demonstration input limits, not medical or financial recommendations. Accepted inputs can still be outside the effective training distribution; range validation cannot establish reliable predictions.
