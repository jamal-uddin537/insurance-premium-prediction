"""Verify saved results and exercise a running local API."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import httpx
from premium.data import ROOT

original = json.loads((ROOT / 'artifacts/metadata.json').read_text())
repeat = json.loads((ROOT / 'work/reproduction/artifacts/metadata.json').read_text())
assert original['test_metrics'] == repeat['test_metrics']
pd.testing.assert_frame_equal(pd.read_csv(ROOT / 'reports/model_comparison.csv'), pd.read_csv(ROOT / 'work/reproduction/reports/model_comparison.csv'))
example = json.loads((ROOT / 'reports/example_prediction.json').read_text())['request']
a = joblib.load(ROOT / 'artifacts/pipeline.joblib')
b = joblib.load(ROOT / 'work/reproduction/artifacts/pipeline.joblib')
np.testing.assert_array_equal(a.predict_proba(pd.DataFrame([example])), b.predict_proba(pd.DataFrame([example])))
results = {}
with httpx.Client(base_url='http://127.0.0.1:8001', timeout=20) as client:
    for route in ['/', '/health', '/model-info', '/docs', '/openapi.json']:
        response = client.get(route)
        assert response.status_code == 200
        results[route] = response.status_code
    response = client.post('/predict', json=example)
    assert response.status_code == 200
    assert response.json()['predicted_category'] == 'Low'
    results['POST /predict valid'] = response.status_code
    actual = response.json()
    for name, payload in [('invalid', {**example, 'age': -1}), ('missing', {})]:
        response = client.post('/predict', json=payload)
        assert response.status_code == 422
        results['POST /predict ' + name] = response.status_code
report = {'reproduction': 'CV comparison, held-out metrics and example probabilities exactly matched', 'http_checks': results, 'actual_prediction': actual}
(ROOT / 'reports/verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2))
