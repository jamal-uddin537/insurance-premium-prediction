# Executed verification record

Verified on 2026-12-11 with Python 3.13.11 and requirements-lock.txt.

- `python -m pytest -q`: **48 passed, 1 warning in 3.74s**, exit code 0.
- Warning: Starlette TestClient deprecated its httpx integration and suggested httpx2. Current pinned integration still passed; no warnings were hidden.
- `python scripts/build_notebook.py`: **7 code cells executed**, exit code 0. Windows emitted a ZeroMQ event-loop fallback warning and a local kernel TCP warning. No notebook cell errors occurred.
- Second seeded `python -m premium.train --output work/reproduction`: exit code 0. CV comparison, held-out metrics and example probabilities matched exactly (checked by assertions).
- `python -m scripts.verify_local`: exit code 0. Actual HTTP checks and prediction response are stored in verification.json.

Tests cover every API route, valid/invalid/missing/extra inputs, unknown cities, unavailable/corrupt artifacts, internal prediction failures, API-versus-model consistency, serialization, deterministic generation, feature boundaries, no label use, disjoint split, training-only imputation and recomputed evaluation metrics.

Swagger HTML and OpenAPI were checked through HTTP; interactive browser clicking was not part of this verification. No real-world predictive validity or production readiness was tested.
