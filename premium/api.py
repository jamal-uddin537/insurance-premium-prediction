"""FastAPI service loading the complete trusted local preprocessing pipeline."""
from contextlib import asynccontextmanager
import hashlib
import json
import logging
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
import joblib
import numpy as np
import pandas as pd

from premium.data import ROOT
from premium.schemas import Applicant, Health, ModelInfo, Prediction

logger = logging.getLogger(__name__)


def create_app(artifact_dir: Path | None = None):
    folder = artifact_dir or Path(os.environ.get("MODEL_DIR", ROOT / "artifacts"))

    @asynccontextmanager
    async def lifespan(app):
        app.state.pipeline = None
        app.state.metadata = None
        try:
            metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
            model_path = folder / "pipeline.joblib"
            actual_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
            if actual_hash != metadata["pipeline_sha256"]:
                raise ValueError("Model checksum mismatch")
            ModelInfo.model_validate(metadata)
            # Joblib can execute code. Load only artifacts built by this project.
            pipeline = joblib.load(model_path)
            if set(pipeline.classes_) != {"Low", "Medium", "High"}:
                raise ValueError("Unexpected model classes")
            app.state.pipeline, app.state.metadata = pipeline, metadata
        except Exception:
            logger.exception("Model startup failed; prediction endpoints remain unavailable")
        yield

    app = FastAPI(title="Insurance Premium Category API", version="1.0.0-demo", lifespan=lifespan,
                  description="Educational classifier trained on synthetic demonstration data. Not for real insurance pricing or eligibility decisions.")

    def require_model():
        if app.state.pipeline is None:
            raise HTTPException(503, "Model unavailable. Train the model and check its artifact files.")
        return app.state.pipeline, app.state.metadata

    @app.get("/")
    def welcome() -> dict[str, str]:
        return {"message": "Insurance Premium Category API", "docs": "/docs",
                "dataset_kind": "synthetic_demonstration"}

    @app.get("/health", response_model=Health, responses={503: {"model": Health}})
    def health(response: Response):
        loaded = app.state.pipeline is not None
        response.status_code = 200 if loaded else 503
        return {"status": "healthy" if loaded else "unavailable", "model_loaded": loaded,
                "model_version": app.state.metadata["model_version"] if loaded else None}

    @app.get("/model-info", response_model=ModelInfo, responses={503: {"description": "Model unavailable"}})
    def model_info():
        _, metadata = require_model()
        return metadata

    @app.post("/predict", response_model=Prediction,
              responses={503: {"description": "Model unavailable"}, 500: {"description": "Prediction failure"}})
    def predict(applicant: Applicant):
        pipeline, metadata = require_model()
        try:
            # Raw inputs go into the very same pipeline used during training.
            frame = pd.DataFrame([applicant.model_dump()])
            values = pipeline.predict_proba(frame)[0]
            if not np.isfinite(values).all() or not np.isclose(values.sum(), 1):
                raise ValueError("Invalid model probabilities")
            return {"predicted_category": str(pipeline.classes_[int(np.argmax(values))]),
                    "probabilities": dict(zip(pipeline.classes_, values.tolist())),
                    "model_version": metadata["model_version"],
                    "dataset_kind": "synthetic_demonstration", "warning": metadata["limitation"]}
        except Exception as error:
            # Do not log applicant input or return internal exception details.
            logger.error("Prediction failed (%s)", type(error).__name__)
            raise HTTPException(500, "Prediction failed. Check the local model installation.") from error

    return app


app = create_app()
