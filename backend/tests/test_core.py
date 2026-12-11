from app import ml
from app.models import db

ref = ml.synthetic_loans()
cur = ml.synthetic_loans(seed=7, drift=True)
features = [c for c in ref if c != ml.TARGET]

def test_training_and_inference():
    model, metrics = ml.train(ref)
    assert metrics["roc_auc"] > 0.7
    assert set(model.predict(cur[features].head(20))) <= {0, 1}

def test_drift_detected_only_when_present():
    same = ml.synthetic_loans(seed=99)
    assert not any(r["drifted"] for r in ml.detect_drift(ref, same, features))
    found = {r["feature"] for r in ml.detect_drift(ref, cur, features) if r["drifted"]}
    assert {"income", "credit_score", "employment"} <= found and "age" not in found

def test_evidently_runs():
    assert ml.evidently_report(ref[features], cur[features])["metrics"]

def test_schema_has_all_tables():
    assert len(db.metadata.tables) == 11
