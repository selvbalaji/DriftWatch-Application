from datetime import datetime, timezone
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()
C, I, S, F, J, B = db.Column, db.Integer, db.String, db.Float, db.JSON, db.Boolean

def fk(target, null=False):
    return C(I, db.ForeignKey(target, ondelete="CASCADE"), nullable=null, index=True)

class Base(db.Model):
    __abstract__ = True
    id = C(I, primary_key=True)
    created_at = C(db.DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

class User(Base):
    __tablename__ = "users"
    email = C(S(255), unique=True, nullable=False)
    password_hash = C(S(255), nullable=False)
    settings = C(J, default=dict)

class MLModel(Base):
    __tablename__ = "ml_models"
    user_id = fk("users.id")
    name = C(S(120), nullable=False)
    task = C(S(20), nullable=False)
    target = C(S(80), nullable=False)
    active_version_id = C(I)

class ModelVersion(Base):
    __tablename__ = "model_versions"
    model_id = fk("ml_models.id")
    version = C(I, nullable=False)
    artifact = C(db.LargeBinary, nullable=False)  # survives free-host disk resets
    features = C(J, nullable=False)
    metrics = C(J)
    __table_args__ = (db.UniqueConstraint("model_id", "version"),)

class Dataset(Base):
    __tablename__ = "datasets"
    user_id = fk("users.id")
    name = C(S(160), nullable=False)
    kind = C(S(20), nullable=False)
    rows = C(I)
    content = C(db.Text, nullable=False)

class Prediction(Base):
    __tablename__ = "predictions"
    version_id = fk("model_versions.id")
    inputs = C(J)
    output = C(J)

class MonitoringRun(Base):
    __tablename__ = "monitoring_runs"
    version_id = fk("model_versions.id")
    reference_id = fk("datasets.id")
    current_id = fk("datasets.id")
    drift_share = C(F)

class DriftResult(Base):
    __tablename__ = "drift_results"
    run_id = fk("monitoring_runs.id")
    feature = C(S(80))
    test = C(S(40))
    p_value = C(F)
    psi = C(F)
    drifted = C(B)

class PerformanceMetric(Base):
    __tablename__ = "performance_metrics"
    run_id = fk("monitoring_runs.id")
    name = C(S(40))
    value = C(F)

class Alert(Base):
    __tablename__ = "alerts"
    run_id = fk("monitoring_runs.id")
    severity = C(S(20))
    message = C(S(500))
    resolved = C(B, default=False)

class RetrainingJob(Base):
    __tablename__ = "retraining_jobs"
    model_id = fk("ml_models.id")
    dataset_id = fk("datasets.id")
    new_version_id = fk("model_versions.id", null=True)
    status = C(S(20))
    comparison = C(J)

class ActivityLog(Base):
    __tablename__ = "activity_logs"
    user_id = fk("users.id")
    action = C(S(255))
