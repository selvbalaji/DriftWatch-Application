import csv, io, time
from functools import wraps
import joblib, jwt, pandas as pd
from flask import Blueprint, abort, current_app, g, jsonify, request, send_file
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Table
from sklearn.model_selection import train_test_split
from werkzeug.exceptions import HTTPException
from werkzeug.security import check_password_hash, generate_password_hash
from . import ml
from .models import *

api = Blueprint("api", __name__)

@api.app_errorhandler(Exception)
def errors(e):
    if isinstance(e, HTTPException):
        return jsonify(error=e.description), e.code
    db.session.rollback()
    if isinstance(e, (ValueError, KeyError, TypeError)):
        return jsonify(error=f"Invalid input: {e}"), 400
    current_app.logger.exception(e)
    return jsonify(error="Server error"), 500

def auth(fn):
    @wraps(fn)
    def inner(*a, **k):
        try:
            t = jwt.decode(request.headers.get("Authorization", "")[7:],
                           current_app.config["SECRET_KEY"], algorithms=["HS256"])
        except jwt.PyJWTError:
            abort(401, "Please log in")
        g.user = db.session.get(User, int(t["sub"]))
        if not g.user or g.user.settings.get("tv", 0) != t["tv"]:
            abort(401, "Please log in")
        return fn(*a, **k)
    return inner

def row(o):
    return {c.name: getattr(o, c.name) for c in o.__table__.columns
            if c.name not in ("artifact", "content", "password_hash")}

def save(obj, action=None):
    db.session.add(obj)
    if action:
        db.session.add(ActivityLog(user_id=g.user.id, action=action))
    db.session.commit()
    return obj

def token(u):
    return jsonify(token=jwt.encode({"sub": str(u.id), "tv": u.settings.get("tv", 0),
                   "exp": int(time.time()) + 86400}, current_app.config["SECRET_KEY"], "HS256"),
                   email=u.email)

@api.get("/health")
def health():
    return {"status": "ok"}

@api.post("/auth/<mode>")
def login(mode):
    d = request.get_json()
    email, pw = d["email"].strip().lower(), d["password"]
    u = User.query.filter_by(email=email).first()
    if mode == "register":
        if u or "@" not in email or len(pw) < 8:
            abort(400, "Use a new valid email and a password of 8+ characters")
        u = save(User(email=email, password_hash=generate_password_hash(pw), settings={}))
    elif mode != "login" or not u or not check_password_hash(u.password_hash, pw):
        abort(401, "Wrong email or password")
    return token(u)

@api.post("/logout")
@auth
def logout():
    g.user.settings = {**g.user.settings, "tv": g.user.settings.get("tv", 0) + 1}
    db.session.commit()
    return {"ok": True}

@api.route("/settings", methods=["GET", "PUT"])
@auth
def settings():
    if request.method == "PUT":
        v = float(request.get_json()["alert_share"])
        if not 0 < v <= 1:
            abort(400, "alert_share must be between 0 and 1")
        g.user.settings = {**g.user.settings, "alert_share": v}
        db.session.commit()
    return {"email": g.user.email, "alert_share": g.user.settings.get("alert_share", 0.3)}

def own_model(i):
    return MLModel.query.filter_by(id=i, user_id=g.user.id).first_or_404()

def frame(i):
    d = Dataset.query.filter_by(id=i, user_id=g.user.id).first_or_404()
    return pd.read_csv(io.StringIO(d.content))

def active(m):
    v = db.session.get(ModelVersion, m.active_version_id)
    return v, joblib.load(io.BytesIO(v.artifact))  # only server-trained artifacts

def check(df, features, target=None):
    missing = [c for c in features + ([target] if target else []) if c not in df]
    if missing or df.empty:
        abort(400, f"Empty data or missing columns: {missing}")
    if df[features].isna().any().any():
        abort(400, "Feature columns contain missing values")
    if target and not set(df[target]) <= {0, 1}:
        abort(400, "Target must contain only 0 and 1")

def add_version(m, model, metrics):
    buf = io.BytesIO()
    joblib.dump(model, buf)
    n = ModelVersion.query.filter_by(model_id=m.id).count() + 1
    return save(ModelVersion(model_id=m.id, version=n, artifact=buf.getvalue(),
                features=list(model.feature_names_in_), metrics=metrics), f"Trained {m.name} v{n}")

@api.route("/datasets", methods=["GET", "POST"])
@auth
def datasets():
    if request.method == "GET":
        return [row(d) for d in Dataset.query.filter_by(user_id=g.user.id)]
    if request.form.get("demo"):
        drift = request.form["demo"] == "current"
        df = ml.synthetic_loans(seed=7 if drift else 42, drift=drift)
        name = f"SYNTHETIC loans ({request.form['demo']})"
    else:
        f = request.files["file"]
        df, name = pd.read_csv(f), f.filename
    if len(df) < 50 or len(df) > 50000:
        abort(400, "CSV needs 50 to 50,000 rows")
    return row(save(Dataset(user_id=g.user.id, name=name, rows=len(df), content=df.to_csv(index=False),
               kind=request.form.get("kind", "reference")), f"Uploaded {name}")), 201

@api.route("/models", methods=["GET", "POST"])
@auth
def models():
    if request.method == "GET":
        return [{**row(m), "versions": [row(v) for v in ModelVersion.query.filter_by(model_id=m.id)]}
                for m in MLModel.query.filter_by(user_id=g.user.id)]
    d = request.get_json()
    df, target = frame(d["dataset_id"]), d.get("target", ml.TARGET)
    check(df, [c for c in df if c != target], target)
    model, metrics = ml.train(df, target)
    m = save(MLModel(user_id=g.user.id, name=d["name"], task="classification", target=target))
    m.active_version_id = add_version(m, model, metrics).id
    db.session.commit()
    return row(m), 201

@api.delete("/models/<int:i>")
@auth
def delete_model(i):
    db.session.delete(own_model(i))
    save(ActivityLog(user_id=g.user.id, action=f"Deleted model {i}"))
    return {"ok": True}

@api.post("/models/<int:i>/activate/<int:vid>")
@auth
def activate(i, vid):
    m = own_model(i)
    m.active_version_id = ModelVersion.query.filter_by(id=vid, model_id=m.id).first_or_404().id
    save(m, f"Activated version {vid}")
    return row(m)

@api.post("/models/<int:i>/predict")
@auth
def predict(i):
    v, model = active(own_model(i))
    batch = "file" in request.files
    df = pd.read_csv(request.files["file"]) if batch else pd.DataFrame([request.get_json()])
    check(df, v.features)
    X = df[v.features]
    out = [{"prediction": int(p), "probability": float(q)}
           for p, q in zip(model.predict(X), model.predict_proba(X)[:, 1])]
    db.session.add_all(Prediction(version_id=v.id, inputs=a, output=b)
                       for a, b in zip(X.to_dict("records"), out))
    db.session.commit()
    if batch:
        data = X.join(pd.DataFrame(out, index=X.index)).to_csv(index=False).encode()
        return send_file(io.BytesIO(data), mimetype="text/csv", download_name="predictions.csv")
    return out[0]

@api.get("/models/<int:i>/predictions")
@auth
def history(i):
    q = Prediction.query.join(ModelVersion, Prediction.version_id == ModelVersion.id)
    return [row(p) for p in q.filter(ModelVersion.model_id == own_model(i).id)
            .order_by(Prediction.id.desc()).limit(100)]

def run_detail(r):
    return {**row(r), "drift": [row(x) for x in DriftResult.query.filter_by(run_id=r.id)],
            "performance": {x.name: x.value for x in PerformanceMetric.query.filter_by(run_id=r.id)}}

def own_runs():
    return (MonitoringRun.query.join(ModelVersion, MonitoringRun.version_id == ModelVersion.id)
            .join(MLModel, ModelVersion.model_id == MLModel.id).filter(MLModel.user_id == g.user.id))

@api.post("/models/<int:i>/monitor")
@auth
def monitor(i):
    m = own_model(i)
    v, model = active(m)
    d = request.get_json()
    ref, cur = frame(d["reference_id"]), frame(d["current_id"])
    check(ref, v.features)
    check(cur, v.features, m.target if m.target in cur else None)
    results = ml.detect_drift(ref, cur, v.features)
    share = sum(x["drifted"] for x in results) / len(results)
    run = save(MonitoringRun(version_id=v.id, reference_id=d["reference_id"],
               current_id=d["current_id"], drift_share=share), f"Monitored {m.name}")
    db.session.add_all(DriftResult(run_id=run.id, **x) for x in results)
    if share >= g.user.settings.get("alert_share", 0.3):
        db.session.add(Alert(run_id=run.id, severity="warning",
                       message=f"{m.name}: data drift in {share:.0%} of features"))
    if m.target in cur:  # performance needs ground-truth labels
        perf = ml.evaluate(model, cur, m.target)
        db.session.add_all(PerformanceMetric(run_id=run.id, name=k, value=x)
                           for k, x in perf.items() if x is not None)
        drop = (v.metrics["f1"] or 0) - perf["f1"]
        if drop > 0.05:
            db.session.add(Alert(run_id=run.id, severity="critical",
                           message=f"{m.name}: F1 fell by {drop:.3f}"))
    db.session.commit()
    return run_detail(run), 201

def own_alerts():
    ids = [r.id for r in own_runs()]
    return Alert.query.filter(Alert.run_id.in_(ids))

@api.get("/alerts")
@auth
def alerts():
    q = own_alerts()
    if "resolved" in request.args:
        q = q.filter(Alert.resolved == (request.args["resolved"] == "true"))
    return [row(a) for a in q.order_by(Alert.id.desc())]

@api.post("/alerts/<int:i>/resolve")
@auth
def resolve(i):
    a = own_alerts().filter(Alert.id == i).first_or_404()
    a.resolved = True
    save(a, f"Resolved alert {i}")
    return row(a)

@api.post("/models/<int:i>/retrain")
@auth
def retrain(i):
    m = own_model(i)
    v, old = active(m)
    did = request.get_json()["dataset_id"]
    df = frame(did)
    check(df, v.features, m.target)
    df = df[v.features + [m.target]]
    tr, te = train_test_split(df, test_size=0.25, stratify=df[m.target], random_state=1)
    new, _ = ml.train(tr, m.target)
    cmp = {"old": ml.evaluate(old, te, m.target), "new": ml.evaluate(new, te, m.target)}
    nv = add_version(m, new, cmp["new"])
    job = save(RetrainingJob(model_id=m.id, dataset_id=did, new_version_id=nv.id,
                             status="completed", comparison=cmp))
    return row(job), 201

@api.get("/dashboard")
@auth
def dashboard():
    runs = own_runs().order_by(MonitoringRun.id).all()
    return {"models": MLModel.query.filter_by(user_id=g.user.id).count(),
            "datasets": Dataset.query.filter_by(user_id=g.user.id).count(),
            "open_alerts": own_alerts().filter(Alert.resolved.is_(False)).count(),
            "runs": [run_detail(r) for r in runs[-20:]],
            "activity": [row(a) for a in ActivityLog.query.filter_by(user_id=g.user.id)
                         .order_by(ActivityLog.id.desc()).limit(10)]}

@api.get("/runs/<int:i>/report.<fmt>")
@auth
def report(i, fmt):
    r = run_detail(own_runs().filter(MonitoringRun.id == i).first_or_404())
    table = [["feature", "test", "p_value", "psi", "drifted"]] + [
        [x["feature"], x["test"], f"{x['p_value']:.3g}", f"{x['psi']:.3f}", x["drifted"]] for x in r["drift"]]
    perf = [[k, f"{v:.3f}"] for k, v in r["performance"].items()]
    buf = io.BytesIO()
    if fmt == "csv":
        s = io.StringIO()
        csv.writer(s).writerows(table + [[]] + perf)
        buf.write(s.getvalue().encode())
    elif fmt == "html":  # full Evidently AI report
        run = db.session.get(MonitoringRun, i)
        cols = db.session.get(ModelVersion, run.version_id).features
        from evidently import Report
        from evidently.presets import DataDriftPreset
        snap = Report([DataDriftPreset()]).run(current_data=frame(run.current_id)[cols],
                                              reference_data=frame(run.reference_id)[cols])
        buf.write(snap.get_html_str(as_iframe=False).encode())
    elif fmt == "pdf":
        st = getSampleStyleSheet()
        SimpleDocTemplate(buf).build([Paragraph(f"DriftWatch run {i}", st["Title"]), Table(table),
            Paragraph("Data drift does not by itself prove that performance fell.", st["Normal"]),
            Table(perf or [["No labels: performance not measured"]])])
    else:
        abort(404)
    buf.seek(0)
    return send_file(buf, as_attachment=True, download_name=f"run-{i}.{fmt}")
