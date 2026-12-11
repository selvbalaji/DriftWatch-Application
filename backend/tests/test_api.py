import io
from app import create_app, ml
from app.models import db

def test_full_workflow(tmp_path):
    app = create_app(f"sqlite:///{tmp_path}/t.db")
    with app.app_context():
        db.create_all()
    c = app.test_client()
    def user(email):
        t = c.post("/api/auth/register", json={"email": email, "password": "password123"}).json["token"]
        return {"Authorization": f"Bearer {t}"}
    h = user("a@x.com")
    ref, cur = [c.post("/api/datasets", data={"demo": k}, headers=h).json["id"] for k in ("reference", "current")]
    m = c.post("/api/models", json={"name": "Loan", "dataset_id": ref}, headers=h).json["id"]
    base = f"/api/models/{m}"
    one = ml.synthetic_loans(60).drop(columns="approved")
    assert "probability" in c.post(base + "/predict", json=one.to_dict("records")[0], headers=h).json
    batch = c.post(base + "/predict", headers=h, data={"file": (io.BytesIO(one.to_csv(index=False).encode()), "b.csv")})
    assert batch.status_code == 200 and b"probability" in batch.data
    assert len(c.get(base + "/predictions", headers=h).json) == 61
    run = c.post(base + "/monitor", json={"reference_id": ref, "current_id": cur}, headers=h).json
    assert run["drift_share"] == 0.8 and "f1" in run["performance"]
    alerts = c.get("/api/alerts", headers=h).json
    assert len(alerts) == 2
    assert c.post(f"/api/alerts/{alerts[0]['id']}/resolve", headers=h).json["resolved"]
    job = c.post(base + "/retrain", json={"dataset_id": cur}, headers=h).json
    assert c.post(f"{base}/activate/{job['new_version_id']}", headers=h).status_code == 200
    for fmt in ("pdf", "csv", "html"):
        assert c.get(f"/api/runs/{run['id']}/report.{fmt}", headers=h).status_code == 200
    assert c.get("/api/dashboard", headers=h).json["open_alerts"] == 1
    assert c.get(base + "/predictions", headers=user("b@x.com")).status_code == 404
    assert c.delete(base, headers=h).status_code == 200
    assert c.post("/api/logout", headers=h).status_code == 200
    assert c.get("/api/dashboard", headers=h).status_code == 401
