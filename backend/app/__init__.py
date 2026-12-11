import os
from flask import Flask
from flask_cors import CORS
from flask_migrate import Migrate
from sqlalchemy import event
from .models import db

def create_app(url=None):
    app = Flask(__name__)
    real = url or os.getenv("DATABASE_URL")
    url = (real or "sqlite:///dev.db").replace("postgresql://", "postgresql+psycopg://", 1)
    secret = os.getenv("SECRET_KEY")
    if url.startswith("postgresql") and not secret:
        raise RuntimeError("Set SECRET_KEY")
    app.config.update(SQLALCHEMY_DATABASE_URI=url, MAX_CONTENT_LENGTH=5 * 1024 * 1024,
                      SECRET_KEY=secret or "local-development-only-secret-key-123",
                      SQLALCHEMY_ENGINE_OPTIONS={"pool_pre_ping": True})
    db.init_app(app)
    Migrate(app, db)
    CORS(app, origins=os.getenv("CORS_ORIGINS", "http://localhost:5173").split(","))
    from .api import api
    app.register_blueprint(api, url_prefix="/api")
    if url.startswith("sqlite"):
        with app.app_context():
            event.listen(db.engine, "connect", lambda c, _: c.execute("PRAGMA foreign_keys=ON"))
    return app
