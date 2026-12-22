import os, sys, uuid
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi.testclient import TestClient
import backend.app.main as m
c = TestClient(m.app)

def test_calc():
    assert m.calc("2^10+3") == 1027

def test_evaluate_flags_bad_citation():
    assert m.evaluate("Cats are small [3].", [{"text": "cats are small"}])["citations_ok"] is False

def test_auth_upload_metrics():
    t = c.post("/api/register", json={"email": f"{uuid.uuid4().hex}@t.io", "password": "secret1"}).json()["token"]
    assert c.post("/api/upload", files={"file": ("a.txt", b"Cats are small animals. " * 30)}, headers={"Authorization": t}).status_code == 200
    assert "aetherai_requests_total" in c.get("/metrics").text
