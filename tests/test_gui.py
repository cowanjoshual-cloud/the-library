from fastapi.testclient import TestClient
from gui import app

client = TestClient(app)

def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "ok"
    assert d["panels"] >= 1

def test_panels_list():
    r = client.get("/api/panels")
    assert r.status_code == 200
    assert isinstance(r.json(), list)

def test_add_remove_panel():
    pid = "test_panel_xyz"
    r = client.post("/api/panels", json={"panel_id": pid, "name": "Test", "description": "d", "capabilities": ["t"]})
    assert r.status_code == 200 and r.json()["ok"]
    r = client.delete(f"/api/panels/{pid}")
    assert r.status_code == 200 and r.json()["ok"]

def test_entries():
    r = client.get("/api/entries")
    assert r.status_code == 200
    assert isinstance(r.json(), list)

def test_chat_stream(monkeypatch):
    import gui
    monkeypatch.setattr(gui.lib, "process_input",
                        lambda *args, **kwargs: {"final_answer": "4"})
    r = client.post("/api/chat", json={"input": "What is 2+2?"})
    assert r.status_code == 200
    assert "event: result" in r.text and "final_answer" in r.text
    assert "event: error" not in r.text
