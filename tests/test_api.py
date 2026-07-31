"""
Integration tests — hits real FastAPI endpoints.
Run: pytest tests/test_api.py -v
"""
from fastapi.testclient import TestClient
from celestial_navigator.serving.api import app
client = TestClient(app)

def test_health_never_crashes():
    r = client.get("/health")
    assert r.status_code in (200, 503)

def test_every_response_has_trace_id():
    r = client.get("/health")
    assert "x-trace-id" in r.headers

def test_rejects_ra_above_360():
    r = client.post("/identify", json={
        "guide_ra": 999, "guide_dec": 0,
        "comp_ra": [1.0], "comp_dec": [1.0], "comp_mag": [3.0]
    })
    assert r.status_code == 422

def test_rejects_mismatched_arrays():
    r = client.post("/identify", json={
        "guide_ra": 83.0, "guide_dec": -5.0,
        "comp_ra": [1.0, 2.0], "comp_dec": [1.0], "comp_mag": [3.0, 4.0]
    })
    assert r.status_code == 422

def test_rejects_empty_companions():
    r = client.post("/identify", json={
        "guide_ra": 83.0, "guide_dec": -5.0,
        "comp_ra": [], "comp_dec": [], "comp_mag": []
    })
    assert r.status_code == 422

def test_rejects_magnitude_out_of_range():
    r = client.post("/identify", json={
        "guide_ra": 83.0, "guide_dec": -5.0,
        "comp_ra": [84.0], "comp_dec": [-5.5], "comp_mag": [999.0]
    })
    assert r.status_code == 422

def test_metrics_endpoint_exists():
    r = client.get("/metrics")
    assert r.status_code == 200

def test_shadow_does_not_crash():
    r = client.get("/shadow/compare")
    assert r.status_code == 200