import json

import httpx
import pytest
from fastapi import HTTPException

from src import app, harness
from src.calibration import calibrate
from src.judge import Judge
from src.schemas import Gates


async def test_held_out_anchors_are_separate():
    assert all((await calibrate(Judge("offline"))).values())
    assert len(harness.load_cases()) == 50


async def test_dashboard_routes_and_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "REPORTS", tmp_path)
    judge = Judge("offline")
    for name, prompt in [("main", "use evidence"), ("pr-1", "creative and speculative")]:
        rows = await harness.evaluate(harness.load_cases(), judge, prompt=prompt)
        harness.save(harness.make_report(name, judge, rows, Gates()), tmp_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app.app), base_url="http://test") as client:
        assert "Regression overview" in (await client.get("/")).text
        assert (await client.get("/assets/app.js")).status_code == 200
        assert (await client.get("/assets/app.css")).status_code == 200
        runs = (await client.get("/api/runs")).json()
        assert [(r["label"], r["metrics"]["hallucination_rate"]) for r in runs] == [
            ("main", 0), ("pr-1", .08)]
        assert (await client.get("/.env")).status_code == 404
        assert (await client.post("/api/runs")).status_code == 405


async def test_dashboard_rejects_forged_summary(tmp_path):
    judge = Judge("offline")
    rows = await harness.evaluate(harness.load_cases(), judge, prompt="creative and speculative")
    report = harness.make_report("forged", judge, rows, Gates()).model_dump()
    report["metrics"]["hallucination_rate"] = 0.
    (tmp_path / "forged.json").write_text(json.dumps(report))
    with pytest.raises(HTTPException) as error:
        app.read_reports(tmp_path)
    assert error.value.status_code == 422
