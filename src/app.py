"""Read-only evaluation explorer. Only validated report data reaches the UI."""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from .harness import REPORTS, ROOT, aggregate, breaches, load_cases
from .schemas import Report

WEB = ROOT / "web"
app = FastAPI(title="Harbor evaluation explorer", docs_url=None, redoc_url=None)
app.mount("/assets", StaticFiles(directory=WEB), name="assets")


def read_reports(folder: Path):
    expected = load_cases()
    reports = []
    for path in sorted(folder.glob("*.json")):
        try:
            run = Report.model_validate_json(path.read_text(encoding="utf8"))
            if [r.case for r in run.results] != expected:
                raise ValueError("Different benchmark")
            if (
                aggregate(run.results) != run.metrics
                or breaches(run.metrics, run.gates) != run.breaches
            ):
                raise ValueError("Report summary does not match its rows")
        except (ValidationError, ValueError, OSError) as e:
            raise HTTPException(
                422, "Report does not match the benchmark or metrics."
            ) from e
        reports.append(run.model_copy(update={"label": path.stem}))
    return reports


@app.get("/api/runs", response_model=list[Report])
def list_runs():
    return read_reports(REPORTS)


@app.get("/", response_class=HTMLResponse)
def index():
    return (WEB / "index.html").read_text(encoding="utf8")
