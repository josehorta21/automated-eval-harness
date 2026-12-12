"""Package validated reports and the explorer as one file for offline review."""

import argparse
import json
from pathlib import Path

from .app import WEB, read_reports
from .harness import REPORTS


def export(folder: Path, target: Path):
    reports = [report.model_dump() for report in read_reports(folder)]
    if not reports:
        raise ValueError(
            "Generate reports or copy CI artifacts into the reports directory first"
        )
    payload = json.dumps(reports, separators=(",", ":")).replace("<", "\\u003c")
    css = (WEB / "app.css").read_text(encoding="utf8")
    script = (WEB / "app.js").read_text(encoding="utf8")
    html = (WEB / "index.html").read_text(encoding="utf8")
    html = html.replace(
        '<link rel="stylesheet" href="/assets/app.css">', f"<style>{css}</style>"
    )
    html = html.replace(
        '<script src="/assets/app.js"></script>',
        f"<script>window.HARBOR_REPORTS={payload}\n</script><script>{script}</script>",
    )
    if "/assets/app." in html:
        raise ValueError("Missing inline assets")
    target.write_text(html, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=REPORTS)
    parser.add_argument("--out", type=Path, default=REPORTS / "explorer.html")
    args = parser.parse_args()
    export(args.reports, args.out)
