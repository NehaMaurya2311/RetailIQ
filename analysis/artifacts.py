"""Verify a local, matched bundle before reading reports."""
from hashlib import sha256
import json
from pathlib import Path

from .data_loader import DATA

REQUIRED = [DATA.name, "retailiq.duckdb", "report.json", "phase2.json",
            "phase3/results.json", "phase3/risk.json", "phase3/sensitivity.csv",
            "phase3/models.csv", "phase3/review.csv"]
for phase, charts in [(2,"scatter histogram discount region sales residuals errors acf"),
                      (3,"transactions isolation region_ranking region_components category_ranking category_components confusion roc pr importance history stability")]:
    REQUIRED.extend(f"phase{phase}/{chart}.png" for chart in charts.split())


def fingerprint(path: Path) -> str:
    """Stream bytes to avoid duplicating large files in memory."""
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest(root: Path, demo: bool) -> dict:
    return dict(schema=1, synthetic=demo, files={f:fingerprint(root/f) for f in REQUIRED})


def status(root: Path, demo: bool) -> str:
    """Detect missing, changed or mismatched files including the workbook."""
    try:
        expected = json.loads((root/"manifest.json").read_text(encoding="utf8"))
        if expected != manifest(root, demo):
            return "Stale or mismatched analytical artifacts."
    except (OSError, ValueError):
        return "Missing or unreadable analytical artifacts."
    return ""
