"""The README agrees with the repository: results tables, counts, layout, links and dashes.

A README number that no longer matches reports/*.json, a stale test or fold count, a module
missing from the layout, a broken relative link or an em/en dash fails the build.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
METRICS = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
PRETRAINED = json.loads((ROOT / "reports" / "pretrained_metrics.json").read_text(encoding="utf-8"))
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
         "eighteen", "nineteen", "twenty"]
NUMBER = r"(\d+|" + "|".join(WORDS) + r")"
BINARY = {".png", ".jpg", ".gif", ".ico", ".parquet", ".csv"}


def tracked(*suffixes: str) -> list[Path]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout.splitlines()
    files = [ROOT / f for f in out if (ROOT / f).is_file()]
    return [f for f in files if f.suffix in suffixes] if suffixes else files


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def claims(text: str, noun: str) -> list[tuple[str, int]]:
    """Every '<number>[ -]<noun>' phrase ('6-fold', 'six folds', '47 tests'), with its number."""
    return [(m[0], int(m[1]) if m[1].isdigit() else WORDS.index(m[1].lower()))
            for m in re.finditer(rf"\b{NUMBER}[ -]{noun}\b", text, re.IGNORECASE)]


def text_table(first_row: str) -> dict[str, list[float]]:
    """Rows of the ```text table in the README whose header starts with ``first_row``."""
    block = re.search(rf"```text\n\s*{first_row}[^\n]*\n(.*?)```", README, re.DOTALL)
    assert block, f"no README table starting with {first_row!r}"
    rows = {}
    for line in block[1].strip().splitlines():
        name, *values = re.split(r"\s{2,}", line.strip())
        rows[name] = [float(v.replace("\u2212", "-").rstrip("%")) for v in values]
    return rows


def test_backtest_table_matches_metrics_json() -> None:
    table = text_table("model")
    by_model = {m["model"]: m for m in METRICS["metrics_by_model"]}
    assert set(table) == set(by_model)
    for name, (smape, rmse, mase, improve) in table.items():
        m = by_model[name]
        want = (round(m["smape"], 2), round(m["rmse"], 1), round(m["mase"], 3),
                round(m["mase_improve_pct"], 1))
        assert (smape, rmse, mase, improve) == want, name


def test_pretrained_table_matches_pretrained_json() -> None:
    series = PRETRAINED["series"]
    mase = {s: {m["model"]: m["mase"] for m in series[s]["metrics_by_model"]} for s in series}
    for name, (uk, rest) in text_table("UK MASE").items():
        want = (round(mase["UK"][name], 3), round(mase["Rest of world"][name], 3))
        assert (uk, rest) == want, name


def test_headline_numbers_match_metrics_json() -> None:
    head = METRICS["headline"]
    assert f"MASE {head['mase']:.2f} on a {METRICS['backtest']['n_folds']}-fold" in README
    assert f"{head['mase_improve_pct_vs_seasonal_naive']}% lower error" in README
    assert f"{METRICS['series']['days']} days" in README


def test_fold_and_horizon_claims() -> None:
    folds, horizon = METRICS["backtest"]["n_folds"], METRICS["backtest"]["horizon"]
    for path in tracked(".md"):
        text = read(path)
        for phrase, n in claims(text, r"folds?"):  # "one fold" is a single fold, not a count
            assert n in (1, folds), f'{path.name}: "{phrase}", but the backtest has {folds} folds'
        for phrase, n in claims(text, r"day (?:horizon|test)"):
            assert n == horizon, f'{path.name}: "{phrase}", but the horizon is {horizon} days'


def test_test_count_claim(request: pytest.FixtureRequest) -> None:
    items = request.session.items
    test_files = {p.name for p in (ROOT / "tests").glob("test_*.py")}
    if {item.path.name for item in items} != test_files:
        pytest.skip("only meaningful when the whole suite is collected")
    for phrase, n in claims(README, "tests"):
        assert n == len(items), f'README: "{phrase}", but pytest collects {len(items)}'


def test_repo_layout_lists_every_module() -> None:
    layout = README[README.index("## Repo layout"):]
    listed = re.findall(r"^  (\w+)\.py ", layout, re.MULTILINE)
    modules = sorted(p.stem for p in (ROOT / "src" / "demand_forecasting").glob("*.py")
                     if p.stem != "__init__")
    assert sorted(listed) == modules, "README repo layout differs from src/demand_forecasting"


def test_no_em_or_en_dashes() -> None:
    hits = [f"{p.relative_to(ROOT)}:{i}" for p in tracked() if p.suffix not in BINARY
            for i, line in enumerate(read(p).splitlines(), 1) if re.search("[\u2013\u2014]", line)]
    assert not hits, f"em/en dashes at {hits}"


def test_relative_links_resolve() -> None:
    broken = []
    for path in tracked(".md"):
        for target in re.findall(r"\]\(([^)\s]+)\)", read(path)):
            target = target.split("#")[0]
            if target and not re.match(r"[a-z]+:", target) and not (path.parent / target).exists():
                broken.append(f"{path.relative_to(ROOT)}: {target}")
    assert not broken, f"broken relative links: {broken}"
