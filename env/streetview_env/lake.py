"""Build one shared, immutable directory per version and cutoff. No labels."""

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import tempfile
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from .history import visible

EAST = ZoneInfo("America/New_York")


def availability(day, timestamp=None):
    # Unknown release times become eligible at the next local midnight.
    if not timestamp:
        return datetime.combine(day + timedelta(days=1), time(), EAST)
    t = datetime.fromisoformat(timestamp)
    if t.utcoffset() is None:
        raise ValueError("Require timestamp with offset")
    return t


def link(src, dest):
    if not src.is_file() or src.is_symlink():
        raise ValueError(src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.link(src, dest)


def filings(raw, cache, out, cutoff, existing=None):
    # Reuse text and IDs from the prior export only if the primary bytes agree.
    old = {}
    if existing:
        with (existing / "manifest.csv").open() as f:
            for r in csv.DictReader(f):
                p = existing / r["path"]
                if not p.resolve().is_relative_to(existing.resolve()):
                    raise ValueError(p)
                old[r["source"]] = (r["id"], p)
    for meta in sorted(raw.glob("*/*/meta.json")):
        m = json.loads(meta.read_text())
        ticker = meta.parents[1].name
        acc = m["accession"]
        if (
            not re.fullmatch(r"[A-Za-z0-9.-]+", ticker)
            or not re.fullmatch(r"\d{10}-\d\d-\d{6}", acc)
            or acc != meta.parent.name
        ):
            raise ValueError(meta)
        form = m["form_type"]
        category = (
            "governance"
            if "14A" in form
            else "insiders"
            if form in ("4", "4/A")
            else "filings"
        )
        day = max(
            date.fromisoformat(d)
            for d in (
                m["filed_date"],
                m.get("filed_date_secgov"),
                m.get("filing_date_change"),
            )
            if d
        )
        avail = availability(day, m.get("available_at"))
        if not visible(category, day, avail, cutoff):
            continue
        for i, doc in enumerate(m["documents"]):
            src = meta.parent / doc["file"]
            if (
                src.resolve().parent != meta.parent.resolve()
                or not src.resolve().is_relative_to(raw.resolve())
            ):
                raise ValueError(src)
            url = f"https://www.sec.gov/Archives/edgar/data/{int(m['cik'])}/{acc.replace('-', '')}/{doc['filename']}"
            rid, txt = old.get(url, (f"{acc}_{i}", None))
            if txt is not None:
                if txt.with_suffix(".html").read_bytes() != src.read_bytes():
                    raise ValueError("Changed filing")
            else:
                from .extract_text import text

                contents = src.read_bytes()
                txt = cache / (hashlib.sha256(contents).hexdigest() + ".txt")
                if not txt.exists():
                    with tempfile.NamedTemporaryFile(
                        mode="w", dir=cache, delete=False
                    ) as f:
                        f.write(text(contents))
                    Path(f.name).replace(txt)
            path = Path(ticker) / acc / str(i)
            link(src, out / path.with_suffix(".html"))
            link(txt, out / path.with_suffix(".txt"))
            yield [
                rid,
                ticker,
                m["company_name"],
                day,
                avail.isoformat(),
                form,
                doc["type"],
                m.get("period"),
                path.with_suffix(".txt"),
                url,
            ]


def observations(sources, out, cutoff):
    # Each source CSV is an allowlisted, single-series stream of published rows.
    # Preserve source columns/values. Never open a private labels directory here.
    for spec in sources:
        category = spec["category"]
        if category not in {
            "market",
            "macro",
            "consensus",
            "sector",
            "insiders",
            "financials",
            "commentary",
            "peers",
            "governance",
        }:
            raise ValueError(category)
        rid = spec["id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", rid):
            raise ValueError(rid)
        rel = Path("observations") / (rid + ".csv")
        with Path(spec["file"]).open(newline="") as src:
            rdr = csv.DictReader(src)
            rows = []
            for r in rdr:
                day = date.fromisoformat(r[spec["date"]][:10])
                stamp = r[spec["timestamp"]] if "timestamp" in spec else None
                if spec.get("session_close") and not stamp:
                    stamp = datetime.combine(day, time(16), EAST).isoformat()
                t = availability(day, stamp)
                if visible(category, day, t, cutoff):
                    rows.append((day, t, r))
            if not rows:
                continue
            (out / rel).parent.mkdir(exist_ok=True)
            with (out / rel).open("x", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rdr.fieldnames)
                w.writeheader()
                w.writerows(r for _, _, r in rows)
            yield [
                rid,
                spec["ticker"],
                spec["name"],
                max(d for d, _, _ in rows),
                max(t for _, t, _ in rows).isoformat(),
                category,
                category,
                "",
                rel,
                spec["source"],
            ]


DEFAULT_ARCHIVE = (
    Path(__file__).resolve().parents[2] / "data/cache/edgar-audit/prices.parquet"
)


def market_rows(archive, tickers, out, cutoff):
    """Copy the archive's complete rows verbatim in value. Filter by security and date only."""
    import duckdb

    from .history import YEARS

    if not tickers:
        raise ValueError("No market symbols selected")
    with duckdb.connect(config={"threads": 2}) as db:
        db.read_parquet(str(archive)).create_view("market")
        # These are session dates. Do not expose a full daily bar before that session's close.
        end = (
            cutoff.date()
            if cutoff.time() >= time(16)
            else cutoff.date() - timedelta(days=1)
        )
        # Filter before loading rows. Recheck against the shared calendar contract below.
        start = date(cutoff.year - YEARS["market"], cutoff.month, 1)
        rows = db.execute(
            "select * from market where ticker in (select unnest(?)) and date::date between ? and ? order by ticker,date",
            [sorted(tickers), start, end],
        )
        columns = [col[0] for col in rows.description]
        ti, di = columns.index("ticker"), columns.index("date")
        import itertools

        result = rows.fetchall()
        for ticker, items in itertools.groupby(result, key=lambda row: row[ti]):
            if not re.fullmatch(r"[A-Za-z0-9._-]+", ticker):
                raise ValueError(ticker)
            rel = Path("market") / (ticker + ".csv")
            (out / rel).parent.mkdir(exist_ok=True)
            last = None
            with (out / rel).open("x", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(columns)
                for row in items:
                    day = row[di]
                    if isinstance(day, datetime):
                        day = day.date()
                    t = datetime.combine(day, time(16), EAST)
                    if not visible("market", day, t, cutoff):
                        continue
                    writer.writerow(row)
                    last = t
            if last is None:
                (out / rel).unlink()
                continue
            yield [
                "market_" + ticker,
                ticker,
                "Historical market archive",
                last.date(),
                last.isoformat(),
                "market",
                "market",
                "",
                rel,
                archive.name,
            ]


def build(
    raw,
    dest,
    cutoff,
    existing=None,
    sources=(),
    *,
    archive=DEFAULT_ARCHIVE,
    benchmarks=("SPY",),
):
    if cutoff.utcoffset() is None:
        raise ValueError("Use an aware cutoff")
    cutoff = cutoff.astimezone(EAST)
    if dest.exists():
        raise FileExistsError("Use a new version or reuse the existing view")
    cache = dest.parent / ".text"
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / "view"
        out.mkdir()
        docs = list(filings(raw, cache, out, cutoff, existing))
        rows = docs + list(observations(sources, out, cutoff))
        if archive is not None:
            symbols = {r[1] for r in docs} | set(benchmarks)
            market = list(market_rows(Path(archive), symbols, out, cutoff))
            missing = symbols - {r[1] for r in market}
            if missing:
                import warnings

                warnings.warn(
                    f"No archive observations in window for {sorted(missing)}"
                )
            if not market:
                raise ValueError("No archive observations in window")
            rows.extend(market)
        if not rows or len({r[0] for r in rows}) != len(rows):
            raise ValueError("Empty view or duplicate identifiers")
        with (out / "manifest.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "id",
                    "ticker",
                    "company",
                    "filed",
                    "available_at",
                    "form",
                    "document",
                    "period",
                    "path",
                    "source",
                ]
            )
            w.writerows(sorted(rows, key=lambda r: r[3], reverse=True))
        shutil.copyfile(Path(__file__).with_name("library.py"), out / "library.py")
        (out / "cutoff.txt").write_text(cutoff.isoformat())
        out.rename(dest)
    return len(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("cutoff", type=datetime.fromisoformat)
    p.add_argument("--existing", type=Path)
    p.add_argument("--sources", type=Path)
    p.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    p.add_argument("--without-archive", action="store_true")
    a = p.parse_args()
    print(
        build(
            a.raw,
            a.dest,
            a.cutoff,
            a.existing,
            json.loads(a.sources.read_text()) if a.sources else [],
            archive=None if a.without_archive else a.archive,
        )
    )
