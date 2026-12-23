# /// script
# requires-python = ">=3.11"
# dependencies = ["duckdb>=1.3,<2", "pyarrow>=19,<27"]
# ///
"""Index TeraflopAI SEC filings and extract primary documents into a private cache.

Run with uv run research/teraflop.py --help. Indexing uses only metadata column
ranges. Download a full, verified shard only when a requested accession needs it.
This is host-side ingestion. Never mount the source cache in an analyst sandbox.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "env/download-plan.json").read_text())
REV = PLAN["teraflop_revision"]
REPO = "TeraflopAI/SEC-EDGAR"
API = f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}?blobs=true"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/"
FORMS = {f["name"]: f for f in PLAN["filings"]}
COLUMNS = [
    "metadata_accession-number",
    "metadata_filing-date",
    "metadata_documents",
    "metadata_period",
    "metadata_filer",
]


def catalog(cache, form):
    path = cache / "hf.json"
    if not path.exists():
        with urlopen(API, timeout=45) as response:
            data = json.load(response)
        if data["sha"] != REV:
            raise ValueError("Unexpected repository revision")
        path.write_text(json.dumps(data))
    else:
        data = json.loads(path.read_text())
    if data["sha"] != REV:
        raise ValueError("Use a separate cache for each revision")
    entries = {}
    for row in data["siblings"]:
        name = row["rfilename"]
        if not name.startswith(form + "/"):
            continue
        if not re.fullmatch(re.escape(form) + r"/[\da-f-]+\.parquet", name):
            raise ValueError(f"Unexpected shard path {name}")
        entries[name] = row
    spec = FORMS[form]
    if (
        len(entries) != spec["files"]
        or sum(r["size"] for r in entries.values()) != spec["catalog_bytes"]
    ):
        raise ValueError("Catalog differs from pinned inventory")
    return entries


def read_range(url, start, end, total):
    """Read [start, end) and reject servers that silently return a whole file."""
    if not 0 <= start < end <= total:
        raise ValueError("Bad byte range")
    span = f"{start}-{end - 1}"
    for attempt in range(4):
        try:
            req = Request(url, headers={"Range": "bytes=" + span})
            with urlopen(req, timeout=60) as response:
                if (
                    response.status != 206
                    or response.headers.get("Content-Range") != f"bytes {span}/{total}"
                ):
                    raise ValueError(f"Invalid range response for {span}")
                data = response.read(end - start)
                if len(data) != end - start:
                    raise OSError("Short range read")
                return data
        except (HTTPError, URLError, OSError) as error:
            if attempt == 3:
                raise
            delay = 2**attempt
            if isinstance(error, HTTPError):
                if error.code not in (429, 500, 502, 503, 504):
                    raise
                if error.code == 429:
                    retry = error.headers.get("Retry-After", "")
                    delay = int(retry) if retry.isdecimal() else 60
            time.sleep(delay)


def metadata_table(row, scratch):
    total = row["size"]
    url = BASE + row["rfilename"]
    end = read_range(url, total - 8, total, total)
    if end[4:] != b"PAR1":
        raise ValueError("Invalid Parquet trailer")
    offset = total - 8 - int.from_bytes(end[:4], "little")
    footer = read_range(url, offset, total, total)
    meta = pq.read_metadata(pa.BufferReader(footer))
    names = [k for k in COLUMNS if k in meta.schema.names]
    if not set(COLUMNS[:3]).issubset(names):
        raise ValueError("Missing filing identifiers")
    # Parquet offsets refer to the original file. A sparse scratch file keeps
    # those offsets without transferring the intervening HTML and text chunks.
    with tempfile.TemporaryFile(dir=scratch) as buf:
        buf.write(b"PAR1")
        for i in range(meta.num_row_groups):
            group = meta.row_group(i)
            selected = [
                group.column(j) for j, k in enumerate(meta.schema.names) if k in names
            ]
            spans = [
                (
                    c.dictionary_page_offset or c.data_page_offset,
                    c.total_compressed_size,
                )
                for c in selected
            ]
            lo = min(start for start, _ in spans)
            hi = max(start + length for start, length in spans)
            if hi - lo > sum(length for _, length in spans) + 65536:
                raise ValueError("Metadata columns no longer contiguous")
            buf.seek(lo)
            buf.write(read_range(url, lo, hi, total))
        buf.seek(offset)
        buf.write(footer)
        buf.flush()
        table = pq.ParquetFile(buf, metadata=meta).read(columns=names)
        if len(table) != meta.num_rows:
            raise ValueError("Incomplete index")
        return table


def build_index(cache, row):
    path = cache / "idx" / row["rfilename"]
    if path.exists():
        return pq.read_metadata(path).num_rows
    path.parent.mkdir(exist_ok=True, parents=True)
    table = metadata_table(row, path.parent)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        pq.write_table(table, name)
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)
    return len(table)


def verify(path, row):
    if path.stat().st_size != row["size"]:
        raise ValueError(f"Unexpected file length for {path}")
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != row["lfs"]["sha256"]:
            raise ValueError(f"Checksum mismatch for {path}")


def locate(con, cache, form, wanted):
    folder = cache / "idx" / form
    if not any(folder.glob("*.parquet")):
        raise SystemExit(f"Index {form} before looking up an accession")
    rows = con.execute(
        """SELECT "metadata_accession-number", filename
           FROM read_parquet(?, filename=true)
           WHERE "metadata_accession-number" IN (SELECT unnest(?))""",
        [str(folder / "*.parquet"), wanted],
    ).fetchall()
    hits = {}
    for acc, path in rows:
        hits.setdefault(acc, []).append(form + "/" + Path(path).name)
    groups = {}
    for acc in wanted:
        paths = hits.get(acc, [])
        if len(paths) != 1:
            print(
                f"{acc} has {len(paths)} matches in the local index. Check EDGAR.",
                file=sys.stderr,
            )
            continue
        groups.setdefault(paths[0], []).append(acc)
    return groups


def cached(cache, row, acc):
    directory = cache / "primary" / acc
    try:
        meta = json.loads((directory / "metadata.json").read_text())
        body = (directory / "content.txt").read_bytes()
    except (OSError, ValueError):
        return False
    return (
        meta.get("revision") == REV
        and meta.get("shard") == row["rfilename"]
        and meta.get("metadata_accession-number") == acc
        and meta.get("sha256") == hashlib.sha256(body).hexdigest()
    )


def extract(con, cache, row, wanted):
    missing = [a for a in wanted if not cached(cache, row, a)]
    if not missing:
        return
    path = cache / row["rfilename"]
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        if not path.exists():
            path = Path(temp) / "part.parquet"
            with (
                urlopen(BASE + row["rfilename"], timeout=180) as src,
                path.open("wb") as dst,
            ):
                shutil.copyfileobj(src, dst, length=1024 * 1024)
        verify(path, row)
        cursor = con.execute(
            """SELECT * EXCLUDE (text) FROM read_parquet(?)
               WHERE "metadata_accession-number" IN (SELECT unnest(?))""",
            [str(path), missing],
        )
        columns = [d[0] for d in cursor.description]
        pending = set(missing)
        while values := cursor.fetchone():
            data = dict(zip(columns, values))
            acc = data["metadata_accession-number"]
            if acc not in pending:
                raise ValueError("Unexpected or duplicate accession in verified file")
            pending.remove(acc)
            body = data.pop("content")
            if not body or not body.strip():
                raise ValueError(f"Empty primary document for {acc}")
            data.update(
                revision=REV,
                shard=row["rfilename"],
                sha256=hashlib.sha256(body.encode()).hexdigest(),
            )
            output = cache / "primary" / acc
            output.mkdir(parents=True, exist_ok=True)
            (output / "content.txt").write_bytes(body.encode())
            (output / "metadata.json").write_text(json.dumps(data, indent=2) + "\n")
        if pending:
            raise ValueError(
                f"Missing accessions in downloaded file: {sorted(pending)}"
            )


def coverage(con, cache, form, entries, references):
    """Audit without loading any body columns or sharing records with an analyst."""
    files = sorted((cache / "idx" / form).glob("*.parquet"))
    if {form + "/" + p.name for p in files} != set(entries):
        raise SystemExit("Complete the form index before measuring coverage.")
    con.read_parquet([str(p) for p in files]).create_view("source")
    con.execute("""CREATE VIEW filings AS
        SELECT "metadata_accession-number" AS acc,
               try_strptime("metadata_filing-date", '%Y%m%d')::DATE AS filed,
               metadata_documents AS docs
        FROM source""")
    result = con.execute("""SELECT count(*) AS total, max(filed) AS latest,
        count(*) FILTER (WHERE filed IS NULL) AS missing_or_invalid_date,
        count(*) FILTER (WHERE filed >= '2011-01-01') AS since_2011,
        count(DISTINCT acc) FILTER (WHERE filed >= '2011-01-01') AS distinct_since_2011
        FROM filings""").fetchone()
    out = {d[0]: v for d, v in zip(con.description, result)}
    out.update(form=form, files=len(files), comparisons=[])
    out["document_types_since_2011"] = dict(
        con.execute("""
        SELECT json_extract_string(d.item, '$.type') AS doc_type, count(*)
        FROM filings, unnest(try_cast(docs AS JSON[])) AS d(item)
        WHERE filed >= '2011-01-01' GROUP BY 1 ORDER BY 2 DESC""").fetchall()
    )
    for path in references:
        # Only project three fields. The daily feed also holds large exhibits.
        rows = con.execute(
            """WITH expected AS (
              SELECT DISTINCT accession, filed_date FROM read_parquet(?) WHERE form_type=?
            ) SELECT expected.accession, expected.filed_date,
                     count(filings.acc), bool_or(filings.filed=expected.filed_date)
              FROM expected LEFT JOIN filings ON expected.accession=filings.acc
              GROUP BY 1, 2 ORDER BY 1""",
            [str(path), form],
        ).fetchall()
        out["comparisons"].append(
            {
                "reference": path.name,
                "expected": len(rows),
                "exact": sum(n == 1 and bool(same) for _, _, n, same in rows),
                "missing": [a for a, _, n, _ in rows if n == 0],
                "ambiguous_or_date_mismatch": [
                    a for a, _, n, same in rows if n and (n != 1 or not same)
                ],
            }
        )
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "command", choices=["list", "index", "locate", "extract", "coverage"]
    )
    cli.add_argument("form", choices=FORMS)
    cli.add_argument("accessions", nargs="*")
    cli.add_argument("--from-file", type=Path, help="One dashed accession per line")
    cli.add_argument("--cache", type=Path, default=ROOT / "data/cache/edgar-audit")
    cli.add_argument("--workers", type=int, choices=range(1, 7), default=3)
    cli.add_argument(
        "--limit",
        type=int,
        help="Index only the first N catalog files for a smoke test",
    )
    cli.add_argument(
        "--compare",
        nargs="+",
        type=Path,
        default=[],
        help="Daily EDGAR Parquet references for coverage",
    )
    args = cli.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    items = catalog(args.cache, args.form)
    if args.command == "list":
        for name, r in items.items():
            print(
                json.dumps(
                    {
                        "url": BASE + name,
                        "bytes": r["size"],
                        "sha256": r["lfs"]["sha256"],
                    }
                )
            )
    elif args.command == "index":
        rows = list(items.values())[: args.limit]
        with ThreadPoolExecutor(args.workers) as pool:
            total = 0
            for i, count in enumerate(
                pool.map(lambda r: build_index(args.cache, r), rows), 1
            ):
                total += count
                if i % 25 == 0:
                    print(f"{i}/{len(rows)} shards checked", file=sys.stderr)
            print(json.dumps({"form": args.form, "shards": len(rows), "rows": total}))
    elif args.command == "coverage":
        with duckdb.connect(config={"threads": 2, "memory_limit": "1GB"}) as con:
            print(
                json.dumps(
                    coverage(con, args.cache, args.form, items, args.compare),
                    indent=2,
                    default=str,
                )
            )
    else:
        ids = args.accessions
        if args.from_file:
            ids.extend(
                line.strip()
                for line in args.from_file.read_text().splitlines()
                if line.strip()
            )
        wanted = list(dict.fromkeys(ids))
        if not wanted or any(
            not re.fullmatch(r"\d{10}-\d{2}-\d{6}", a) for a in wanted
        ):
            cli.error("Provide dashed SEC accession numbers")
        with duckdb.connect(config={"threads": 2, "memory_limit": "1400MB"}) as con:
            groups = locate(con, args.cache, args.form, wanted)
            for key, accs in groups.items():
                if args.command == "locate":
                    print(
                        json.dumps(
                            {
                                "url": BASE + key,
                                "bytes": items[key]["size"],
                                "accessions": accs,
                            }
                        )
                    )
                else:
                    extract(con, args.cache, items[key], accs)
                    for acc in accs:
                        print(args.cache / "primary" / acc)
            if sum(map(len, groups.values())) < len(wanted):
                raise SystemExit(1)


if __name__ == "__main__":
    main()
