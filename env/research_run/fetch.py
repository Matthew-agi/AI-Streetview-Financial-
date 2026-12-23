"""Fetch only matched EDGAR row groups. Use the selected list.json."""

import json
import os
import random
import tempfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import requests

cache = Path(__file__).resolve().parents[2] / "data/cache"
root = Path(os.environ.get("STREETVIEW_ARCHIVE", cache / "pilot21"))
feed_path = cache / "edgar-audit/sec-edgar-feed.json"
if not feed_path.exists():
    feed_path.parent.mkdir(exist_ok=True, parents=True)
    response = requests.get(
        "https://huggingface.co/api/datasets/lfqian/sec-edgar-feed/revision/dd2800af16681ab34cc5c49b0ac0e754a57bcb15",
        timeout=60,
    )
    response.raise_for_status()
    feed_path.write_bytes(response.content)
feed = json.loads(feed_path.read_text())
urls = {
    Path(
        x["rfilename"]
    ).stem: "https://huggingface.co/datasets/lfqian/sec-edgar-feed/resolve/"
    + feed["sha"]
    + "/"
    + x["rfilename"]
    for x in feed["siblings"]
}
loc = threading.local()


def chunk(url, bounds):
    if not hasattr(loc, "s"):
        loc.s = requests.Session()
    for i in range(5):
        try:
            r = loc.s.get(url, headers={"Range": "bytes=" + bounds}, timeout=70)
            if r.status_code != 206:
                raise ValueError(r.status_code)
            return r.content, int(r.headers["Content-Range"].split("/")[-1]), r.url
        except (requests.RequestException, ValueError, KeyError):
            if i == 4:
                raise
            time.sleep(2**i + random.random())


def start(c):
    return c.dictionary_page_offset if c.has_dictionary_page else c.data_page_offset


def get(day, wanted):
    if not wanted:
        return
    with tempfile.TemporaryFile() as f:
        url = urls[day]
        buf, size, signed = chunk(url, "-262144")
        foot = int.from_bytes(buf[-8:-4], "little") + 8
        if foot > len(buf):
            buf, size, signed = chunk(url, "-" + str(foot))
        f.write(b"PAR1")
        f.seek(size - len(buf))
        f.write(buf)
        f.flush()
        pf = pq.ParquetFile(f)

        def fill(a, b):
            try:
                data = chunk(signed, f"{a}-{b - 1}")[0]
            except (requests.RequestException, ValueError, KeyError):
                data = chunk(url, f"{a}-{b - 1}")[0]
            if len(data) != b - a:
                raise ValueError("short read")
            f.seek(a)
            f.write(data)
            f.flush()

        for i in range(pf.num_row_groups):
            rg = pf.metadata.row_group(i)
            c = rg.column(0)
            if c.statistics and not any(
                c.statistics.min <= key <= c.statistics.max for key in wanted
            ):
                continue
            fill(start(c), start(c) + c.total_compressed_size)
            ids = pf.read_row_group(i, columns=["accession"])["accession"].to_pylist()
            matched = set(ids) & wanted.keys()
            if not matched:
                continue
            end = rg.column(rg.num_columns - 1)
            fill(
                start(c) + c.total_compressed_size,
                start(end) + end.total_compressed_size,
            )
            for batch in pf.iter_batches(
                batch_size=5, row_groups=[i], use_threads=False
            ):
                for j, acc in enumerate(batch["accession"].to_pylist()):
                    if acc not in matched:
                        continue
                    row = batch.slice(j, 1).to_pylist()[0]
                    ticker, form, _expected, cik = wanted[acc]
                    assert row["form_type"] == form and (
                        row["cik"] == cik or cik in (row["ciks"] or [])
                    ), (acc, row["cik"], row["form_type"])
                    docs = row.pop("documents")
                    path = root / "raw" / ticker / acc
                    path.mkdir(parents=True, exist_ok=True)
                    files = []
                    for idx, doc in enumerate(docs):
                        t = doc.pop("text") or ""
                        if idx == 0 or (doc["type"] or "").upper().startswith("EX-99"):
                            if not t:
                                continue
                            filename = str(idx) + ".html"
                            (path / filename).write_text(t)
                            files.append(dict(doc, file=filename))
                    if not files or files[0]["file"] != "0.html":
                        raise ValueError("no primary")
                    (path / "meta.json").write_text(
                        json.dumps(dict(row, documents=files, feed=day), default=str)
                    )
                    del wanted[acc]
                if not wanted:
                    return


def run(pair):
    day, wanted = pair
    try:
        get(day, wanted)
        if wanted and day + "_archives" in urls:
            get(day + "_archives", wanted)
        for k, alternate in {
            "0001140361-21-021509": "20210618",
            "0001564590-20-034944": "20200731",
        }.items():
            if k in wanted:
                group = {k: wanted[k]}
                get(alternate, group)
                if not group:
                    del wanted[k]
        print(day, "miss" if wanted else "OK", list(wanted), flush=True)
    except (
        requests.RequestException,
        OSError,
        KeyError,
        AssertionError,
        ValueError,
    ) as e:
        print(day, type(e).__name__, str(e)[:95], list(wanted), flush=True)


if __name__ == "__main__":
    rows = json.loads((root / "list.json").read_text())
    groups = defaultdict(dict)
    for acc, v in rows.items():
        if (root / "raw" / v[0] / acc / "meta.json").exists():
            continue
        groups[v[2]][acc] = v

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(run, sorted(groups.items())))
    unresolved = sorted(acc for group in groups.values() for acc in group)
    (root / "unresolved.json").write_text(json.dumps(unresolved))
    if unresolved:
        raise SystemExit(
            f"{len(unresolved)} unresolved accessions. See unresolved.json"
        )
