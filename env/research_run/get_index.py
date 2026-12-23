import argparse
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests

cli = argparse.ArgumentParser(
    description="Download index shards overlapping the requested years"
)
cli.add_argument("start_year", type=int)
cli.add_argument("end_year", type=int)
args = cli.parse_args()
if args.end_year < args.start_year:
    cli.error("Invalid years")
root = Path(__file__).resolve().parents[2] / "data/cache/pilot21"
root.mkdir(parents=True, exist_ok=True)
if not (root / "index.json").exists():
    r = requests.get(
        "https://huggingface.co/api/datasets/kapilrao/SEC_filings_1994_2024/revision/6ca91ab8b1817752ad9775f4204886411724fea4?blobs=true",
        timeout=60,
    )
    r.raise_for_status()
    (root / "index.json").write_bytes(r.content)
d = json.loads((root / "index.json").read_text())


def get(item):
    url = (
        "https://huggingface.co/datasets/kapilrao/SEC_filings_1994_2024/resolve/"
        + d["sha"]
        + "/"
        + item["rfilename"]
    )
    p = root / Path(item["rfilename"]).name
    if not p.exists():
        r = requests.get(url, headers={"Range": "bytes=-4194304"}, timeout=60)
        r.raise_for_status()
        m = pq.read_metadata(pa.BufferReader(r.content))
        dates = [m.row_group(i).column(5).statistics for i in range(m.num_row_groups)]
        print(
            p.name,
            min(s.min.year for s in dates),
            max(s.max.year for s in dates),
            flush=True,
        )
        if (
            max(s.max.year for s in dates) < args.start_year
            or min(s.min.year for s in dates) > args.end_year
        ):
            return
        with (
            requests.get(url, stream=True, timeout=120) as r,
            p.with_suffix(".tmp").open("wb") as f,
        ):
            r.raise_for_status()
            for b in r.iter_content(1024**2):
                f.write(b)
        assert (
            hashlib.sha256(p.with_suffix(".tmp").read_bytes()).hexdigest()
            == item["lfs"]["sha256"]
        )
        p.with_suffix(".tmp").rename(p)


with cf.ThreadPoolExecutor(3) as ex:
    list(ex.map(get, d["siblings"][2:]))
