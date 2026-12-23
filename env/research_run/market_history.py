"""Build dated reference observations from the archived market files."""

import hashlib
import json
import re
from collections import defaultdict
from html import unescape
from pathlib import Path

import duckdb

from streetview_env.reward import HORIZONS

ROOT = Path(__file__).resolve().parents[2]


def verify_archive(path, sources):
    for item in sources:
        if not item["name"].endswith(".parquet"):
            continue
        file = path / item["name"]
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                raise ValueError(
                    f"Archive changed. Review the new snapshot before updating {file.name}."
                )


def rows(n):
    page = (ROOT / f"data/cache/sp{n}.html").read_text()
    table = page.split('id="constituents"', 1)[1].split("</table>", 1)[0]
    for row in table.split("</tr>"):
        cells = [
            unescape(re.sub(r"<[^>]+>", "", field)).strip()
            for field in re.findall(r"<td\b[^>]*>(.*?)</td>", row, re.DOTALL)
        ]
        if cells:
            yield cells


def extract():
    cache = ROOT / "data/cache/edgar-audit"
    plan = json.loads((ROOT / "env/download-plan.json").read_text())
    verify_archive(cache, plan["market"])
    sector = {
        r[0].replace(".", "-"): r[2] for r in {r[6]: r for r in rows(500)}.values()
    }
    db = duckdb.connect(config={"threads": 3, "memory_limit": "1500MB"})
    db.read_parquet(str(cache / "prices.parquet")).create_view("prices")
    db.read_parquet(str(cache / "membership_intervals.parquet")).create_view("members")
    db.execute(
        """create temp table bars as
    with daily as (select ticker,date,adj_close a,
      adj_close/lag(adj_close) over w -1 ret from prices
      where date>='1996-01-01' and date<=? and adj_close>0
      window w as (partition by ticker order by date) qualify count(*) over(partition by ticker,date)=1),
    features as (select *,stddev_samp(ret) over w*sqrt(252) vol,count(ret) over w n
    from daily window w as (partition by ticker order by date rows between 251 preceding and current row)),
    sessions as (select max(date) date from prices where ticker='SPY' and date<=?
        group by year(date),month(date))
    select ticker,cast(date as date) d,year(date) y,month(date) m,a,vol,n
    from features join sessions using(date) where month(date) in (6,9,12)""",
        [plan["label_snapshot"]] * 2,
    )
    bars = {
        (t, y, m): (d.isoformat(), a, v, n)
        for t, d, y, m, a, v, n in db.sql("select * from bars").fetchall()
    }
    origins = db.sql("""select distinct b.ticker,y from bars b join members r on b.ticker=r.ticker
        and b.d>=r.start and (r.end is null or b.d<r.end)
        where m=6 and y between 1998 and 2025 order by y,b.ticker""").fetchall()
    db.close()
    groups = defaultdict(dict)
    for t, y in origins:
        start, p, v, n = bars[t, y, 6]
        if (t, y - 1, 6) not in bars or n < 230 or v is None:
            continue
        group = sector.get(t.replace(".", "-"))
        for h, a, b in zip(HORIZONS, [y, y, y + 1, y + 5], [9, 12, 6, 6]):
            end = bars.get(("SPY", a, b))
            if not end:
                continue
            if (t, a, b) not in bars:
                continue
            ret = bars[t, a, b][1] / p - 1
            if not group:
                continue
            groups[y, group, h][t] = {
                "origin": start,
                "resolved": end[0],
                "horizon": h,
                "sector": group,
                "vol": "low" if v < 0.20 else "mid" if v < 0.35 else "high",
                "actual": {"stock": ret, "market": end[1] / bars["SPY", y, 6][1] - 1},
            }
    records = []
    for names in groups.values():
        if len(names) < 5:
            continue
        total = sum(row["actual"]["stock"] for row in names.values())
        for t, row in names.items():
            row["actual"]["industry"] = (total - row["actual"]["stock"]) / (
                len(names) - 1
            )
            records.append({**row, "ticker": t})
    return records
