"""Select accessions from local SEC master-index shards. Emit dated SIC observations separately."""

import argparse
import json
import re
from pathlib import Path

import duckdb


def discover(root, universe, start, end, out):
    ids = {int(cik): symbol for cik, symbol in universe.items()}
    if not ids or not all(
        re.fullmatch(r"[A-Za-z0-9.-]+", s) and s not in (".", "..")
        for s in ids.values()
    ):
        raise ValueError("Invalid universe")
    db = duckdb.connect(config={"threads": 2, "memory_limit": "512MB"})
    db.read_parquet(str(root / "train-*.parquet")).create_view("edgar")
    selected = {}
    for cik, day, form, path in db.execute(
        """select try_cast(cik as int),strftime(date_filed,'%Y%m%d'),form_type,filename
      from edgar where try_cast(cik as int) in (select unnest(?)) and date_filed between ?::date and ?::date
      and form_type in ('10-K','10-Q','8-K','DEF 14A','DEFC14A','10-K/A','10-Q/A','8-K/A','DEF 14A/A','4','4/A')
      order by date_filed,filename""",
        [list(ids), start, end],
    ).fetchall():
        acc = Path(path).stem
        if not re.fullmatch(r"\d{10}-\d\d-\d{6}", acc):
            raise ValueError(path)
        # Jointly filed Forms 4 can appear under multiple CIKs. Preserve ambiguity.
        item = [ids[cik], form, day, f"{cik:010d}"]
        if acc in selected and selected[acc] != item:
            raise ValueError(f"Check joint issuers {acc}")
        selected[acc] = item
    if not selected:
        raise ValueError("No index coverage")
    out.mkdir(exist_ok=True, parents=True)
    (out / "list.json").write_text(json.dumps(selected))
    db.read_parquet(str(root.parent / "edgar-audit/idx/10-K/*.parquet")).create_view(
        "annual"
    )
    sic = db.execute(
        """select try_cast(json_extract_string(metadata_filer,'$."company-data".cik') as int) company,
      "metadata_filing-date" filed, json_extract_string(metadata_filer,'$."company-data"."assigned-sic"') sic,
      "metadata_accession-number" acc from annual where company in (select unnest(?))
      and "metadata_filing-date" <= replace(?,'-','') order by filed""",
        [list(ids), end],
    ).fetchall()
    (out / "sic.json").write_text(json.dumps(sic))
    print(len(selected), "accessions,", len(sic), "annual headers")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("root", "universe", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("start")
    p.add_argument("end")
    a = p.parse_args()
    discover(a.root, json.loads(a.universe.read_text()), a.start, a.end, a.out)
