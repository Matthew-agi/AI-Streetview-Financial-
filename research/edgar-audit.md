# Can Streetview use the free TeraflopAI SEC archive?

**Yes for the primary documents.** Use [TeraflopAI/SEC-EDGAR](https://huggingface.co/datasets/TeraflopAI/SEC-EDGAR/tree/43de32c4c3cd4a56c26757345a4ec6db04fccda0) for historical 10-K, 10-Q and 8-K bodies. Preserve the [SEC filing inventory](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) as the source of expected filings, amendments and timestamps. Retain Streetview's EDGAR retrieval for discrepancies and additional documents. The [construction plan](../env/README.md) covers the other inputs.

The [audit record](edgar-audit.json) lists checked shards, matched accessions, counts and file hashes. The Hub's dataset card lists Apache 2.0 and describes both raw and extracted text. It does not establish independent rights to every third-party exhibit. This audit is for sourcing and coverage.

## What was actually checked

The [reader](teraflop.py) uses the pinned Hub catalog and byte ranges to build a private index from Parquet metadata columns. Metadata includes accession number, filing date, period, a JSON document list and a JSON filer field where available. The body and the parsed text remain separate. Indexing covers every row in the three core folders. The body checks below use a sample.

| Form | Files | All rows | Missing or invalid filing date | Latest filing date | Usable-date rows since 2011 | Distinct accessions since 2011 |
|---|---:|---:|---:|---|---:|---:|
| 10-K | 149 | 223,275 | 778 | 2025-07-16 | 108,137 | 108,137 |
| 10-Q | 1,572 | 674,240 | 2,706 | 2025-07-16 | 291,507 | 291,507 |
| 8-K | 217 | 1,952,207 | 636 | 2025-07-17 | 1,032,082 | 1,032,082 |

The three local metadata indexes occupy 413.9 MiB. The full primary folders total 238.43 GB. Index construction used roughly 12.4 GB of successful remote byte ranges plus already-cached sample files. This is a one-time index cost for this revision.

The usable-date column counts parseable dates from January 1, 2011 onward. Rows with missing or malformed dates are counted across the entire archive. Quarantine them until matched to SEC records. Multi-registrant records can store a list in metadata_filer. A flat single-CIK parser would mishandle 2,947 annual reports in the window. Keep all registrants and resolve the issuer against the SEC index.

## Coverage against other filing records

I matched dashed accessions and filing dates against [daily EDGAR Parquet files](https://huggingface.co/datasets/lfqian/sec-edgar-feed/tree/dd2800af16681ab34cc5c49b0ac0e754a57bcb15). The four in-period dates cover two busy annual-report days and two days with named filings. A fifth date tests the later coverage gap. The denominators below are primary forms only. Check amendments separately.

| Filing day | 10-K matched / listed | 10-Q matched / listed | 8-K matched / listed |
|---|---:|---:|---:|
| 2020-05-07 | 7 / 7 | 589 / 589 | 807 / 807 |
| 2021-03-01 | 298 / 298 | 11 / 11 | 397 / 397 |
| 2021-10-29 | 13 / 13 | 159 / 159 | 293 / 293 |
| 2025-02-28 | 241 / 244 | 7 / 7 | 363 / 363 |
| **First four days** | **559 / 562** | **766 / 766** | **1,860 / 1,860** |
| 2026-03-06 | 0 / 94 | 0 / 8 | 0 / 209 |

The daily archive and Teraflop both derive from EDGAR. These are targeted checks. A market-wide recall estimate would require reconciling the SEC's inventory across all dates. I independently verified the three missing annual filings from February 28, 2025 on SEC.gov and recovered their primary HTML documents from that day’s public Parquet file.

| Issuer | Missing accession | SEC acceptance time, Eastern |
|---|---|---|
| Alpha Metallurgical Resources | [0001704715-25-000010](https://www.sec.gov/Archives/edgar/data/1704715/000170471525000010/0001704715-25-000010-index.htm) | 07:38:50 |
| Constellium | [0001563411-25-000005](https://www.sec.gov/Archives/edgar/data/1563411/000156341125000005/0001563411-25-000005-index.htm) | 07:44:35 |
| Recursion Pharmaceuticals | [0001601830-25-000035](https://www.sec.gov/Archives/edgar/data/1601830/000160183025000035/0001601830-25-000035-index.htm) | 06:33:59 |

## Document fidelity and Streetview compatibility

Eleven complete Teraflop shards were downloaded and verified against the Hub's SHA-256 file hashes. A preliminary scan of ten shards covered two annual, four quarterly, three current-report and one insider shard. Selection included small files and a seeded sample. The additional annual shard was selected to locate Apple's 2021 annual report.

- In that preliminary scan, **650 of 650 10-Ks and 296 of 296 10-Qs** with dates in the requested period had a raw body, extracted text and HTML table markup. Streetview's [table parser](https://github.com/Matthew-agi/AI-Streetview-Financial-/blob/175c30583bc0a9950a2ed6ba40470ec1829bcdc9/src/sec_report/tables/extract.py) read tables in six examples per form. Company and year coverage is uneven. Table presence alone does not validate individual financial values.
- All **3,062** dated Form 4 samples since 2011 passed Streetview's [XML parser](https://github.com/Matthew-agi/AI-Streetview-Financial-/blob/175c30583bc0a9950a2ed6ba40470ec1829bcdc9/src/sec_report/sec/form4.py). Original XML is useful when footnotes matter. The SEC's smaller structured insider archives remain the first choice for transactions.
- The 11 Teraflop files and the four in-period daily files had **15 common primary documents** (two 10-K, two 10-Q and eleven 8-K). All 15 bodies matched after removing outer submission wrappers, trimming surrounding whitespace and normalizing line endings. This checks raw-document fidelity for the matched examples. It does not test the completeness of attachments or every body in the archive.
- A PyArrow 26 read of Apple's content column raised a page-header error on a checksum-verified file. DuckDB successfully extracted the body. The reader uses PyArrow for metadata ranges and DuckDB for the large primary documents.

### Apple 2021 annual report

The raw filing contains 63 HTML tables. The existing Streetview parser recovered total net sales of **$365,817 million**, matching [the original report](https://www.sec.gov/Archives/edgar/data/320193/000032019321000105/aapl-20210925.htm). The [official filing index](https://www.sec.gov/Archives/edgar/data/320193/000032019321000105/0000320193-21-000105-index.htm) records October 28 at 18:04:28 Eastern as the acceptance time and October 29 as the filing date. A close on October 28 must exclude it. The Teraflop record supplies the filing date only.

### Iron Mountain earnings release

For accession 0001020569-20-000126, the Teraflop record contains the primary 8-K. The May 7, 2020 daily file also contains [the earnings release](https://www.sec.gov/Archives/edgar/data/1020569/000102056920000126/q12020earningspressrel.htm), slides and a third exhibit. I extracted all three exhibit HTML documents. The earnings release itself contains 21 tables. Slides may require separate image files. In the 8-K sample, 7,903 of 15,684 in-period primary texts mention Exhibit 99. In the entire in-period 8-K metadata index, **zero** associated document types were EX-99. A reference in the text is not evidence that an attachment is present.

## Reproduction

Run these commands from the repository root. The cached daily references use filenames YYYYMMDD.parquet in the directory below. The [daily feed](https://huggingface.co/datasets/lfqian/sec-edgar-feed/tree/dd2800af16681ab34cc5c49b0ac0e754a57bcb15/data) uses the pattern `data/year={year}/quarter={quarter}/{yyyymmdd}.parquet` at that revision. The raw caches are ignored by Git.

```sh
uv run research/test_teraflop.py
for form in 10-K 10-Q 8-K
do
  uv run research/teraflop.py index "$form"
  uv run research/teraflop.py coverage "$form" --compare data/cache/edgar-audit/daily/*[0-9].parquet
done
uv run research/teraflop.py extract 10-K 0000320193-20-000096 0000320193-21-000105
uv run research/teraflop.py extract 8-K 0001020569-20-000126
uv run research/market_coverage.py
```

For larger batches, give the extract command one accession per line with `--from-file`. It groups by source shard, validates file hashes, saves only the requested documents and reuses verified cached outputs. A missing or ambiguous accession is reported for EDGAR reconciliation. No fallback document is silently substituted. Model-facing evidence still requires a cutoff filter and separate source manifest.
