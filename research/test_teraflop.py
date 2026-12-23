# /// script
# requires-python = ">=3.11"
# dependencies = ["duckdb>=1.3,<2", "pyarrow>=19,<27"]
# ///
"""Offline tests for the free filing index and extraction path."""

import hashlib
import tempfile
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import teraflop as hf

A = "0000000001-21-000001"
B = "0000000001-21-000002"
C = "0000000001-21-000003"


class IndexTest(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cache = Path(temp.name)
        self.db = duckdb.connect(config={"threads": 1})
        self.addCleanup(self.db.close)
        self.name = "10-K/test.parquet"
        self.file = self.cache / self.name
        self.file.parent.mkdir()
        pq.write_table(
            pa.table(
                {
                    "content": ["<table>first</table>", "<table>second</table>"],
                    "metadata_accession-number": [A, B],
                    "metadata_filing-date": ["20210630", "20210705"],
                    "metadata_documents": ['[{"type":"10-K"}]'] * 2,
                    "metadata_period": ["20201231"] * 2,
                    "metadata_filer": ["{}"] * 2,
                    "text": ["first", "second"],
                }
            ),
            self.file,
            row_group_size=1,
        )
        buf = self.file.read_bytes()
        self.row = {
            "rfilename": self.name,
            "size": len(buf),
            "lfs": {"sha256": hashlib.sha256(buf).hexdigest()},
        }
        with patch.object(
            hf, "read_range", side_effect=lambda _, start, end, total: buf[start:end]
        ):
            self.assertEqual(hf.build_index(self.cache, self.row), 2)

    def test_grouped_read_and_cache(self):
        index = pq.read_table(self.cache / "idx" / self.name)
        self.assertNotIn("content", index.column_names)
        self.assertNotIn("text", index.column_names)
        self.assertEqual(
            hf.locate(self.db, self.cache, "10-K", [A, B]), {self.name: [A, B]}
        )
        hf.extract(self.db, self.cache, self.row, [A, B])
        self.assertEqual(
            (self.cache / "primary" / B / "content.txt").read_text(),
            "<table>second</table>",
        )
        self.file.unlink()
        with patch.object(
            hf, "urlopen", side_effect=AssertionError("unexpected network call")
        ):
            hf.extract(self.db, self.cache, self.row, [A, B])

    def test_reject_corruption(self):
        self.file.write_bytes(b"x" * self.row["size"])
        with self.assertRaisesRegex(ValueError, "Checksum"):
            hf.extract(self.db, self.cache, self.row, [A])

    def test_reconcile(self):
        feed = self.cache / "reference.parquet"
        pq.write_table(
            pa.table(
                {
                    "form_type": ["10-K"] * 3,
                    "accession": [A, B, C],
                    "filed_date": ["2021-06-30", "2021-07-06", "2021-07-01"],
                }
            ),
            feed,
        )
        result = hf.coverage(self.db, self.cache, "10-K", {self.name: self.row}, [feed])
        out = result["comparisons"][0]
        self.assertEqual(out["exact"], 1)
        self.assertEqual(out["ambiguous_or_date_mismatch"], [B])
        self.assertEqual(out["missing"], [C])


if __name__ == "__main__":
    main()
