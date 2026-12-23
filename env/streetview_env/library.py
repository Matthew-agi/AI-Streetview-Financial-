"""Read-only search helpers. Self-contained so the same file works in the kernel."""

import csv
from pathlib import Path


class Library:
    def __init__(self, root="/evidence"):
        self.root = Path(root)
        with (self.root / "manifest.csv").open() as f:
            self.records = {r["id"]: r for r in csv.DictReader(f)}

    def companies(self, query=""):
        return sorted(
            {
                (r["ticker"], r["company"])
                for r in self.records.values()
                if query.casefold() in (r["ticker"] + " " + r["company"]).casefold()
            }
        )

    def list(self, ticker="", form=""):
        return [
            r
            for r in self.records.values()
            if (not ticker or ticker == r["ticker"]) and (not form or form == r["form"])
        ]

    def read(self, id, start=0, length=None):
        """Entire text by default. Slice before printing, or retain it in memory."""
        p = (self.root / self.records[id]["path"]).resolve()
        if not p.is_relative_to(self.root.resolve()):
            raise ValueError("Outside evidence")
        return p.read_text()[start : None if length is None else start + length]

    def search(self, query, ticker="", form="", limit=10, offset=0, radius=200):
        """Paginated literal matches with character offsets, newest filings first."""
        if not query.strip() or offset < 0 or limit < 1:
            raise ValueError("Use a search term and nonnegative page offset")
        import re

        pattern = re.compile(re.escape(query), re.IGNORECASE)
        found = []
        for r in self.list(ticker, form):
            body = self.read(r["id"])
            for m in pattern.finditer(body):
                if offset:
                    offset -= 1
                    continue
                found.append(
                    (
                        r["id"],
                        r["ticker"],
                        r["filed"],
                        m.start(),
                        body[max(0, m.start() - radius) : m.end() + radius],
                    )
                )
                if len(found) >= limit:
                    return found
        return found


def version(view):
    import hashlib

    files = sorted(p for p in view.rglob("*") if p.is_file())
    digest = hashlib.sha256()
    for p in files:
        if not p.resolve().is_relative_to(view.resolve()) or p.is_symlink():
            raise ValueError(p)
        digest.update(str(p.relative_to(view)).encode() + b"\0")
        with p.open("rb") as f:
            digest.update(hashlib.file_digest(f, "sha256").digest())
    return "streetview-" + digest.hexdigest()
