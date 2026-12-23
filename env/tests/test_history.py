from datetime import date, datetime
from unittest import TestCase

from streetview_env.history import YEARS, visible


class History(TestCase):
    def test_caps(self):
        end = datetime.fromisoformat("2024-02-29T16:00:00-05:00")
        for key, n in YEARS.items():
            if key != "macro":
                self.assertLessEqual(n, 5)
            self.assertFalse(visible(key, date(2024 - n, 2, 28), end, end))
            self.assertTrue(visible(key, date(2024 - n, 3, 1), end, end))
        self.assertTrue(visible("macro", date(2005, 1, 1), end, end))

    def test_2021_close_in_extended_archive(self):
        cutoff = datetime.fromisoformat("2021-06-30T16:00:00-04:00")
        for category in ("financials", "filings", "market", "peers", "sector"):
            with self.subTest(category=category):
                self.assertFalse(visible(category, date(2016, 6, 30), cutoff, cutoff))
                self.assertTrue(visible(category, date(2016, 7, 1), cutoff, cutoff))
                self.assertTrue(visible(category, cutoff.date(), cutoff, cutoff))
                self.assertFalse(visible(category, date(2026, 6, 30), cutoff, cutoff))
        self.assertTrue(visible("macro", date(2001, 7, 1), cutoff, cutoff))
        after_close = datetime.fromisoformat("2021-06-30T16:00:01-04:00")
        self.assertFalse(visible("financials", date(2021, 3, 31), after_close, cutoff))

    def test_late_revision(self):
        end = datetime.fromisoformat("2023-03-30T16:00:00-04:00")
        late = datetime.fromisoformat("2023-03-30T20:00:01+00:00")
        self.assertFalse(visible("financials", date(2022, 12, 31), late, end))
        with self.assertRaises(ValueError):
            visible("macro", date(2022, 12, 31), late.replace(tzinfo=None), end)
