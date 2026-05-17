#!/usr/bin/env python3
"""
scripts/download_scimago.py

Downloads the Scimago Journal Rank CSV and saves it to module1/data/scimago.csv.

Run once before deploying or running tests against real data:
    python scripts/download_scimago.py

The file is ~4MB and covers ~22,000 journals.
It is excluded from .gitignore because it changes annually — commit it
after downloading to avoid re-downloading on every deploy.

If Scimago's URL changes, update SCIMAGO_URL below.
"""

import sys
import time
from pathlib import Path

OUTPUT_PATH  = Path(__file__).parent.parent / "module1" / "data" / "scimago.csv"
SAMPLE_PATH  = Path(__file__).parent.parent / "module1" / "data" / "scimago_sample.csv"
SCIMAGO_URL  = "https://www.scimagojr.com/journalrank.php?out=xls"
MIN_SIZE_KB  = 500   # real CSV is ~4MB — abort if smaller (probably blocked)


def download() -> None:
    try:
        import requests
    except ImportError:
        print("requests not installed — run: pip install requests")
        sys.exit(1)

    print(f"Downloading Scimago Journal Rank CSV...")
    print(f"URL: {SCIMAGO_URL}")
    print(f"Destination: {OUTPUT_PATH}")
    print()

    try:
        resp = requests.get(SCIMAGO_URL, timeout=60, stream=True)
        resp.raise_for_status()

        # Stream to file with progress
        total = 0
        with open(OUTPUT_PATH, "wb") as f:
            for chunk in resp.iter_content(chunk_size=65536):
                f.write(chunk)
                total += len(chunk)
                print(f"\r  Downloaded: {total / 1024:.0f} KB", end="", flush=True)

        print(f"\n✓ Saved {total / 1024:.0f} KB to {OUTPUT_PATH}")

    except requests.exceptions.ConnectionError:
        print("✗ Connection failed — Scimago may be blocking automated downloads.")
        print()
        print("Manual alternative:")
        print("  1. Visit https://www.scimagojr.com/journalrank.php")
        print("  2. Click 'Download' → save as module1/data/scimago.csv")
        sys.exit(1)

    except requests.exceptions.HTTPError as e:
        print(f"✗ HTTP error: {e}")
        sys.exit(1)

    # Validate size
    size_kb = OUTPUT_PATH.stat().st_size / 1024
    if size_kb < MIN_SIZE_KB:
        print(f"✗ File is only {size_kb:.0f} KB — expected >{MIN_SIZE_KB} KB.")
        print("  The download may have been blocked. Use the manual method above.")
        OUTPUT_PATH.unlink(missing_ok=True)
        sys.exit(1)

    # Quick sanity check — verify it parses
    try:
        import pandas as pd
        df = pd.read_csv(OUTPUT_PATH, sep=";", dtype=str, encoding="utf-8-sig", nrows=5)
        expected_cols = {"Title", "Issn", "SJR", "SJR Best Quartile"}
        if not expected_cols.issubset(set(df.columns)):
            print(f"✗ Unexpected columns: {list(df.columns)}")
            print("  The CSV format may have changed. Check the file manually.")
            sys.exit(1)
        print(f"✓ Validated: correct columns found")
    except Exception as e:
        print(f"⚠ Could not validate CSV: {e} — proceeding anyway.")

    print()
    print("Done. The sample CSV (scimago_sample.csv) is still used in tests.")
    print("The full CSV (scimago.csv) is used in production lookups.")


if __name__ == "__main__":
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    download()
