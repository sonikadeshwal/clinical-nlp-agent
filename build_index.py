"""
Build the ICD-10-CM search index (run ONCE on your laptop).

Usage:
    python build_index.py data/icd10cm_codes_2025.txt
(also accepts the CMS "order" file, or a CSV with columns: code, description)

Creates: data/icd10.faiss and data/icd10_codes.csv
"""
import sys

import pipeline

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python build_index.py <path to ICD-10-CM file>")
        sys.exit(1)
    n = pipeline.build_index(sys.argv[1])
    print(f"Done. Indexed {n} ICD-10-CM codes -> {pipeline.INDEX_PATH}")
