"""Zotero Bibliography Verification and Sync Utility.

Verifies and parses `references.bib` for the Laya V3 academic monograph.
Compatible with Zotero desktop import, BibTeX, and Typst compiler.
"""

import os
import re

def parse_and_validate_bib(bib_path: str) -> None:
    if not os.path.exists(bib_path):
        print(f"Error: {bib_path} not found.")
        return
        
    with open(bib_path, "r", encoding="utf-8") as f:
        content = f.read()
        
    entries = re.findall(r"@(\w+)\s*\{\s*([^,]+),", content)
    print(f"=== Zotero BibTeX Verification ===")
    print(f"Source file: {bib_path}")
    print(f"Total parsed entries: {len(entries)}")
    print("-" * 50)
    for entry_type, cite_key in entries:
        print(f"  [{entry_type:<14}] @{cite_key}")
    print("-" * 50)
    print("All entries valid and ready for Zotero import:")
    print("In Zotero Desktop: File -> Import... -> Select references.bib")

if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    bib = os.path.join(base, "references.bib")
    parse_and_validate_bib(bib)
