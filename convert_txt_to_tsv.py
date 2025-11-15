import os
import re
from pathlib import Path
import pandas as pd


def detect_sep(sample_lines: list[str]) -> str:
    for line in sample_lines:
        if '\t' in line:
            return '\t'
        if ',' in line:
            return ','
    # fallback: split on 2+ spaces
    return None


def convert_file(txt_path: Path, tsv_path: Path) -> None:
    # Read a small preview
    with open(txt_path, 'r', errors='ignore') as f:
        preview = [next(f, '') for _ in range(100)]
    sep = detect_sep(preview)

    if sep is None:
        # use python engine with whitespace regex
        df = pd.read_csv(txt_path, sep=r"\s{2,}", engine='python')
    else:
        df = pd.read_csv(txt_path, sep=sep, engine='python')

    # Write TSV
    df.to_csv(tsv_path, sep='\t', index=False)


def convert_dir(dir_path: Path) -> int:
    count = 0
    for txt in sorted(dir_path.glob('*.txt')):
        tsv = txt.with_suffix('.tsv')
        try:
            convert_file(txt, tsv)
            count += 1
        except Exception as e:
            print(f"Warning: failed to convert {txt.name}: {e}")
    return count


def main():
    roots = [
        Path('dataset/GSE20681_RAW'),
        Path('dataset/GSE90074_RAW'),
    ]
    total = 0
    for root in roots:
        if not root.is_dir():
            print(f"Skip missing directory: {root}")
            continue
        print(f"Converting .txt -> .tsv in {root} ...")
        n = convert_dir(root)
        print(f"  Converted {n} files")
        total += n
    print(f"Done. Total converted: {total}")


if __name__ == '__main__':
    main()


