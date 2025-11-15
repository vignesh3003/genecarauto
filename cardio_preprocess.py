"""
Cardiovascular Preprocessing
Parses raw cardiovascular .txt.gz datasets and produces merged CSV matrices per study.
Targets:
- dataset/GSE90074_RAW/*.txt.gz
- dataset/GSE20681_RAW/*.txt.gz (+ optional annotation)
Outputs:
- processed_data/cardio_GSE90074.csv
- processed_data/cardio_GSE20681.csv
"""

import os
import gzip
import numpy as np
import pandas as pd
from pathlib import Path
import re
from glob import glob

OUTPUT_DIR = "processed_data"
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)


def detect_columns(df: pd.DataFrame):
    """Heuristically pick identifier and expression columns from a raw array file."""
    id_candidates = [
        "Gene Symbol", "GENE_SYMBOL", "Gene", "SYMBOL",
        "ProbeName", "PROBE_NAME", "ID", "ID_REF", "IDENTIFIER", "FeatureNum"
    ]
    val_candidates = [
        "gProcessedSignal", "Signal", "VALUE", "value", "signal",
        "Intensity", "Log2Ratio", "LOG2RATIO", "Expr", "Expression"
    ]

    # Case-insensitive matching
    cols_lower = {c.lower(): c for c in df.columns}
    id_col = None
    for c in id_candidates:
        if c.lower() in cols_lower:
            id_col = cols_lower[c.lower()]
            break
    if id_col is None:
        # fallback to first column
        id_col = df.columns[0]

    val_col = None
    for c in val_candidates:
        if c.lower() in cols_lower:
            val_col = cols_lower[c.lower()]
            break
    if val_col is None:
        # try last numeric column
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        val_col = numeric_cols[-1] if numeric_cols else df.columns[-1]

    return id_col, val_col


def parse_single_txt_gz(file_path: str) -> pd.Series:
    """Parse a single .txt.gz raw file to a Series indexed by gene symbol/probe id.
    Robust to irregular headers and delimiters.
    """
    # Read first N lines to detect header and delimiter
    header_idx = None
    delimiter = '\t'
    is_gz = file_path.endswith('.gz')
    opener = (lambda p: gzip.open(p, 'rt', errors='ignore')) if is_gz else (lambda p: open(p, 'r', errors='ignore'))
    with opener(file_path) as f:
        preview = []
        for i, line in enumerate(f):
            preview.append(line.rstrip('\n'))
            if i > 10000:
                break
    # Prefer Agilent FE marker: a line 'FEATURES' then next line is header
    features_idx = None
    for i, line in enumerate(preview):
        if line.strip().upper().startswith('FEATURES'):
            features_idx = i
            break
    if features_idx is None:
        with opener(file_path) as f:
            for i, line in enumerate(f):
                if line.strip().upper().startswith('FEATURES'):
                    features_idx = i
                    break
    if features_idx is not None:
        header_idx = features_idx + 1
        # determine delimiter from header line
        header_line = preview[header_idx] if header_idx < len(preview) else None
        if header_line is None:
            with opener(file_path) as f:
                for j, line in enumerate(f):
                    if j == header_idx:
                        header_line = line
                        break
        delimiter = '\t' if (header_line and '\t' in header_line) else (',' if (header_line and ',' in header_line) else '\t')
    else:
        # Try to find a header line typical of Agilent FE outputs: contains ProbeName and gProcessedSignal
        for i, line in enumerate(preview):
            low = line.lower()
            if ('probename' in low or 'probe name' in low) and ('gprocessedsignal' in low or 'avg_signal' in low or 'value' in low):
                header_idx = i
                delimiter = '\t' if '\t' in line else (',' if ',' in line else '\t')
                break
        # Fallback: scan beyond preview if needed
        if header_idx is None:
            with opener(file_path) as f:
                for i, line in enumerate(f):
                    low = line.lower()
                    if ('probename' in low or 'probe name' in low) and ('gprocessedsignal' in low or 'avg_signal' in low or 'value' in low):
                        header_idx = i
                        delimiter = '\t' if '\t' in line else (',' if ',' in line else '\t')
                        break
    # Last resort: longest line
    if header_idx is None:
        max_fields = -1
        for i, line in enumerate(preview):
            parts = line.split('\t') if '\t' in line else (line.split(',') if ',' in line else re.split(r'\s{2,}', line))
            if len(parts) > max_fields:
                max_fields = len(parts)
                header_idx = i
                delimiter = '\t' if '\t' in line else (',' if ',' in line else '\t')

    # Now parse with pandas using detected header and delimiter
    df = pd.read_csv(
        file_path,
        compression='infer',
        sep=delimiter if delimiter else None,  # let pandas infer if None
        header=header_idx,
        engine='python',
        on_bad_lines='skip'
    )

    # Drop fully empty columns
    df = df.dropna(axis=1, how='all')

    # Convert numeric where possible (leave ID-like cols as string)
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = pd.to_numeric(df[col], errors='ignore')

    id_col, val_col = detect_columns(df)
    ids = df[id_col].astype(str).str.split('.').str[0].str.upper()
    vals = pd.to_numeric(df[val_col], errors='coerce')
    s = pd.Series(vals.values, index=ids.values)
    s = s.groupby(level=0).mean()
    s.name = Path(file_path).stem.replace('.txt', '')
    return s


def build_matrix_from_dir(raw_dir: str) -> pd.DataFrame:
    files = sorted(
        glob(os.path.join(raw_dir, "*.txt.gz")) +
        glob(os.path.join(raw_dir, "*.txt"))
    )
    columns = []
    for f in files:
        try:
            columns.append(parse_single_txt_gz(f))
        except Exception as e:
            print(f"Warning: skipping {Path(f).name}: {e}")
    if not columns:
        return pd.DataFrame()
    # Align by union of genes
    df = pd.concat(columns, axis=1)
    # Drop all-NaN genes
    df = df.dropna(how='all')
    # Fill remaining NaNs with 0 (can be improved to imputation)
    df = df.fillna(0.0)
    return df


def process_gse90074():
    raw_dir = "dataset/GSE90074_RAW"
    if not os.path.isdir(raw_dir):
        print("GSE90074_RAW not found; skipping.")
        return None
    print("Processing GSE90074_RAW ...")
    mat = build_matrix_from_dir(raw_dir)
    if mat.empty:
        print("No data parsed for GSE90074.")
        return None
    out = os.path.join(OUTPUT_DIR, "cardio_GSE90074.csv")
    mat.to_csv(out)
    print(f"Saved {out} with shape {mat.shape}")
    return out


def process_gse20681():
    raw_dir = "dataset/GSE20681_RAW"
    if not os.path.isdir(raw_dir):
        print("GSE20681_RAW not found; skipping.")
        return None
    print("Processing GSE20681_RAW ...")
    mat = build_matrix_from_dir(raw_dir)
    if mat.empty:
        print("No data parsed for GSE20681.")
        return None
    out = os.path.join(OUTPUT_DIR, "cardio_GSE20681.csv")
    mat.to_csv(out)
    print(f"Saved {out} with shape {mat.shape}")
    return out


def main():
    processed = []
    p1 = process_gse90074()
    if p1:
        processed.append(p1)
    p2 = process_gse20681()
    if p2:
        processed.append(p2)
    # GSE34198_controlsTable.txt appears QC/controls; skip as expression matrix
    ctrl_path = "dataset/GSE34198_controlsTable.txt"
    if os.path.exists(ctrl_path):
        print("Note: GSE34198_controlsTable.txt detected (QC metadata). Skipping expression parse.")
    if not processed:
        print("No cardiovascular datasets processed.")


if __name__ == "__main__":
    main()


