"""Remove excluded HLGT records from g1 MedDRA output and record matched group counts.

Run:
  python g2_ct_ade_meddra_cleane_pt.py --dataset-type multi
  python g2_ct_ade_meddra_cleane_pt.py --dataset-type single

Defaults are relative to this script, so it can run from any directory:
  excluded: data/excluded_term/hlgt_excluded.csv
  multi:
    input:  data/ct_ade/ct_ade_meddra.csv
    output: data/ct_ade/ct_ade_meddra_cleaned.csv
  single:
    input:  data/ct_ade_single/ct_ade_meddra.csv
    output: data/ct_ade_single/ct_ade_meddra_cleaned.csv

All nonempty hlgt_code values in hlgt_excluded.csv are used regardless of priority
or other annotations. No positivity threshold is applied: both positive and negative
(including zero-affected) records matching any excluded HLGT code are removed, while
other events in the same group and their drug composition are preserved.

After filtering completes, the distinct matched group_id count per hlgt_code is
written back to hlgt_excluded.csv under 'multi_group_count' (for multi) or
'single_group_count' (for single). Requires only the Python standard library.
"""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parent
TRAILING_ZERO_RE = re.compile(r"\.0+$")


def normalize_code(value: str) -> str:
    """Normalize a MedDRA code string, stripping whitespace and trailing '.0'."""
    text = value.strip()
    if not text:
        return ""
    return TRAILING_ZERO_RE.sub("", text)


def load_excluded_codes(path: Path) -> set[str]:
    """Read all nonempty hlgt_code values from hlgt_excluded.csv."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if not reader.fieldnames or "hlgt_code" not in reader.fieldnames:
            raise ValueError(f"{path}: missing required column 'hlgt_code'")
        if reader.fieldnames.count("hlgt_code") != 1:
            raise ValueError(f"{path}: duplicate 'hlgt_code' columns")
        codes = set()
        for number, row in enumerate(reader, 1):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}: record {number}: malformed CSV record")
            code = normalize_code(row["hlgt_code"])
            if code:
                codes.add(code)
        return codes


def update_excluded_group_counts(
    excluded_path: Path,
    count_column: str,
    group_counts: dict[str, int],
) -> None:
    """Atomically write or update `<dataset_type>_group_count` in hlgt_excluded.csv."""
    with excluded_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        fieldnames = list(reader.fieldnames or [])
        if "hlgt_code" not in fieldnames:
            raise ValueError(f"{excluded_path}: missing required column 'hlgt_code'")
        rows = list(reader)

    if count_column not in fieldnames:
        fieldnames.append(count_column)

    for row in rows:
        code = normalize_code(row["hlgt_code"])
        row[count_column] = str(group_counts.get(code, 0))

    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8-sig",
            newline="",
            dir=excluded_path.parent,
            prefix=f".{excluded_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as destination:
            temporary_path = Path(destination.name)
            writer = csv.DictWriter(destination, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temporary_path.replace(excluded_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def clean_ct_ade(
    input_path: Path,
    excluded_path: Path,
    output_path: Path,
    dataset_type: str,
) -> dict[str, int]:
    """Stream records, removing all positive and negative rows matching excluded HLGT codes.

    Match whole HLGT codes, splitting multiple mappings on '|'. Missing HLGT codes are
    retained. Track distinct matched group_id counts per excluded HLGT code and write
    them to `<dataset_type>_group_count` in excluded_path once filtering succeeds.
    """
    if output_path.resolve() in {input_path.resolve(), excluded_path.resolve()}:
        raise ValueError("Output must differ from both input files")
    csv.field_size_limit(100_000_000)
    excluded_codes = load_excluded_codes(excluded_path)
    counts = {
        "excluded_codes": len(excluded_codes),
        "input_rows": 0,
        "removed_rows": 0,
        "kept_rows": 0,
    }
    matched_groups_by_hlgt: dict[str, set[str]] = defaultdict(set)
    temporary_path = None

    try:
        with input_path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source, strict=True)
            header = next(reader, [])
            if "ade_mapped_code_HLGT" not in header:
                raise ValueError(f"{input_path}: missing required column 'ade_mapped_code_HLGT'")
            if header.count("ade_mapped_code_HLGT") != 1:
                raise ValueError(f"{input_path}: duplicate 'ade_mapped_code_HLGT' columns")
            if "group_id" not in header:
                raise ValueError(f"{input_path}: missing required column 'group_id'")
            if header.count("group_id") != 1:
                raise ValueError(f"{input_path}: duplicate 'group_id' columns")

            hlgt_index = header.index("ade_mapped_code_HLGT")
            group_index = header.index("group_id")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                dir=output_path.parent,
                prefix=f".{output_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as destination:
                temporary_path = Path(destination.name)
                writer = csv.writer(destination, lineterminator="\n")
                writer.writerow(header)
                for row in reader:
                    if not row:
                        continue
                    counts["input_rows"] += 1
                    if len(row) != len(header):
                        raise ValueError(
                            f"{input_path}: record {counts['input_rows']}: "
                            f"expected {len(header)} columns, got {len(row)}"
                        )
                    matched_codes = {
                        code
                        for part in row[hlgt_index].split("|")
                        if (code := normalize_code(part)) in excluded_codes
                    }
                    if matched_codes:
                        counts["removed_rows"] += 1
                        group_id = row[group_index].strip()
                        if group_id:
                            for code in matched_codes:
                                matched_groups_by_hlgt[code].add(group_id)
                    else:
                        writer.writerow(row)
                        counts["kept_rows"] += 1
                    if counts["input_rows"] % 100_000 == 0:
                        print(
                            f"Read {counts['input_rows']:,} rows; "
                            f"removed {counts['removed_rows']:,} rows",
                            flush=True,
                        )
        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    count_column = f"{dataset_type}_group_count"
    group_counts = {code: len(groups) for code, groups in matched_groups_by_hlgt.items()}
    update_excluded_group_counts(excluded_path, count_column, group_counts)
    counts["matched_hlgt_codes"] = len(group_counts)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-type",
        choices=("multi", "single"),
        default="multi",
        help="Dataset type: writes 'multi_group_count' or 'single_group_count' into hlgt_excluded.csv (default: multi)",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input MedDRA CSV generated by g1 (default depends on --dataset-type)",
    )
    parser.add_argument(
        "--excluded",
        type=Path,
        default=ROOT / "data/excluded_term/hlgt_excluded.csv",
        help="Exclusion CSV containing hlgt_code (default: data/excluded_term/hlgt_excluded.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Cleaned output CSV (default depends on --dataset-type)",
    )
    args = parser.parse_args()

    if args.input is None:
        args.input = (
            ROOT / "data/ct_ade/ct_ade_meddra.csv"
            if args.dataset_type == "multi"
            else ROOT / "data/ct_ade_single/ct_ade_meddra.csv"
        )
    if args.output is None:
        args.output = (
            ROOT / "data/ct_ade/ct_ade_meddra_cleaned.csv"
            if args.dataset_type == "multi"
            else ROOT / "data/ct_ade_single/ct_ade_meddra_cleaned.csv"
        )

    count_column = f"{args.dataset_type}_group_count"
    print(
        f"Dataset type: {args.dataset_type}\n"
        f"Input: {args.input}\n"
        f"Exclusion list: {args.excluded} (updating column: {count_column})",
        flush=True,
    )
    counts = clean_ct_ade(args.input, args.excluded, args.output, args.dataset_type)
    print(f"Excluded HLGT codes: {counts['excluded_codes']:,} (matched in input: {counts['matched_hlgt_codes']:,})")
    print(
        f"Input: {counts['input_rows']:,} rows; removed: {counts['removed_rows']:,} rows; "
        f"retained: {counts['kept_rows']:,} rows"
    )
    print(f"Updated '{count_column}' in: {args.excluded.resolve()}")
    print(f"Output saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
