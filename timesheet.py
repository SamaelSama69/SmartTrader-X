"""Maintain the SmartTrader X detailed timesheet.

Layout mirrors Z:\\timesheet\\detailed_timesheet.xlsx (Detailed + Summary sheets).

Usage
-----
    python timesheet.py add --date 2026-12-01 --time "10:30-13:00" ^
        --task "..." --description "..." --outcome "..." ^
        --files "recommender/data.py;recommender/view.py" ^
        --changes "recommender/data.py: what changed"

    python timesheet.py import entries.json   # list of the same fields
    python timesheet.py render                # rebuild the workbook from the ledger
    python timesheet.py validate              # check rows, headers and totals

The append-only ledger (timesheet_ledger.jsonl) is the source of truth; the
workbook is regenerated from it on every add/import.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.table import Table, TableStyleInfo

ROOT = Path(__file__).resolve().parent
LEDGER = ROOT / "timesheet_ledger.jsonl"
WORKBOOK = ROOT / "detailed_timesheet.xlsx"
BACKUP_DIR = ROOT / "timesheet_backups"
PENDING_DIR = ROOT / "timesheet_pending"

COLUMNS = [
    ("Date", 12),
    ("Time", 20),
    ("Task", 34),
    ("Description", 60),
    ("Time Taken", 11),
    ("Outcome / Accomplishment", 48),
    ("File Changed", 52),
    ("Changes Made in File", 60),
]
HEADER_FILL = PatternFill("solid", fgColor="1F3864")
HEADER_FONT = Font(color="FFFFFF", bold=True)
HEADER_ALIGNMENT = Alignment(vertical="center", wrap_text=True)
CELL_ALIGNMENT = Alignment(vertical="top", wrap_text=True)
DATE_FORMAT = "yyyy-mm-dd"
DURATION_FORMAT = "[h]:mm"


def parse_range(value: str) -> tuple[str, timedelta]:
    """Parse ``HH:MM-HH:MM`` into its parts plus the elapsed duration."""
    text = value.strip().replace("–", "-")
    start_text, end_text = [part.strip() for part in text.split("-", 1)]
    start = datetime.strptime(start_text, "%H:%M")
    end = datetime.strptime(end_text, "%H:%M")
    if end < start:
        end += timedelta(days=1)
    return f"{start:%H:%M}-{end:%H:%M}", end - start


def normalise(entry: dict) -> dict:
    if "time" not in entry:
        raise ValueError(f"entry missing 'time': {entry}")
    label, taken = parse_range(entry["time"])
    entry["time"] = label
    entry["time_taken_seconds"] = entry.get("time_taken_seconds", int(taken.total_seconds()))
    entry["date"] = str(entry["date"])[:10]
    entry["files"] = [f for f in (entry.get("files") or []) if f]
    entry["changes"] = entry.get("changes") or ""
    for key in ("task", "description", "outcome"):
        entry.setdefault(key, "")
    return entry


def load_ledger() -> list[dict]:
    if not LEDGER.exists():
        return []
    entries = []
    for line in LEDGER.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            entries.append(json.loads(line))
    return [normalise(entry) for entry in entries]


def is_duplicate(entries: list[dict], entry: dict) -> bool:
    signature = (
        entry["date"], entry["time"], entry["task"], entry["description"][:200]
    )
    return any(
        (e["date"], e["time"], e["task"], e["description"][:200]) == signature
        for e in entries
    )


def append(entry: dict) -> bool:
    entries = load_ledger()
    entry = normalise(entry)
    if is_duplicate(entries, entry):
        return False
    with LEDGER.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return True


def render(entries: list[dict]) -> None:
    entries = sorted(entries, key=lambda e: (e["date"], e["time"]))
    workbook = Workbook()

    detail = workbook.active
    detail.title = "Detailed"
    detail.append([name for name, _ in COLUMNS])
    for index, (_, width) in enumerate(COLUMNS, start=1):
        detail.column_dimensions[detail.cell(row=1, column=index).column_letter].width = width
    for cell in detail[1]:
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = HEADER_ALIGNMENT
    detail.row_dimensions[1].height = 24

    for entry in entries:
        detail.append([
            datetime.strptime(entry["date"], "%Y-%m-%d").date(),
            entry["time"],
            entry["task"],
            entry["description"],
            timedelta(seconds=entry["time_taken_seconds"]),
            entry["outcome"],
            "\n".join(entry["files"]),
            entry["changes"],
        ])

    last_row = max(2, detail.max_row)
    for row in detail.iter_rows(min_row=2, max_row=last_row, max_col=len(COLUMNS)):
        for cell in row:
            cell.alignment = CELL_ALIGNMENT
        row[0].number_format = DATE_FORMAT
        row[4].number_format = DURATION_FORMAT
    detail.freeze_panes = "A2"
    if entries:
        table = Table(displayName="DetailedTimesheet", ref=f"A1:H{last_row}")
        table.tableStyleInfo = TableStyleInfo(
            name="TableStyleLight1", showRowStripes=True, showColumnStripes=False
        )
        detail.add_table(table)

    summary = workbook.create_sheet("Summary")
    summary.append(["Date", "Tasks", "Recorded effort"])
    for cell in summary[1]:
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = HEADER_ALIGNMENT
    for cell, width in zip(summary[1], (14, 10, 16)):
        summary.column_dimensions[cell.column_letter].width = width

    days = sorted({entry["date"] for entry in entries})
    first_data_row = 2
    for offset, day in enumerate(days):
        row = first_data_row + offset
        summary.cell(row=row, column=1, value=datetime.strptime(day, "%Y-%m-%d").date())
        summary.cell(row=row, column=1).number_format = DATE_FORMAT
        summary.cell(
            row=row, column=2,
            value=f'=COUNTIF(Detailed!$A$2:$A${last_row},A{row})',
        )
        summary.cell(
            row=row, column=3,
            value=f'=SUMIF(Detailed!$A$2:$A${last_row},A{row},Detailed!$E$2:$E${last_row})',
        )
        summary.cell(row=row, column=3).number_format = DURATION_FORMAT

    total_row = first_data_row + len(days)
    summary.cell(row=total_row, column=1, value="TOTAL")
    summary.cell(row=total_row, column=2, value=f"=SUM(B{first_data_row}:B{total_row - 1})")
    summary.cell(row=total_row, column=3, value=f"=SUM(C{first_data_row}:C{total_row - 1})")
    summary.cell(row=total_row, column=3).number_format = DURATION_FORMAT
    for column in range(1, 4):
        summary.cell(row=total_row, column=column).font = Font(bold=True)

    effort_row = total_row + 2
    summary.cell(row=effort_row, column=1, value="Total recorded effort").font = Font(bold=True)
    summary.cell(row=effort_row, column=3, value=f"=C{total_row}")
    summary.cell(row=effort_row, column=3).number_format = DURATION_FORMAT
    summary.cell(row=effort_row + 1, column=1, value="Entries").font = Font(bold=True)
    summary.cell(row=effort_row + 1, column=3, value=f"=COUNTA(Detailed!$C$2:$C${last_row})")
    summary.freeze_panes = "A2"

    write_atomically(workbook)


def write_atomically(workbook: Workbook) -> None:
    BACKUP_DIR.mkdir(exist_ok=True)
    if WORKBOOK.exists():
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        shutil.copy2(WORKBOOK, BACKUP_DIR / f"detailed_timesheet-{stamp}.xlsx")
    with tempfile.NamedTemporaryFile(
        delete=False, suffix=".xlsx", dir=ROOT
    ) as handle:
        temp_path = Path(handle.name)
    workbook.save(temp_path)
    temp_path.replace(WORKBOOK)


def validate() -> None:
    entries = load_ledger()
    workbook = load_workbook(WORKBOOK)
    detail = workbook["Detailed"]
    summary = workbook["Summary"]
    headers = [cell.value for cell in detail[1]]
    expected = [name for name, _ in COLUMNS]
    if headers != expected:
        raise SystemExit(f"header mismatch: {headers} != {expected}")
    if detail.max_row - 1 != len(entries):
        raise SystemExit(f"row mismatch: {detail.max_row - 1} != {len(entries)}")
    ledger_seconds = sum(entry["time_taken_seconds"] for entry in entries)
    sheet_seconds = sum(
        int(cell.value.total_seconds())
        for row in detail.iter_rows(min_row=2, min_col=5, max_col=5)
        for cell in row
        if isinstance(cell.value, timedelta)
    )
    if ledger_seconds != sheet_seconds:
        raise SystemExit(f"effort mismatch: {ledger_seconds} != {sheet_seconds}")
    if summary.cell(row=1, column=1).value != "Date":
        raise SystemExit("summary header missing")
    print(
        f"OK: {len(entries)} entries, "
        f"{timedelta(seconds=ledger_seconds)} recorded, "
        f"workbook {WORKBOOK.name}"
    )


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    add = sub.add_parser("add", help="append one session and rebuild the workbook")
    add.add_argument("--date", required=True)
    add.add_argument("--time", required=True, help="HH:MM-HH:MM")
    add.add_argument("--task", required=True)
    add.add_argument("--description", default="")
    add.add_argument("--outcome", default="")
    add.add_argument("--files", default="", help="paths separated by ';'")
    add.add_argument("--changes", default="")

    importer = sub.add_parser("import", help="append a JSON list of entries")
    importer.add_argument("path")

    sub.add_parser("render", help="rebuild the workbook from the ledger")
    sub.add_parser("validate", help="check headers, row counts and totals")

    args = parser.parse_args(argv)

    if args.command == "add":
        entry = normalise({
            "date": args.date,
            "time": args.time,
            "task": args.task,
            "description": args.description,
            "outcome": args.outcome,
            "files": [path for path in args.files.split(";") if path.strip()],
            "changes": args.changes,
        })
        appended = append(entry)
        print("appended" if appended else "skipped duplicate")
        render(load_ledger())
        validate()
        return 0

    if args.command == "import":
        payload = json.loads(Path(args.path).read_text(encoding="utf-8"))
        added = skipped = 0
        for raw in payload:
            if append(raw):
                added += 1
            else:
                skipped += 1
        render(load_ledger())
        validate()
        print(f"imported {added} entries, skipped {skipped} duplicates")
        return 0

    if args.command == "render":
        render(load_ledger())
        validate()
        return 0

    validate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
