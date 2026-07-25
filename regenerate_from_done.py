"""
Direction-Aware Sender/Receiver Resolution task, Part 5: regenerates transaction rows
from done/'s saved ocr_text/ using the CURRENT parsing rules (schema v2 - Direction,
SenderUPIID, CountsAsPayment, SchemaVersion added). Never re-runs PaddleOCR (never
touches the OCR engine, never touches the network) and never overwrites transactions.csv
directly - writes to transactions_regenerated.csv instead, and reports every row whose
TxnID/UTR/Direction would change plus any duplicate TxnID that only becomes visible once
regenerated, so an accountant can review the diff before adopting it.

    ./venv/Scripts/python.exe regenerate_from_done.py
"""
import csv
import os
import sys
from collections import Counter
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import watch_ocr as w

OCR_TEXT_DIR = "ocr_text"
DONE_DIR = "done"
CSV_FILE = "transactions.csv"
OUTPUT_FILE = "transactions_regenerated.csv"


def load_ocr_lines(ocr_path):
    with open(ocr_path, encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f if line.strip() != ""]
    return [w.OCRLine(t, i, None, 0.95, img_height=None) for i, t in enumerate(lines)]


def regenerate_row(source_file, ocr_path, identity_map):
    ocr_lines = load_ocr_lines(ocr_path)
    fields = w.parse_transaction_fields(ocr_lines, source_file)
    amount_val = fields.pop("_amount_val")
    fields.pop("_amount_flags")
    fields.pop("_receiver_flags")
    fields.pop("_maximal_token_flags")
    direction_flags = fields.pop("_direction_flags")
    fields.pop("_amount_source_score")

    payment = w.is_payment(fields, amount_val, ocr_lines)
    if fields["App"] not in {"Google Pay", "PhonePe", "Paytm"}:
        payment = False
    sender, receiver, collision = w.resolve_transaction_parties(ocr_lines, fields)
    sender, receiver, identity_flags = w.apply_identity_config(sender, receiver, identity_map)
    
    sender_upi_id = w.resolve_sender_upi_id(ocr_lines, fields.get("Direction"))

    flags = sorted(direction_flags | identity_flags | ({"party_collision"} if collision else set()))
    row = {
        "Date": fields["Date"], "Time": fields["Time"], "App": fields["App"],
        "Name": fields["Name"], "UPIID": fields["UPIID"], "SenderUPIID": sender_upi_id,
        "Direction": fields["Direction"],
        "CountsAsPayment": "No" if fields["Direction"] == "In" else "Yes",
        "Amount": f"{amount_val:.2f}" if amount_val is not None else w.UNKNOWN,
        "Currency": fields["Currency"], "TxnID": fields["TxnID"], "TxnIDType": fields["TxnIDType"],
        "UTR": fields["UTR"], "ReferenceNumber": fields["ReferenceNumber"],
        "BankName": fields["BankName"], "SenderBank": fields["SenderBank"],
        "Status": fields["Status"], "PaymentMethod": fields["PaymentMethod"], "Remarks": fields["Remarks"],
        "SourceFile": source_file, "OCRFile": os.path.basename(ocr_path),
        "Sender": sender,
        "Receiver": receiver,
        "ProcessedAt": datetime.now().isoformat(), "Verified": "No",
        "ExtractionMethod": "rules", "SchemaVersion": w.CSV_SCHEMA_VERSION,
        "Flags": ";".join(flags),
    }
    return row, payment


def main():
    existing_rows = {}
    if os.path.exists(CSV_FILE):
        with open(CSV_FILE, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                existing_rows[row.get("SourceFile")] = row

    identity_map = w.load_identity_config()

    regenerated = []
    changes = []
    skipped = []
    for filename in sorted(os.listdir(DONE_DIR)):
        stem, _ = os.path.splitext(filename)
        ocr_path = os.path.join(OCR_TEXT_DIR, f"{stem}.txt")
        if not os.path.exists(ocr_path):
            skipped.append(filename)
            continue

        row, payment = regenerate_row(filename, ocr_path, identity_map)
        if not payment:
            continue
        if not w.is_row_valid(row):
            continue
        regenerated.append(row)

        old = existing_rows.get(filename)
        if not old:
            continue
        for field in ("TxnID", "UTR", "Direction"):
            old_val = old.get(field, "") or ""
            new_val = row.get(field, "") or ""
            if field == "Direction" and not old_val:
                continue  # schema v1 rows never had Direction - not a "change", just new info
            if old_val != new_val:
                changes.append((filename, field, old_val, new_val))

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=w.CSV_FIELDNAMES, extrasaction='ignore')
        writer.writeheader()
        for idx, row in enumerate(regenerated):
            row["S.No"] = idx + 1
            row["Transaction ID"] = w.resolve_txnid_from_row(row)
            if row["Transaction ID"] == w.UNKNOWN:
                row["Transaction ID"] = ""
            amt_str = row.get("Amount")
            try:
                row["Amount"] = int(round(float(amt_str))) if amt_str and amt_str != w.UNKNOWN else ""
            except ValueError:
                pass
            writer.writerow(row)

    # A duplicate TxnID that only becomes visible once a truncated/garbled reference ID is
    # complete would otherwise silently double-book a payment - see the Reference ID
    # Truncation task's Part 7 audit for the same concern applied there.
    txnids = [r["TxnID"] for r in regenerated if r["TxnID"] not in (None, "", w.UNKNOWN)]
    dupes = {k: v for k, v in Counter(txnids).items() if v > 1}

    print(f"Regenerated {len(regenerated)} row(s) -> {OUTPUT_FILE}")
    if skipped:
        print(f"Skipped {len(skipped)} file(s) in done/ with no matching ocr_text/*.txt: {skipped}")
    print(f"\nField changes vs. current {CSV_FILE}: {len(changes)}")
    for filename, field, old_val, new_val in changes:
        print(f"  {filename}: {field} changed {old_val!r} -> {new_val!r}")
    print(f"\nDuplicate TxnIDs revealed in regenerated data: {dupes if dupes else 'none'}")
    print(f"\n{CSV_FILE} was NOT modified. Review {OUTPUT_FILE} and replace it manually when ready.")


if __name__ == "__main__":
    main()
