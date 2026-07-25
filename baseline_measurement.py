"""
Phase 2 (locked implementation spec): baseline measurement of the CURRENT (pre-refactor)
parser against the full tests/fixtures/ ground truth. Read-only - takes no parser action,
changes nothing in watch_ocr.py. Establishes the starting point every later phase's
improvement is measured against, and is required to exist before any Phase 3+ change begins.

Never invokes PaddleOCR (reads only the already-captured tests/fixtures/*.txt) and never
touches the network.

    ./venv/Scripts/python.exe baseline_measurement.py
"""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import watch_ocr as w

FIXTURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests", "fixtures")
REPORT_FILE = "baseline_report.json"


def load_ocr_fixture(filename):
    path = os.path.join(FIXTURES_DIR, filename)
    with open(path, encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f if line.strip() != ""]
    return [w.OCRLine(t, i, None, 0.95, img_height=None) for i, t in enumerate(lines)]


def run_fixture(fixture_name):
    ocr_lines = load_ocr_fixture(fixture_name)
    fields = w.parse_transaction_fields(ocr_lines, fixture_name)
    amount = fields.pop("_amount_val")
    for key in ("_amount_flags", "_receiver_flags", "_maximal_token_flags", "_direction_flags", "_amount_source_score"):
        fields.pop(key, None)
    payment = w.is_payment(fields, amount, ocr_lines)
    sender, receiver, collision = w.resolve_transaction_parties(ocr_lines, fields)
    return {
        "Amount": amount, "Currency": fields["Currency"], "App": fields["App"],
        "Name": fields["Name"], "Sender": sender, "Receiver": receiver,
        "TxnID": fields["TxnID"], "UTR": fields["UTR"],
        "Date": fields["Date"], "Time": fields["Time"], "Status": fields["Status"],
        "is_payment": payment, "party_collision": collision,
        "Direction": fields.get("Direction", w.UNKNOWN),
    }


def main():
    with open(os.path.join(FIXTURES_DIR, "expected.json"), encoding="utf-8") as f:
        expected_all = json.load(f)

    field_pass = defaultdict(lambda: [0, 0])
    app_pass = defaultdict(lambda: [0, 0])
    fabricated = []        # non-Unknown value that disagrees with ground truth - the metric that matters most
    misses = []             # correctly stayed Unknown/None where ground truth had a real value (safe, but a miss)
    unknown_count = 0
    total_field_checks = 0
    rejected_screenshots = []   # ground truth says real payment, pipeline says not_payment

    for fixture_name, expected in sorted(expected_all.items()):
        actual = run_fixture(fixture_name)
        app_key = expected.get("App", "Unknown")

        if expected.get("is_payment") is True and actual["is_payment"] is False:
            rejected_screenshots.append(fixture_name)

        for field, expected_val in expected.items():
            if field.startswith("_"):
                continue
            got = actual.get(field)
            total_field_checks += 1
            passed = got == expected_val
            p, t = field_pass[field]
            field_pass[field] = [p + int(passed), t + 1]
            p2, t2 = app_pass[app_key]
            app_pass[app_key] = [p2 + int(passed), t2 + 1]

            is_unknown = got in (None, w.UNKNOWN, "Unknown")
            if is_unknown:
                unknown_count += 1

            if not passed:
                if is_unknown:
                    misses.append({"fixture": fixture_name, "field": field, "expected": expected_val})
                else:
                    fabricated.append({"fixture": fixture_name, "field": field, "expected": expected_val, "got": got})

    overall_correct = sum(p for p, t in field_pass.values())
    overall_total = sum(t for p, t in field_pass.values())

    print("=" * 70)
    print("PHASE 2 BASELINE MEASUREMENT - current (pre-refactor) implementation")
    print("=" * 70)
    print(f"Fixtures measured: {len(expected_all)}")
    print(f"Overall field accuracy: {overall_correct}/{overall_total} ({overall_correct / overall_total:.1%})")
    print()
    print("--- Per-field accuracy ---")
    for field, (p, t) in sorted(field_pass.items()):
        print(f"  {field:16s} {p}/{t} ({p / t:.0%})")
    print()
    print("--- Per-app accuracy ---")
    for app, (p, t) in sorted(app_pass.items()):
        print(f"  {app:16s} {p}/{t} ({p / t:.0%})")
    print()
    print(f"Unknown/None count (safe non-answers): {unknown_count}/{total_field_checks}")
    print()
    print(f"FABRICATED VALUES (non-Unknown AND disagrees with ground truth) - {len(fabricated)}:")
    for item in fabricated:
        print(f"  {item['fixture']}: {item['field']} expected {item['expected']!r}, got {item['got']!r}")
    print()
    print(f"Misses (safely Unknown but ground truth had a real value) - {len(misses)}:")
    for item in misses:
        print(f"  {item['fixture']}: {item['field']} expected {item['expected']!r}, got Unknown")
    print()
    print(f"Rejected screenshots (real payment per ground truth, classified not_payment) - {len(rejected_screenshots)}:")
    for r in rejected_screenshots:
        print(f"  {r}")

    report = {
        "fixtures_measured": len(expected_all),
        "overall_accuracy": overall_correct / overall_total,
        "overall_correct": overall_correct,
        "overall_total": overall_total,
        "field_accuracy": dict(field_pass),
        "app_accuracy": dict(app_pass),
        "unknown_count": unknown_count,
        "total_field_checks": total_field_checks,
        "fabricated_values": fabricated,
        "fabricated_value_count": len(fabricated),
        "misses": misses,
        "rejected_screenshots": rejected_screenshots,
    }
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved -> {REPORT_FILE}")


if __name__ == "__main__":
    main()
