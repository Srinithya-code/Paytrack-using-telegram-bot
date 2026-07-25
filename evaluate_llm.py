"""
Part 7 evaluation: runs the tests/fixtures/ real-OCR corpus three ways - rules only,
LLM only, and hybrid (today's actual process_image() behavior) - and reports per-field
accuracy for each, broken down by app, plus fallback-trigger/recovery/rejection/latency
stats. This is the deliverable that justifies shipping the hybrid path at all (see
watch_ocr.py's Ollama integration): "Ship hybrid only if it beats rules-only on every
field and regresses none."

Requires a running local Ollama server with the configured model pulled (see README) -
this is an evaluation tool, never run as part of the automated test suite (test_watch_ocr.py
mocks the Ollama client throughout and never touches a real model).

    ./venv/Scripts/python.exe evaluate_llm.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import watch_ocr as w
import llm_extract as le

FIXTURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests", "fixtures")


def load_ocr_fixture(filename):
    path = os.path.join(FIXTURES_DIR, filename)
    with open(path, encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f if line.strip() != ""]
    return [w.OCRLine(t, i, None, 0.95, img_height=None) for i, t in enumerate(lines)]


def _blank_fields():
    return {k: w.UNKNOWN for k in (
        "Date", "Time", "App", "Name", "UPIID", "Currency", "TxnID", "UTR",
        "ReferenceNumber", "BankName", "SenderBank", "Status", "PaymentMethod",
        "Remarks", "TxnIDType",
    )}


def run_rules_only(ocr_lines, filename):
    fields = w.parse_transaction_fields(ocr_lines, filename)
    amount_val = fields.pop("_amount_val")
    fields.pop("_amount_flags")
    fields.pop("_receiver_flags")
    fields.pop("_maximal_token_flags")
    fields.pop("_amount_source_score")
    payment = w.is_payment(fields, amount_val, ocr_lines)
    sender, receiver, collision = w.resolve_transaction_parties(ocr_lines, fields)
    return {
        "Amount": amount_val, "Currency": fields["Currency"], "App": fields["App"],
        "Name": fields["Name"], "Sender": sender, "Receiver": receiver,
        "TxnID": fields["TxnID"], "UTR": fields["UTR"],
        "Date": fields["Date"], "Time": fields["Time"], "Status": fields["Status"],
        "is_payment": payment, "party_collision": collision,
    }, fields, amount_val


def run_llm_only(ocr_lines, filename, settings):
    """Simulates 'the rules pipeline found nothing at all' by merging LLM output into an
    all-Unknown baseline, through the exact same traceability guard the hybrid path uses."""
    ocr_text = "\n".join(l.text for l in ocr_lines)
    result = le.extract_fields_via_llm(ocr_text, settings)
    fields = _blank_fields()
    amount_val = None
    resolved, rejected = set(), {}
    if result.ok:
        fields, amount_val, resolved, rejected = w._merge_llm_fields(fields, amount_val, ocr_lines, result.fields, filename)
    payment = w.is_payment(fields, amount_val, ocr_lines)
    sender, receiver, collision = w.resolve_transaction_parties(ocr_lines, fields)
    row = {
        "Amount": amount_val, "Currency": fields["Currency"], "App": fields["App"],
        "Name": fields["Name"], "Sender": sender, "Receiver": receiver,
        "TxnID": fields["TxnID"], "UTR": fields["UTR"],
        "Date": fields["Date"], "Time": fields["Time"], "Status": fields["Status"],
        "is_payment": payment, "party_collision": collision,
    }
    return row, result, resolved, rejected


def run_hybrid(ocr_lines, filename, settings):
    fields = w.parse_transaction_fields(ocr_lines, filename)
    amount_val = fields.pop("_amount_val")
    amount_flags = fields.pop("_amount_flags")
    receiver_flags = fields.pop("_receiver_flags")
    fields.pop("_maximal_token_flags")
    fields.pop("_amount_source_score")

    triggered = False
    resolved, rejected = set(), {}
    latency = 0.0
    suspicion = set(amount_flags) | set(receiver_flags)
    if settings.enabled and w._should_try_llm_fallback(fields, amount_val, suspicion):
        triggered = True
        ocr_text = "\n".join(l.text for l in ocr_lines)
        result = le.extract_fields_via_llm(ocr_text, settings)
        latency = result.latency_seconds
        if result.ok:
            fields, amount_val, resolved, rejected = w._merge_llm_fields(fields, amount_val, ocr_lines, result.fields, filename, suspicion)

    payment = w.is_payment(fields, amount_val, ocr_lines)
    sender, receiver, collision = w.resolve_transaction_parties(ocr_lines, fields)
    row = {
        "Amount": amount_val, "Currency": fields["Currency"], "App": fields["App"],
        "Name": fields["Name"], "Sender": sender, "Receiver": receiver,
        "TxnID": fields["TxnID"], "UTR": fields["UTR"],
        "Date": fields["Date"], "Time": fields["Time"], "Status": fields["Status"],
        "is_payment": payment, "party_collision": collision,
    }
    return row, triggered, resolved, rejected, latency


class Scoreboard:
    def __init__(self, name):
        self.name = name
        self.field_pass = {}
        self.app_pass = {}

    def record(self, app_key, expected, actual):
        for field, expected_val in expected.items():
            if field.startswith("_"):
                continue
            got = actual.get(field)
            passed = got == expected_val
            p, t = self.field_pass.get(field, [0, 0])
            self.field_pass[field] = [p + int(passed), t + 1]
            p2, t2 = self.app_pass.get(app_key, [0, 0])
            self.app_pass[app_key] = [p2 + int(passed), t2 + 1]

    def print_report(self):
        print(f"\n--- {self.name} ---")
        for field, (p, t) in sorted(self.field_pass.items()):
            print(f"  {field:16s} {p}/{t}  ({p/t:.0%})")
        print("  " + "-" * 40)
        for app, (p, t) in sorted(self.app_pass.items()):
            print(f"  app={app:16s} {p}/{t}  ({p/t:.0%})")


def main():
    with open(os.path.join(FIXTURES_DIR, "expected.json"), encoding="utf-8") as f:
        expected_all = json.load(f)

    settings = le.load_ollama_settings()
    if not settings.enabled:
        print("WARNING: [ollama] enabled=false in config.ini - LLM-only and hybrid modes will show rules-equivalent (LLM never called). Set enabled=true to get a real comparison.")
    reachable = le.is_ollama_reachable(settings)
    print(f"Ollama reachable at {settings.host}: {reachable}  (model={settings.model})")

    rules_board = Scoreboard("Rules only")
    llm_board = Scoreboard("LLM only")
    hybrid_board = Scoreboard("Hybrid (rules + LLM fallback)")

    trigger_count = 0
    llm_recovered_a_missing_field_count = 0
    total_llm_candidates = 0
    total_llm_rejected = 0
    latencies = []

    for fixture_name, expected in sorted(expected_all.items()):
        app_key = expected.get("App", "Unknown")
        ocr_lines = load_ocr_fixture(fixture_name)

        rules_row, rules_fields, rules_amount = run_rules_only(ocr_lines, fixture_name)
        rules_board.record(app_key, expected, rules_row)

        llm_row, llm_result, llm_resolved, llm_rejected = run_llm_only(ocr_lines, fixture_name, settings)
        llm_board.record(app_key, expected, llm_row)
        if llm_result.latency_seconds:
            latencies.append(llm_result.latency_seconds)

        hybrid_row, triggered, hyb_resolved, hyb_rejected, hyb_latency = run_hybrid(ocr_lines, fixture_name, settings)
        hybrid_board.record(app_key, expected, hybrid_row)
        if triggered:
            trigger_count += 1
            total_llm_candidates += len(hyb_resolved) + len(hyb_rejected)
            total_llm_rejected += len(hyb_rejected)
            if hyb_resolved:
                llm_recovered_a_missing_field_count += 1

        print(f"\n=== {fixture_name} (app={app_key}) ===")
        print(f"  rules  : Amount={rules_row['Amount']} Name={rules_row['Name']!r} Receiver={rules_row['Receiver']!r}")
        print(f"  llm    : Amount={llm_row['Amount']} Name={llm_row['Name']!r} Receiver={llm_row['Receiver']!r}  (rejected: {llm_rejected})")
        print(f"  hybrid : Amount={hybrid_row['Amount']} Name={hybrid_row['Name']!r} Receiver={hybrid_row['Receiver']!r}  (triggered={triggered}, resolved={hyb_resolved}, rejected={hyb_rejected})")

    rules_board.print_report()
    llm_board.print_report()
    hybrid_board.print_report()

    n = len(expected_all)
    print("\n--- Fallback behavior summary ---")
    print(f"  Fixtures evaluated: {n}")
    print(f"  Fallback triggered on: {trigger_count}/{n} ({trigger_count/n:.0%})")
    print(f"  Triggered runs that recovered >=1 field: {llm_recovered_a_missing_field_count}/{trigger_count if trigger_count else 1}")
    print(f"  LLM candidate rejection rate (hybrid path): {total_llm_rejected}/{total_llm_candidates} "
          f"({(total_llm_rejected/total_llm_candidates if total_llm_candidates else 0):.0%})")
    if latencies:
        print(f"  Mean LLM call latency: {sum(latencies)/len(latencies):.2f}s (n={len(latencies)})")

    print("\n--- Ship decision ---")
    regressions = []
    improvements = []
    for field, (p, t) in rules_board.field_pass.items():
        hp, ht = hybrid_board.field_pass.get(field, [0, 0])
        if hp < p:
            regressions.append(field)
        elif hp > p:
            improvements.append(field)
    if regressions:
        print(f"  DO NOT SHIP hybrid as default: it regresses {regressions} vs rules-only.")
    else:
        print(f"  Hybrid regresses no field vs rules-only. Fields improved: {improvements or '(none on this fixture set)'}")


if __name__ == "__main__":
    main()
