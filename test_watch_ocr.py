"""
Unit tests for the app-independent OCR parsing engine in watch_ocr.py.

These tests never invoke PaddleOCR or touch real image files - they build OCRLine
objects directly (the same objects build_ocr_lines() would produce from a real OCR
pass) so the parsing logic itself can be exercised quickly and deterministically,
without needing model downloads or network access. Run with:

    python -m unittest test_watch_ocr.py -v
"""
import ast
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import watch_ocr as w
import llm_extract as le
import telegram_notify as tn

FIXTURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests", "fixtures")


def make_lines(texts, tops=None):
    """Builds OCRLine objects from plain strings, optionally with pixel top-positions
    (out of an assumed 1000px-tall image) to exercise status-bar-zone filtering."""
    img_height = 1000 if tops else None
    return [w.OCRLine(t, i, tops[i] if tops else None, 0.95, img_height=img_height) for i, t in enumerate(texts)]


def parse(texts, tops=None, name="test.jpg"):
    fields = w.parse_transaction_fields(make_lines(texts, tops), name)
    amount = fields.pop("_amount_val")
    return fields, amount


class AppCoverageTests(unittest.TestCase):
    """One representative synthetic receipt per required UPI app."""

    def test_phonepe(self):
        fields, amount = parse([
            "9:41", "PhonePe", "Payment Successful", "₹1,250.00", "Paid to John Doe",
            "john.doe@ybl", "Paid on 20 Jul 2026, 07:32 PM",
            "Transaction ID T2607201932123456789", "UTR No 302012345678",
        ], tops=[5, 50, 70, 90, 110, 130, 150, 170, 190])
        self.assertEqual(amount, 1250.0)
        self.assertEqual(fields["App"], "PhonePe")
        self.assertEqual(fields["Name"], "John Doe")
        self.assertEqual(fields["TxnID"], "T2607201932123456789")
        self.assertEqual(fields["UTR"], "302012345678")
        self.assertNotEqual(fields["TxnID"], fields["UTR"])

    def test_google_pay(self):
        fields, amount = parse([
            "10:15", "Google Pay", "Completed", "Rs. 500", "To Jane Smith",
            "UPI transaction ID 123456789012", "Bank Reference Number 987654321098",
        ])
        self.assertEqual(amount, 500.0)
        self.assertEqual(fields["App"], "Google Pay")
        self.assertEqual(fields["TxnID"], "123456789012")
        self.assertEqual(fields["UTR"], "987654321098")

    def test_paytm(self):
        fields, amount = parse([
            "23:58", "100%", "5G", "Paytm", "Paid ₹300",
            "Transaction Time: 09:05 AM", "Txn ID PAYTM998877",
        ])
        self.assertEqual(amount, 300.0)
        self.assertEqual(fields["App"], "Paytm")
        self.assertEqual(fields["Time"], "09:05")
        self.assertEqual(fields["TxnID"], w.UNKNOWN)

    def test_bhim(self):
        fields, amount = parse([
            "BHIM UPI", "Payment Successful", "₹750.00",
            "Paid to Ravi Kumar", "Transaction ID BHIMTXN123456", "UTR 400011122233",
        ])
        self.assertEqual(amount, 750.0)
        self.assertEqual(fields["App"], "BHIM")
        self.assertEqual(fields["Name"], "Ravi Kumar")

    def test_amazon_pay(self):
        fields, amount = parse([
            "Amazon Pay", "Payment Successful", "₹1,999.00",
            "Paid to Amazon Seller", "Transaction ID AMZPAYTXN99001",
        ])
        self.assertEqual(amount, 1999.0)
        self.assertEqual(fields["App"], "Amazon Pay")

    def test_cred(self):
        fields, amount = parse([
            "CRED UPI", "Payment Successful", "₹2,500.00",
            "Paid to Credit Card Bill", "UTR 500122334455",
        ])
        self.assertEqual(amount, 2500.0)
        self.assertEqual(fields["App"], "CRED")
        self.assertEqual(fields["UTR"], "500122334455")

    def test_whatsapp_pay(self):
        fields, amount = parse([
            "WhatsApp Pay", "Payment completed", "₹150.00",
            "Paid to Suresh", "UPI transaction ID WAPAY001122",
        ])
        self.assertEqual(amount, 150.0)
        self.assertEqual(fields["App"], "WhatsApp Pay")

    def test_supermoney(self):
        fields, amount = parse([
            "SuperMoney", "Payment Successful", "₹600.00",
            "Paid to Grocery Store", "Transaction ID SMONEY778899",
        ])
        self.assertEqual(amount, 600.0)
        self.assertEqual(fields["App"], "SuperMoney")

    def test_navi(self):
        fields, amount = parse([
            "Navi UPI", "Payment Successful", "₹450.00",
            "Paid to Electric Bill", "UTR 600988776655",
        ])
        self.assertEqual(amount, 450.0)
        self.assertEqual(fields["App"], "Navi")


class RealWorldReceiptLayoutTests(unittest.TestCase):
    """
    Regression tests mirroring three actual screenshots that surfaced parser bugs:
    Paytm "Order Successful" (merchant name introduced by a standalone "For" label, and a
    "Paid at <time>, <date>" line that a bare "paid" trigger could mistake for the name),
    PhonePe "Transaction Successful" (its own "PhonePe Transaction ID" label, and a
    "Debited From" / masked-account-number pair that must not leak into SenderBank), and
    Google Pay's transaction-detail screen (its own "Google Transaction ID" must never be
    stored as TxnID, and app detection must not be fooled by a counterparty's "PhonePe"
    mention appearing before the receipt's own "Google Pay" branding).
    """

    def test_paytm_order_successful_layout(self):
        lines = [
            "10:48", "Order Successful", "Share", "Help",
            "Amount", "₹235", "Rupees Two Hundred Thirty Five Only",
            "Bill Payments", "Split this Payment",
            "For", "Hyderabad Metro QR Tickets", "UPI ID: travel1paytm@hdfcbank",
            "View Details", "View History",
            "From", "Karnam Chandra Shekar", "UPI ID: 9885024562@ptyes",
            "State Bank Of India - 6263",
            "Paid at 08:12 AM, 02 May 2026",
            "Order ID: 26971925370", "Copy",
            "UPI Ref No 301798190819", "Copy",
            "Paytm", "Powered by UPI", "YES BANK",
        ]
        ocr_lines = make_lines(lines)
        fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
        amount = fields.pop("_amount_val")
        self.assertEqual(amount, 235.0)
        self.assertEqual(fields["App"], "Paytm")
        self.assertEqual(fields["Name"], "Hyderabad Metro QR Tickets")
        self.assertEqual(fields["UPIID"], "travel1paytm@hdfcbank")
        self.assertEqual(fields["Time"], "08:12")
        self.assertEqual(fields["Date"], "2026-05-02")
        self.assertEqual(fields["TxnID"], w.UNKNOWN)
        self.assertEqual(fields["UTR"], w.UNKNOWN)
        self.assertTrue(w.is_payment(fields, amount, ocr_lines))

    def test_phonepe_transaction_successful_layout(self):
        fields, amount = parse([
            "10:45", "Transaction Successful", "07:08 pm on 10 Jul 2026",
            "Paid to", "D LAHARI VARMA", "XXXXXX6425@ibl",
            "₹100",
            "Banking Name", "D Lahari Varma",
            "Transfer Details",
            "PhonePe Transaction ID", "T2607101908111719813488",
            "Debited From", "XXXXXXXXXXXX1058", "₹100",
            "UTR: 311460212484",
            "Send Again", "View History", "Split Expense", "Share Receipt",
            "Contact PhonePe Support",
        ])
        self.assertEqual(amount, 100.0)
        self.assertEqual(fields["App"], "PhonePe")
        self.assertEqual(fields["Name"], "D LAHARI VARMA")
        self.assertEqual(fields["TxnID"], "T2607101908111719813488")
        self.assertEqual(fields["UTR"], "311460212484")
        self.assertNotEqual(fields["TxnID"], fields["UTR"])
        # Masked account numbers are preserved exactly as a legitimate account identifier,
        # never discarded (see Bug 1/6) - just never confused with the *bank name* itself.
        self.assertEqual(fields["SenderBank"], "XXXXXXXXXXXX1058")
        self.assertEqual(fields["BankName"], w.UNKNOWN)
        self.assertEqual(fields["Date"], "2026-07-10")
        self.assertEqual(fields["Time"], "19:08")
        self.assertTrue(w.is_payment(fields, amount))

    def test_google_pay_transaction_detail_layout(self):
        fields, amount = parse([
            "10:48",
            "To D LAHARI VARMA", "₹1,000", "Pay again",
            "Completed", "19 Jul 2026, 11:06 pm",
            "Union Bank of India 1058",
            "UPI transaction ID", "620074600388",
            "To: D LAHARI VARMA",
            "PhonePe • 7416916425@ibl",
            "From: P N SRI NITHYA (Union Bank of India)",
            "Google Pay • srinithyanyapathi12@oksbi",
            "Google transaction ID", "CICAgLiky_nafw",
            "Having issues?", "Share", "Split expense",
        ])
        self.assertEqual(amount, 1000.0)
        self.assertEqual(fields["App"], "Google Pay")
        self.assertEqual(fields["Name"], "D LAHARI VARMA")
        self.assertEqual(fields["TxnID"], "620074600388")
        self.assertNotEqual(fields["TxnID"], "CICAgLiky_nafw")
        self.assertEqual(fields["UTR"], w.UNKNOWN)
        self.assertEqual(fields["Date"], "2026-07-19")
        self.assertEqual(fields["Time"], "23:06")
        self.assertTrue(w.is_payment(fields, amount))


class RealWorldReceiptLayoutTests2(unittest.TestCase):
    """
    Regression tests for a second batch of real screenshots: PhonePe INCOMING ("Received
    from <masked account>" / "Credited to <own linked account>"), Navi UPI (lowercase
    standalone "to"/"from" labels, "UPI txn ID"), and a Google Pay incoming receipt whose
    transaction-detail screen names the counterparty's app ("Payment from PhonePe") before
    its own Google Pay branding. These lock in: masked account numbers are preserved
    exactly rather than discarded (Bug 1/6); "Credited to <own account>" never becomes the
    receiver (Bug 5); Navi/Google-Pay receipts are never misclassified as NOT_PAYMENT
    (Bug 2/3/4/9); and each app's own Transaction ID label wins (Bug 8).
    """

    def _run(self, lines):
        ocr_lines = make_lines(lines)
        fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
        amount = fields.pop("_amount_val")
        return fields, amount, w.is_payment(fields, amount, ocr_lines)

    def test_phonepe_incoming_preserves_masked_account_as_name(self):
        fields, amount, payment = self._run([
            "11:25", "Transaction Successful", "11:07 pm on 09 Jan 2026",
            "Received from", "XXXXXXXX6425", "₹400",
            "Transfer Details", "PhonePe Transaction ID", "T2601092307546068337118",
            "Credited to", "G Pay • srinithyanyapathi12@oksbi", "₹400",
            "UTR: 084937066231",
            "View History", "Share Receipt", "Contact PhonePe Support",
        ])
        self.assertTrue(payment)
        self.assertEqual(amount, 400.0)
        self.assertEqual(fields["App"], "PhonePe")
        # The masked account is the only counterparty identity shown - preserved exactly,
        # never discarded, and never replaced by "G Pay - srinithyanyapathi12" (that's the
        # device owner's OWN linked account being credited, not the counterparty's name).
        self.assertEqual(fields["Name"], "XXXXXXXX6425")
        self.assertEqual(fields["TxnID"], "T2601092307546068337118")
        self.assertEqual(fields["UTR"], "084937066231")

    def test_navi_receipt_never_classified_as_not_payment(self):
        fields, amount, payment = self._run([
            "Paid securely on", "Navi UPI", "Get up to 1,000 on every payment", "1 = 1 paisa",
            "Payment successful", "to", "P N SRI NITHYA", "srinithyanyapathi12@oksbi", "₹300",
            "Paid via Navi UPI", "25 Nov 2025, 1:45 PM",
            "from", "AKUNOORU VASANTHI", "KARUR VYSA BANK - 4819",
            "UPI txn ID :", "532968607258",
        ])
        self.assertTrue(payment)
        self.assertEqual(amount, 300.0)
        self.assertEqual(fields["App"], "Navi")
        self.assertEqual(fields["Name"], "P N SRI NITHYA")
        self.assertEqual(fields["TxnID"], "532968607258")

    def test_google_pay_incoming_never_classified_as_not_payment(self):
        fields, amount, payment = self._run([
            "From A NAVEEN KUMAR", "₹500", "Payment from PhonePe", "Completed",
            "14 Apr 2026, 9:22 pm", "Union Bank of India 1058",
            "UPI transaction ID", "546669949554",
            "To: P N SRI NITHYA", "Google Pay • srinithyanyapathi12@oksbi",
            "From: A NAVEEN KUMAR", "PhonePe • 9949772773@axl",
            "Google transaction ID", "CICAgNj8i8rGOQ",
            "Having issues?", "Share",
        ])
        self.assertTrue(payment)
        self.assertEqual(amount, 500.0)
        self.assertEqual(fields["App"], "Google Pay")
        self.assertEqual(fields["Name"], "P N SRI NITHYA")
        self.assertEqual(fields["TxnID"], "546669949554")
        self.assertNotEqual(fields["TxnID"], "CICAgNj8i8rGOQ")

    def test_is_payment_two_signal_fallback_without_reference(self):
        # No recognizable ID label at all - but "Payment successful", an amount, and "Paid
        # to" together are still 3 strong signals, so this must not be rejected outright.
        ocr_lines = make_lines(["Payment successful", "Paid to Ramesh Traders", "₹250"])
        fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
        amount = fields.pop("_amount_val")
        self.assertTrue(w.is_payment(fields, amount, ocr_lines))

    def test_is_payment_still_false_for_unrelated_screenshot(self):
        # A single stray number with no payment vocabulary at all must stay NOT_PAYMENT.
        ocr_lines = make_lines(["Just a random note", "Call me at 45"])
        fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
        amount = fields.pop("_amount_val")
        self.assertFalse(w.is_payment(fields, amount, ocr_lines))


class MaskedAccountPreservationTests(unittest.TestCase):
    """Bug 1/6: masked account numbers must be preserved exactly, never discarded, expanded,
    or replaced - across every shape (X-masked, asterisk-masked, short or long)."""

    def test_masked_account_shapes_accepted_verbatim(self):
        for value in ("XXXXXX6425", "XXXXXXXX1058", "XXXX1234", "******4321"):
            with self.subTest(value=value):
                fields, _ = parse(["PhonePe", "Received from", value, "₹50", "Transaction ID TXN12345678"])
                self.assertEqual(fields["Name"], value)

    def test_masked_account_not_stripped_when_it_is_the_entire_value(self):
        # The name-cleaner's masked-account-fragment stripping (for a trailing account
        # suffix on a real name) must never blank out a value that IS entirely the mask.
        fields, _ = parse(["PhonePe", "Received from", "XXXXXXXXXXXX1058", "₹50", "Transaction ID TXN12345678"])
        self.assertEqual(fields["Name"], "XXXXXXXXXXXX1058")

    def test_masked_account_fragment_still_stripped_from_a_real_name(self):
        # Existing behavior must be unaffected: a masked account trailing a REAL name is
        # still stripped from that name (it's not itself the whole value here).
        fields, _ = parse(["PhonePe", "Paid to Ramesh Kumar XXXX1234", "₹50", "Transaction ID TXN12345678"])
        self.assertEqual(fields["Name"], "Ramesh Kumar")


class MerchantPersonAndQrPaymentTests(unittest.TestCase):
    """Coverage for merchant, person-to-person, and QR-initiated payment shapes."""

    def test_merchant_payment(self):
        fields, amount = parse(["PhonePe", "Payment Successful", "₹450.00", "Paid to Reliance Fresh", "Transaction ID TXN44556677"])
        self.assertEqual(fields["Name"], "Reliance Fresh")
        self.assertEqual(amount, 450.0)

    def test_person_to_person_payment(self):
        fields, amount = parse(["PhonePe", "Payment Successful", "₹1000.00", "Paid to D LAHARI VARMA", "Transaction ID TXN99001122"])
        self.assertEqual(fields["Name"], "D LAHARI VARMA")
        self.assertEqual(amount, 1000.0)

    def test_qr_merchant_payment(self):
        fields, amount = parse([
            "Order Successful", "Amount", "₹235", "For", "Hyderabad Metro QR Tickets",
            "UPI ID: travel1paytm@hdfcbank", "Order ID: 26971925370", "Paytm",
        ])
        self.assertEqual(fields["Name"], "Hyderabad Metro QR Tickets")
        self.assertEqual(amount, 235.0)


class TelegramSenderReceiverTests(unittest.TestCase):
    """
    The Telegram confirmation message must describe the TRANSACTION (payer/payee from the
    OCR'd receipt), never the Telegram uploader's identity - see
    resolve_transaction_parties() and build_telegram_success_message(). These tests only
    ever call the pure message-building helper, never notify_telegram_success() itself -
    this deployment has a live bot token configured in config.ini, and these tests must
    never risk sending a real network request.
    """

    def _run(self, lines):
        ocr_lines = make_lines(lines)
        fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
        amount = fields.pop("_amount_val")
        row_dict = {
            "Date": fields["Date"], "Time": fields["Time"], "Name": fields["Name"],
            "SenderBank": fields["SenderBank"], "TxnID": fields["TxnID"], "UTR": fields["UTR"],
            "Currency": fields["Currency"], "Amount": f"{amount:.2f}" if amount is not None else "",
            # Deliberately present and deliberately WRONG-looking, mirroring what
            # process_image actually puts in row_dict["Sender"] (the Telegram uploader's
            # name from the filename) - the message must never use this value.
            "Sender": "Srinithya",
        }
        sender_display, receiver_display, _ = w.resolve_transaction_parties(ocr_lines, fields)
        text = w.build_telegram_success_message(row_dict, sender_display, receiver_display)
        return text, sender_display, receiver_display

    def test_uploader_name_never_appears_as_sender(self):
        text, sender, _ = self._run([
            "PhonePe", "Received from", "XXXXXXXX6425", "₹400", "Transaction ID TXN12345678",
        ])
        self.assertNotIn("Srinithya", text)
        self.assertEqual(sender, "XXXXXXXX6425")
        self.assertIn("Sender: XXXXXXXX6425", text)

    def test_phonepe_outgoing_message(self):
        text, sender, receiver = self._run([
            "10:45", "Transaction Successful", "07:08 pm on 10 Jul 2026",
            "Paid to", "D LAHARI VARMA", "₹100",
            "PhonePe Transaction ID", "T2607101908111719813488",
            "Debited From", "XXXXXXXXXXXX1058", "₹100",
        ])
        self.assertEqual(sender, "Current User")
        self.assertEqual(receiver, "D LAHARI VARMA")
        self.assertIn("Sender: Current User", text)
        self.assertIn("Receiver: D LAHARI VARMA", text)
        self.assertNotIn("Srinithya", text)

    def test_phonepe_incoming_message(self):
        text, sender, receiver = self._run([
            "11:25", "Transaction Successful", "11:07 pm on 09 Jan 2026",
            "Received from", "XXXXXXXX6425", "₹400",
            "PhonePe Transaction ID", "T2601092307546068337118",
            "Credited to", "G Pay - srinithyanyapathi12@oksbi", "₹400",
        ])
        self.assertEqual(sender, "XXXXXXXX6425")
        self.assertIn("Sender: XXXXXXXX6425", text)
        self.assertNotIn("Srinithya", text)

    def test_google_pay_message(self):
        text, sender, receiver = self._run([
            "From A NAVEEN KUMAR", "₹500", "Payment from PhonePe", "Completed",
            "UPI transaction ID", "546669949554",
            "To: P N SRI NITHYA", "Google Pay - srinithyanyapathi12@oksbi",
            "From: A NAVEEN KUMAR", "Google transaction ID", "CICAgNj8i8rGOQ",
        ])
        self.assertEqual(sender, "A NAVEEN KUMAR")
        self.assertEqual(receiver, "P N SRI NITHYA")
        self.assertIn("Sender: A NAVEEN KUMAR", text)
        self.assertIn("Receiver: P N SRI NITHYA", text)
        self.assertNotIn("Srinithya", text)

    def test_navi_message(self):
        text, sender, receiver = self._run([
            "Navi UPI", "Payment successful", "to", "P N SRI NITHYA", "₹300",
            "Paid via Navi UPI", "from", "AKUNOORU VASANTHI",
            "UPI txn ID :", "532968607258",
        ])
        self.assertEqual(sender, "AKUNOORU VASANTHI")
        self.assertEqual(receiver, "P N SRI NITHYA")
        self.assertNotIn("Srinithya", text)

    def test_paytm_message(self):
        text, sender, receiver = self._run([
            "Order Successful", "Amount", "₹235", "For", "Hyderabad Metro QR Tickets",
            "From", "Karnam Chandra Shekar", "Order ID: 26971925370", "Paytm",
        ])
        self.assertEqual(sender, "Karnam Chandra Shekar")
        self.assertEqual(receiver, "Hyderabad Metro QR Tickets")
        self.assertNotIn("Srinithya", text)

    def test_merchant_payment_message(self):
        text, sender, receiver = self._run([
            "PhonePe", "Payment Successful", "₹450.00", "Paid to Reliance Fresh", "Transaction ID TXN44556677",
        ])
        self.assertEqual(receiver, "Reliance Fresh")
        self.assertEqual(sender, "Current User")
        self.assertIn("Sender: Current User", text)
        self.assertNotIn("Srinithya", text)

    def test_qr_payment_message(self):
        text, sender, receiver = self._run([
            "Order Successful", "Amount", "₹235", "For", "Hyderabad Metro QR Tickets",
            "UPI ID: travel1paytm@hdfcbank", "Order ID: 26971925370", "Paytm",
        ])
        self.assertEqual(receiver, "Hyderabad Metro QR Tickets")
        self.assertNotIn("Srinithya", text)

    def test_masked_account_only_receipt_shows_sender_unknown_never_uploader(self):
        # No sender identity of any kind is extractable - must show Unknown, not "Srinithya".
        text, sender, receiver = self._run([
            "PhonePe", "Payment Successful", "₹250.00", "Paid to Ramesh Traders", "Transaction ID TXN99988877",
        ])
        self.assertEqual(sender, "Current User")
        self.assertIn("Sender: Current User", text)
        self.assertNotIn("Srinithya", text)

    def test_notify_telegram_success_never_reads_row_dict_sender_key(self):
        # Direct guard against regressing back to row_dict.get("Sender") (the uploader name)
        # even in the build-message helper's own fallback path (no explicit sender_display).
        row_dict = {
            "Date": "2026-01-01", "Time": "10:00", "Name": "Some Merchant",
            "SenderBank": w.UNKNOWN, "TxnID": "TXN1", "UTR": w.UNKNOWN,
            "Currency": "Rs", "Amount": "10.00", "Sender": "Srinithya",
        }
        text = w.build_telegram_success_message(row_dict)
        self.assertNotIn("Srinithya", text)
        self.assertIn("Sender: Unknown", text)
        self.assertIn("Receiver: Some Merchant", text)


# Real-world-representative OCR line sets spanning every app/layout covered elsewhere in
# this suite (PhonePe outgoing/incoming, Google Pay, Navi, Paytm/merchant/QR) - reused by
# PartyCollisionInvariantTests to assert the Sender != Receiver invariant broadly, not just
# for one hand-picked new case.
PARTY_RESOLUTION_SCENARIOS = [
    ("phonepe_outgoing", [
        "10:45", "Transaction Successful", "07:08 pm on 10 Jul 2026",
        "Paid to", "D LAHARI VARMA", "₹100",
        "PhonePe Transaction ID", "T2607101908111719813488",
        "Debited From", "XXXXXXXXXXXX1058", "₹100",
    ]),
    ("phonepe_incoming", [
        "11:25", "Transaction Successful", "11:07 pm on 09 Jan 2026",
        "Received from", "XXXXXXXX6425", "₹400",
        "PhonePe Transaction ID", "T2601092307546068337118",
        "Credited to", "G Pay - srinithyanyapathi12@oksbi", "₹400",
    ]),
    ("google_pay", [
        "From A NAVEEN KUMAR", "₹500", "Payment from PhonePe", "Completed",
        "UPI transaction ID", "546669949554",
        "To: P N SRI NITHYA", "Google Pay - srinithyanyapathi12@oksbi",
        "From: A NAVEEN KUMAR", "Google transaction ID", "CICAgNj8i8rGOQ",
    ]),
    ("navi", [
        "Navi UPI", "Payment successful", "to", "P N SRI NITHYA", "₹300",
        "Paid via Navi UPI", "from", "AKUNOORU VASANTHI",
        "UPI txn ID :", "532968607258",
    ]),
    ("paytm_merchant_qr", [
        "Order Successful", "Amount", "₹235", "For", "Hyderabad Metro QR Tickets",
        "From", "Karnam Chandra Shekar", "Order ID: 26971925370", "Paytm",
    ]),
    ("merchant_no_sender_shown", [
        "PhonePe", "Payment Successful", "₹450.00", "Paid to Reliance Fresh", "Transaction ID TXN44556677",
    ]),
    ("masked_account_only_receipt", [
        "PhonePe", "Payment Successful", "₹250.00", "Paid to Ramesh Traders", "Transaction ID TXN99988877",
    ]),
    # The garbled real production failure (Failure B) - the collision case itself.
    ("garbled_receipt_collision_case", [
        "Transaction Successful", "05:58 pm on 19 Jun 2026",
        "Received from", "XXXXXXXX3759",
    ]),
]


class PartyCollisionInvariantTests(unittest.TestCase):
    """
    Part 3 regression: Sender and Receiver must never be reported as the identical
    identity. Failure B (a real production screenshot, see ocr_text/
    TG_20260721_140401_91_Srinithya.txt) resolved BOTH to "XXXXXXXX3759" because
    "Received from" fed the sender anchor in resolve_transaction_parties() AND
    fields["Name"] (itself resolved via the same "received from" strong trigger) fed the
    receiver fallback - two different-looking code paths silently sharing one anchor.
    """

    def test_incoming_sender_and_receiver_are_never_identical(self):
        # The exact reported regression, reproduced from the real (garbled) production OCR
        # text - only the lines that actually survived OCR are used here.
        ocr_lines = make_lines([
            "Transaction Successful", "05:58 pm on 19 Jun 2026",
            "Received from", "XXXXXXXX3759", "₹60",
            "Transfer Details", "PhonePe Transaction ID", "T2606191758411981446763",
            "Credited to", "G Pay • srinithyanyapathi12@oksbi", "₹60",
            "UTR: 772284204697",
        ])
        fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
        sender, receiver, collision = w.resolve_transaction_parties(ocr_lines, fields)
        self.assertNotEqual(sender, receiver)
        self.assertEqual(sender, "XXXXXXXX3759")

    def test_garbled_receipt_collision_resolved_to_unknown_receiver(self):
        # The REAL production OCR text (garbled beyond recognition past "Received from
        # XXXXXXXX3759") - "Credited to" never survived OCR at all, so the only way the old
        # code could have produced a receiver was by reusing the sender's own anchor.
        ocr_lines = make_lines([
            "Transaction Successful", "05:58 pm on 19 Jun 2026",
            "Received from", "XXXXXXXX3759",
        ])
        fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
        sender, receiver, collision = w.resolve_transaction_parties(ocr_lines, fields)
        self.assertEqual(sender, "XXXXXXXX3759")
        self.assertEqual(receiver, w.UNKNOWN)
        self.assertTrue(collision)

    def test_party_collision_guard_direct(self):
        self.assertEqual(w._apply_party_collision_guard("X", "X"), ("X", w.UNKNOWN, True))
        self.assertEqual(w._apply_party_collision_guard("A", "B"), ("A", "B", False))
        self.assertEqual(w._apply_party_collision_guard(w.UNKNOWN, w.UNKNOWN), (w.UNKNOWN, w.UNKNOWN, False))

    def test_sender_never_equals_receiver_across_every_known_layout(self):
        # General invariant, applied across every app/layout scenario used elsewhere in
        # this suite - not just the one new collision case.
        for name, lines in PARTY_RESOLUTION_SCENARIOS:
            with self.subTest(scenario=name):
                ocr_lines = make_lines(lines)
                fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
                sender, receiver, collision = w.resolve_transaction_parties(ocr_lines, fields)
                if sender != w.UNKNOWN and receiver != w.UNKNOWN:
                    self.assertNotEqual(sender, receiver, f"{name}: sender and receiver both resolved to '{sender}'")


class PaytmForReceiverRobustnessTests(unittest.TestCase):
    """
    OCR doesn't always split Paytm's "For" label and the (often word-wrapped) merchant
    heading the same way every time - these lock in every shape observed/plausible so the
    historical "receiver became the payment timestamp" bug can't resurface under any of them.
    """

    def _paytm_lines(self, *lines):
        return w.parse_transaction_fields(make_lines(list(lines) + [
            "From", "Karnam Chandra Shekar", "Paid at 08:12 AM, 02 May 2026",
            "Order ID 26971925370", "UPI Ref No 301798190819", "Paytm",
        ]), "t.jpg")

    def test_for_and_merchant_on_separate_lines(self):
        fields = self._paytm_lines("For", "Hyderabad Metro QR Tickets")
        fields.pop("_amount_val")
        self.assertEqual(fields["Name"], "Hyderabad Metro QR Tickets")

    def test_for_merged_onto_same_line_as_wrapped_heading(self):
        # OCR sometimes keeps "For" on the same detection as the start of the heading below it
        fields = self._paytm_lines("For Hyderabad Metro QR", "Tickets")
        fields.pop("_amount_val")
        self.assertEqual(fields["Name"], "Hyderabad Metro QR Tickets")

    def test_merchant_heading_wraps_across_two_lines(self):
        fields = self._paytm_lines("For", "Hyderabad Metro QR", "Tickets", "UPI ID: travel1paytm@hdfcbank")
        fields.pop("_amount_val")
        self.assertEqual(fields["Name"], "Hyderabad Metro QR Tickets")

    def test_receiver_never_becomes_the_timestamp(self):
        for variant in (
            ("For", "Hyderabad Metro QR Tickets"),
            ("For Hyderabad Metro QR", "Tickets"),
        ):
            fields = self._paytm_lines(*variant)
            fields.pop("_amount_val")
            self.assertNotIn("AM", fields["Name"])
            self.assertNotIn("PM", fields["Name"])
            self.assertNotIn("08:12", fields["Name"])
            self.assertNotIn("2026", fields["Name"])

    def test_bare_paid_trigger_never_matches_paid_at(self):
        # No "For"/"Paid to" label at all - the bare "paid" weak trigger must not fall
        # through to "Paid at 08:12 AM, 02 May 2026" and must yield Unknown instead.
        fields = w.parse_transaction_fields(make_lines([
            "Order Successful", "₹235",
            "Paid at 08:12 AM, 02 May 2026",
            "Order ID 26971925370", "UPI Ref No 301798190819", "Paytm",
        ]), "t.jpg")
        fields.pop("_amount_val")
        self.assertEqual(fields["Name"], w.UNKNOWN)

    def test_receiver_candidate_that_is_actually_another_field_label_rejected(self):
        self.assertFalse(w.extract_receiver_name(make_lines([
            "Beneficiary Order ID 123456",
        ]))[0])
        self.assertTrue(w._looks_like_other_field_label("Order ID 123456"))
        self.assertTrue(w._looks_like_other_field_label("UPI Ref No 123456"))


class MissingFieldTests(unittest.TestCase):
    def test_missing_transaction_id_falls_back_to_utr(self):
        fields, amount = parse([
            "Google Pay", "Completed", "Rs. 500", "To Jane Smith",
            "Bank Reference Number 987654321098",
        ])
        self.assertEqual(fields["TxnID"], w.UNKNOWN)
        self.assertEqual(fields["UTR"], "987654321098")
        self.assertEqual(fields["TxnIDType"], "UTR")

    def test_missing_utr_keeps_transaction_id(self):
        fields, amount = parse([
            "PhonePe", "Payment Successful", "₹100.00",
            "Transaction ID TXN12345678",
        ])
        self.assertEqual(fields["UTR"], w.UNKNOWN)
        self.assertEqual(fields["TxnID"], "TXN12345678")

    def test_neither_id_present_is_not_a_payment(self):
        # Part 6: must actually call is_payment() - not just recompute has_reference
        # inline and assert on that, which never exercises is_payment() itself at all.
        lines = make_lines(["Some Random App", "Amount 45.00"])
        fields = w.parse_transaction_fields(lines, "t.jpg")
        amount = fields.pop("_amount_val")
        self.assertFalse(w.is_payment(fields, amount, lines))


class TransactionIdUtrSeparationTests(unittest.TestCase):
    """The core historical bug: UTR must never leak into Transaction ID or vice versa."""

    def test_utr_never_copied_into_transaction_id(self):
        fields, _ = parse([
            "PhonePe", "₹100.00", "UTR 302012345678",
        ])
        self.assertEqual(fields["UTR"], "302012345678")
        self.assertEqual(fields["TxnID"], w.UNKNOWN)

    def test_transaction_id_never_copied_into_utr(self):
        fields, _ = parse([
            "PhonePe", "₹100.00", "Transaction ID TXN998877",
        ])
        self.assertEqual(fields["TxnID"], "TXN998877")
        self.assertEqual(fields["UTR"], w.UNKNOWN)


class TxnIdLabelMatchingTests(unittest.TestCase):
    """
    Part 4: Transaction-ID label matching must tolerate brand prefixes, hold to an explicit
    preference order when multiple ID-shaped labels appear on one receipt, and work whether
    the label and its value share a line or are split across two - confirmed here against
    real production OCR text (ocr_text/TG_20260721_130954_84_Srinithya.txt), where "UPI
    transaction ID" / "207659623852" are split label-then-value on two separate lines.
    """

    def test_brand_prefixed_labels_all_match(self):
        for label, value, app in (
            ("PhonePe Transaction ID", "T2607101908111719813488", "PhonePe"),
            ("Google transaction ID", "CICAgLiky_nafw", "Google Pay"),  # never stored as TxnID - see below
            ("UPI transaction ID", "620074600388", "Google Pay"),
            ("UPI txn ID", "532968607258", "Google Pay"),
            ("Bank Transaction ID", "BNKTXN99887766", "Google Pay"),
        ):
            with self.subTest(label=label):
                fields, _ = parse([app, "Payment Successful", "₹100", label, value])
                if label.lower() == "google transaction id":
                    self.assertNotEqual(fields["TxnID"], value)
                else:
                    self.assertEqual(fields["TxnID"], value)

    def test_label_and_value_on_separate_lines(self):
        fields, _ = parse(["Google Pay", "Payment successful", "₹100", "UPI transaction ID", "207659623852"])
        self.assertEqual(fields["TxnID"], "207659623852")

    def test_label_and_value_merged_on_same_line(self):
        fields, _ = parse(["PhonePe", "Payment Successful", "₹100", "PhonePe Transaction ID T2607101908111719813488"])
        self.assertEqual(fields["TxnID"], "T2607101908111719813488")

    def test_preference_order_app_specific_label_wins_over_generic(self):
        # Both an app-specific AND a generic "Transaction ID" phrase appear - the
        # app-specific one must win, per APP_TRANSACTION_ID_ALIASES priority.
        fields, _ = parse([
            "PhonePe", "Payment Successful", "₹100",
            "Transaction ID GENERIC000001",
            "PhonePe Transaction ID T2607101908111719813488",
        ])
        self.assertEqual(fields["TxnID"], "T2607101908111719813488")

    def test_google_transaction_id_never_txnid_even_when_only_id_present(self):
        fields, _ = parse(["Google Pay", "Payment successful", "₹100", "Google transaction ID CICAgLiky_nafw"])
        self.assertEqual(fields["TxnID"], w.UNKNOWN)

    def test_utr_and_reference_labels_never_become_txnid(self):
        fields, _ = parse(["PhonePe", "₹100", "UPI Ref No 301798190819"])
        self.assertEqual(fields["UTR"], "301798190819")
        self.assertEqual(fields["TxnID"], w.UNKNOWN)

    def test_real_gpay_fixture_txnid_matches_split_label(self):
        # Direct regression for Failure A - confirms this already worked before Part 4,
        # and must keep working: "UPI transaction ID" / "207659623852" split across lines.
        ocr_lines = make_lines([
            "From YELAGANDULA VAMSHIKA", "100", "Payment from PhonePe", "Completed",
            "UPI transaction ID", "207659623852",
            "To: P N SRI NITHYA", "Google Pay - srinithyanyapathi12@oksbi",
            "Google transaction ID", "CICAgNiDyp-UQg",
        ])
        fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
        self.assertEqual(fields["TxnID"], "207659623852")
        self.assertNotEqual(fields["TxnID"], "CICAgNiDyp-UQg")


class CroppedAndPartialTests(unittest.TestCase):
    def test_cropped_receipt_returns_unknown_for_missing_fields_only(self):
        # Only amount + UTR visible - as if the top/bottom of the receipt was cropped off
        fields, amount = parse(["₹250.00", "UTR 302099887766"])
        self.assertEqual(amount, 250.0)
        self.assertEqual(fields["UTR"], "302099887766")
        self.assertEqual(fields["Name"], w.UNKNOWN)
        self.assertEqual(fields["Date"], w.UNKNOWN)
        self.assertEqual(fields["App"], w.UNKNOWN)

    def test_near_empty_ocr_does_not_crash(self):
        fields, amount = parse([])
        self.assertIsNone(amount)
        self.assertEqual(fields["Name"], w.UNKNOWN)

    def test_partial_ocr_failure_garbled_lines_no_crash(self):
        # Simulates OCR mangling several lines into noise - must degrade to Unknown, not crash
        fields, amount = parse(["###@@@", "??!!", "PhonePe", "₹100.00", "%%%%"])
        self.assertEqual(amount, 100.0)
        self.assertEqual(fields["TxnID"], w.UNKNOWN)


class TimestampPriorityTests(unittest.TestCase):
    def test_status_bar_clock_never_used(self):
        fields, _ = parse(
            ["23:58", "100%", "5G", "PhonePe", "₹100.00", "Transaction ID TXN1122334455"],
            tops=[5, 20, 35, 100, 150, 200],
        )
        self.assertEqual(fields["Time"], w.UNKNOWN)

    def test_payment_completed_beats_other_timestamps(self):
        fields, _ = parse([
            "PhonePe", "₹100.00", "Transaction ID TXN1122334455",
            "Receipt generated on 20 Jul 2026, 06:00 AM",
            "Payment completed 20 Jul 2026, 07:32 PM",
        ])
        self.assertEqual(fields["Time"], "19:32")

    def test_chat_notification_timestamp_ignored(self):
        fields, _ = parse([
            "WhatsApp Pay", "Delivered 07:00 AM",
            "Payment completed", "₹100.00", "Paid on 20 Jul 2026, 08:15 PM",
            "UTR 302011223344",
        ])
        self.assertEqual(fields["Time"], "20:15")


class AmountValidationTests(unittest.TestCase):
    def test_cashback_banner_ignored(self):
        fields, amount = parse([
            "PhonePe", "Cashback Rs. 20 credited", "Paid to Store XYZ",
            "Amount Paid Rs. 799.00", "Transaction ID TX99988877",
        ])
        self.assertEqual(amount, 799.0)

    def test_prefers_amount_paid_over_balance_and_gst(self):
        fields, amount = parse([
            "PhonePe", "Payment Successful",
            "Available Balance Rs. 4,999.00",
            "GST Rs. 18.00",
            "Amount Paid Rs. 799.00",
            "Transaction ID TXN55566677",
        ])
        self.assertEqual(amount, 799.0)

    def test_wallet_balance_and_processing_fee_ignored(self):
        fields, amount = parse([
            "Paytm", "Wallet Balance Rs. 1,200.00", "Processing Fee Rs. 5.00",
            "Paid Rs. 250.00", "Txn ID PTMTXN001122",
        ])
        self.assertEqual(amount, 250.0)


class AmountNoneSafetyRegressionTests(unittest.TestCase):
    """
    Regression coverage for a crash: 'TypeError: '>' not supported between instances of
    NoneType and float' at 'if amount_val > HIGH_VALUE_THRESHOLD' in process_image().

    Root cause 1 (the actual data-loss bug): extract_amount()'s exclude_idx (lines already
    consumed as Transaction ID/UTR/Reference Number) excluded the ENTIRE line, including a
    currency-marked amount that happened to be OCR-merged onto the same physical line as a
    reference ID (e.g. "Transaction ID TXN123456 Rs.500") - silently turning a real,
    clearly-marked amount into None even though it was genuinely present in the OCR text.

    Root cause 2 (the crash site itself): is_payment()'s multi-signal fallback (added for
    Navi/Google Pay classification robustness) can legitimately return True even when
    amount_val is None (e.g. a receipt with a status phrase + reference ID but no
    recognizable amount) - process_image()'s flag-building and CSV row construction still
    assumed "is_payment() True" implied "amount_val is not None", which is no longer true.

    Both are fixed at the root (extract_amount's exclusion narrowed to only the weaker
    bare-number fallback; process_image's None-handling made explicit with a
    "missing_amount" flag) - the None-safety on the comparison itself is defense in depth,
    not the primary fix, per the requirement that a genuinely-present OCR amount must always
    convert to a valid float.
    """

    def test_valid_amount_235(self):
        _, amount = parse(["PhonePe", "Payment Successful", "₹235", "Transaction ID TXN12345678"])
        self.assertEqual(amount, 235.0)

    def test_valid_amount_with_comma_1000(self):
        _, amount = parse(["PhonePe", "Payment Successful", "₹1,000", "Transaction ID TXN12345678"])
        self.assertEqual(amount, 1000.0)

    def test_valid_amount_with_comma_25000(self):
        _, amount = parse(["PhonePe", "Payment Successful", "₹25,000", "Transaction ID TXN12345678"])
        self.assertEqual(amount, 25000.0)

    def test_valid_amount_indian_grouping_with_decimal_125000_50(self):
        _, amount = parse(["PhonePe", "Payment Successful", "₹1,25,000.50", "Transaction ID TXN12345678"])
        self.assertEqual(amount, 125000.50)

    def test_amount_with_decimal_only(self):
        _, amount = parse(["PhonePe", "Payment Successful", "₹799.00", "Transaction ID TXN12345678"])
        self.assertEqual(amount, 799.0)

    def test_amount_merged_onto_same_line_as_consumed_transaction_id(self):
        # Root cause 1: a currency-marked amount must survive even when OCR merges it onto
        # the same physical line as an already-claimed Transaction ID.
        fields, amount = parse(["PhonePe", "Payment Successful", "Transaction ID TXN123456 Rs.500"])
        self.assertEqual(amount, 500.0)
        self.assertEqual(fields["TxnID"], "TXN123456")

    def test_amount_merged_onto_same_line_as_consumed_utr(self):
        fields, amount = parse(["PhonePe", "Payment Successful", "UTR 302012345678 Rs.999.00"])
        self.assertEqual(amount, 999.0)
        self.assertEqual(fields["UTR"], "302012345678")

    def test_ocr_with_no_amount_at_all_returns_none_not_crash(self):
        fields, amount = parse(["PhonePe", "Payment Successful", "Transaction ID TXN12345678"])
        self.assertIsNone(amount)
        self.assertEqual(fields["Currency"], w.UNKNOWN)

    def test_empty_ocr_returns_none_not_crash(self):
        fields, amount = parse([])
        self.assertIsNone(amount)

    def test_malformed_amount_no_digits_after_currency_symbol(self):
        fields, amount = parse(["PhonePe", "Payment Successful", "Rs.", "Transaction ID TXN12345678"])
        self.assertIsNone(amount)

    def test_low_confidence_amount_discarded_to_none_not_crash(self):
        # A bare number with no currency marker anywhere nearby, AND not positioned next to
        # any payment-status line (see Part 5's last-resort tier in ParserRegressionBatch3Tests
        # for the near-status case), never becomes a candidate - must resolve to None, not
        # crash later.
        fields, amount = parse(["PhonePe", "500", "filler line", "filler line", "Transaction ID TXN12345678"])
        self.assertIsNone(amount)

    def test_is_payment_true_with_none_amount_never_crashes_high_value_comparison(self):
        # Reproduces the exact reported crash scenario end to end: is_payment() fires via
        # its 2-signal fallback (Status + reference, no amount at all) while amount_val is
        # still None - the HIGH_VALUE_THRESHOLD comparison and CSV Amount formatting that
        # process_image() performs next must both handle this safely, never raise TypeError.
        ocr_lines = make_lines(["PhonePe", "Payment Successful", "Paid to Ramesh Traders", "Transaction ID TXN99988877"])
        fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
        amount_val = fields.pop("_amount_val")
        self.assertIsNone(amount_val)
        self.assertTrue(w.is_payment(fields, amount_val, ocr_lines))
        try:
            flagged_high_value = amount_val is not None and amount_val > w.HIGH_VALUE_THRESHOLD
            amount_field = f"{amount_val:.2f}" if amount_val is not None else w.UNKNOWN
        except TypeError:
            self.fail("None-safe amount comparison/formatting raised TypeError")
        self.assertFalse(flagged_high_value)
        self.assertEqual(amount_field, w.UNKNOWN)

    def test_high_value_flag_still_fires_for_valid_amount_above_threshold(self):
        fields, amount = parse(["PhonePe", "Payment Successful", "₹15,000", "Transaction ID TXN12345678"])
        self.assertEqual(amount, 15000.0)
        self.assertGreater(amount, w.HIGH_VALUE_THRESHOLD)

    def test_high_value_flag_does_not_fire_for_none_amount(self):
        # None-safety check across the whole project (requirement 8): the only amount_val
        # comparison site left in watch_ocr.py must never evaluate `None > float`.
        ocr_lines = make_lines(["PhonePe", "Payment Successful", "Paid to X", "Transaction ID TXN00000001"])
        fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
        amount_val = fields.pop("_amount_val")
        self.assertIsNone(amount_val)
        # This is exactly the guarded expression now used in process_image().
        self.assertFalse(amount_val is not None and amount_val > w.HIGH_VALUE_THRESHOLD)


class ParserRegressionBatch3Tests(unittest.TestCase):
    """
    Regression coverage for three real parser bugs:

    Bug 1 - a Google Pay receipt's primary amount ("₹70") went missing (Amount: Unknown)
    when OCR detected the rupee symbol as its own separate line from the digits ("₹" then
    "70" as two adjacent detections) - extract_amount() never bridged that split.

    Bug 2 - an outgoing PhonePe receipt's sender became the single letter "S" - a stray
    OCR fragment (e.g. an avatar-circle initial) landing directly between the "Debited
    from" label and its real masked-account value was accepted with no minimum-content
    check at all.

    Bug 3 - a PhonePe receipt's real amount (₹1,000) was overridden by ₹5,000 from an
    unrelated "Enjoy seamless and safer payments up to ₹5,000" fingerprint-enrollment
    promo line. This was NOT cross-image state leakage - a full audit of watch_ocr.py
    found zero `global` statements, zero mutable default arguments, and zero module-level
    mutable caches; every candidate list is a fresh local built from that call's own
    ocr_lines. It was a same-image ranking bug: both lines were currency-marked with an
    identical score, and the promo line's larger number won the largest-value tie-break.
    Fixed by excluding "up to"/"limit" phrasing from amount candidates entirely, plus a
    status/label-proximity tie-breaker for defense in depth.
    """

    # --- Bug 1: Google Pay ₹70 ---

    def test_google_pay_amount_70_rupee_symbol_split_onto_own_line(self):
        fields, amount = parse(["Google Pay", "Payment successful", "₹", "70", "Paid to Merchant", "Transaction ID TXN0000000001"])
        self.assertEqual(amount, 70.0)
        self.assertEqual(fields["Currency"], "₹")

    def test_amount_still_works_when_rupee_symbol_not_split(self):
        _, amount = parse(["Google Pay", "Payment successful", "₹70", "Paid to Merchant", "Transaction ID TXN0000000001"])
        self.assertEqual(amount, 70.0)

    def test_standalone_amount_near_status_recovered_when_no_rupee_marker_anywhere(self):
        # Part 5 / Failure A: the rupee glyph was dropped by OCR entirely (not merely
        # split onto its own line) - a standalone bare number immediately next to a
        # payment-status line is still recovered as a low-confidence last resort.
        _, amount = parse(["Google Pay", "Payment successful", "100", "Paid to Merchant", "Transaction ID TXN0000000001"])
        self.assertEqual(amount, 100.0)

    def test_real_gpay_100_fixture_no_rupee_symbol_anywhere(self):
        # Direct regression against the real production OCR text for Failure A.
        ocr_lines = make_lines([
            "From YELAGANDULA VAMSHIKA", "100", "Payment from PhonePe", "Completed",
            "28 Jun 2026, 11:50 am", "UPI transaction ID", "207659623852",
            "To: P N SRI NITHYA", "Google Pay - srinithyanyapathi12@oksbi",
        ])
        fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
        self.assertEqual(fields["_amount_val"], 100.0)

    def test_bare_number_not_near_status_and_no_marker_stays_none(self):
        # The last-resort tier must never fire for a bare number that ISN'T positioned
        # next to a status line - this is what keeps it from guessing on random screenshots.
        _, amount = parse(["Some Random App", "100", "filler", "filler", "Transaction ID TXN0000000001"])
        self.assertIsNone(amount)

    def test_bare_number_embedded_in_longer_line_near_status_not_recovered(self):
        # The last-resort tier only accepts a line that IS just the number - never a number
        # embedded within other text (a phone number, an OTP, part of a sentence).
        _, amount = parse(["Payment successful", "Call support at 100", "Transaction ID TXN0000000001"])
        self.assertIsNone(amount)

    def test_currency_marked_amount_still_beats_standalone_near_status_fallback(self):
        # The last-resort tier must never outrank a real currency-marked amount elsewhere
        # on the same receipt - it only ever fires when NO candidates exist at all.
        _, amount = parse(["Payment successful", "999", "Amount Paid ₹250", "Transaction ID TXN0000000001"])
        self.assertEqual(amount, 250.0)

    def test_rupee_symbol_split_bridges_only_adjacent_lines(self):
        # A rupee-symbol-only line two rows away must NOT bridge to an unrelated bare
        # number - only immediately adjacent lines qualify. "500" (3 digits) would
        # otherwise be a perfectly plausible amount if bridging were unbounded. No status
        # line nearby either, so Part 5's last-resort near-status tier can't confound this.
        _, amount = parse(["Google Pay", "₹", "some unrelated filler line", "500", "Transaction ID TXN0000000001"])
        self.assertIsNone(amount)

    # --- Bug 2: PhonePe sender from masked account, never a fragment ---

    def test_phonepe_sender_skips_stray_single_letter_fragment(self):
        ocr_lines = make_lines([
            "PhonePe", "Transaction Successful", "Paid to", "D LAHARI VARMA", "₹100",
            "PhonePe Transaction ID", "TXN1234567890",
            "Debited from", "S", "XXXXXXXXXXXX1058",
        ])
        fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
        sender, receiver, collision = w.resolve_transaction_parties(ocr_lines, fields)
        self.assertEqual(fields["SenderBank"], w.UNKNOWN)
        self.assertEqual(sender, "Current User")
        self.assertEqual(receiver, "D LAHARI VARMA")
        self.assertFalse(collision)

    def test_phonepe_sender_masked_account_no_stray_fragment(self):
        ocr_lines = make_lines([
            "PhonePe", "Transaction Successful", "Paid to", "D LAHARI VARMA", "₹100",
            "PhonePe Transaction ID", "TXN1234567890",
            "Debited from", "XXXXXXXXXXXX1058",
        ])
        fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
        sender, _, _ = w.resolve_transaction_parties(ocr_lines, fields)
        self.assertEqual(fields["SenderBank"], "XXXXXXXXXXXX1058")
        self.assertEqual(sender, "Current User")

    def test_single_letter_never_accepted_as_party_identity(self):
        self.assertFalse(w._party_validator("S"))
        self.assertFalse(w._party_validator("A"))

    def test_two_word_name_accepted_as_party_identity(self):
        self.assertTrue(w._party_validator("Karnam Chandra"))

    def test_masked_account_accepted_as_party_identity_even_as_single_token(self):
        self.assertTrue(w._party_validator("XXXXXXXX6425"))

    # --- Bug 3: PhonePe ₹1000, not the ₹5000 promo limit ---

    def test_phonepe_real_amount_not_overridden_by_fingerprint_limit_promo(self):
        _, amount = parse([
            "PhonePe", "Transaction Successful", "Paid to D LAHARI VARMA", "₹1,000",
            "PhonePe Transaction ID", "TXN1234567890",
            "Pay securely with fingerprint",
            "Enjoy seamless and safer payments up to ₹5,000",
            "Activate Now",
        ])
        self.assertEqual(amount, 1000.0)

    def test_get_up_to_cashback_style_limit_also_excluded(self):
        _, amount = parse([
            "Navi UPI", "Payment successful", "Get up to ₹2,000 cashback", "₹500",
            "Transaction ID TXN0000000002",
        ])
        self.assertEqual(amount, 500.0)

    # --- Multiple currency values / primary-amount disambiguation ---

    def test_multiple_currency_values_prefers_amount_paid_wording(self):
        _, amount = parse([
            "PhonePe", "Payment Successful",
            "Available Balance Rs. 9,999.00",
            "Amount Paid Rs. 799.00",
            "Card limit Rs. 50,000.00",
            "Transaction ID TXN55566677",
        ])
        self.assertEqual(amount, 799.0)

    def test_multiple_plain_currency_amounts_prefers_one_near_status(self):
        # Two equally currency-marked, equally-unlabeled amounts - the one near the
        # "Payment Successful" status line must win the tie-break, not an arbitrary one
        # positioned elsewhere (e.g. inside an unrelated suggested-amount row).
        _, amount = parse([
            "PhonePe", "Send Again ₹2,500", "filler line 1", "filler line 2", "filler line 3",
            "Payment Successful", "₹300", "Transaction ID TXN99998888",
        ])
        self.assertEqual(amount, 300.0)

    # --- Statelessness across sequential images ---

    def test_previous_image_amount_not_reused_by_next_image(self):
        r1 = w.parse_transaction_fields(make_lines(["PhonePe", "Payment Successful", "₹5000", "Transaction ID AAAAAAAAAAAA"]), "img1.jpg")
        r2 = w.parse_transaction_fields(make_lines(["PhonePe", "Payment Successful", "₹1000", "Transaction ID BBBBBBBBBBBB"]), "img2.jpg")
        self.assertEqual(r1["_amount_val"], 5000.0)
        self.assertEqual(r2["_amount_val"], 1000.0)
        self.assertNotEqual(r2["_amount_val"], r1["_amount_val"])

    def test_sequential_processing_of_five_different_screenshots_stays_isolated(self):
        expected = [235.0, 1000.0, 25000.0, 70.0, None]
        images = [
            ["Paytm", "For", "Merchant", "₹235", "Order ID: 12345678"],
            ["PhonePe", "Payment Successful", "₹1,000", "Transaction ID TXN11111111"],
            ["PhonePe", "Payment Successful", "₹25,000", "Transaction ID TXN22222222"],
            ["Google Pay", "Payment successful", "₹", "70", "Transaction ID TXN33333333"],
            ["PhonePe", "Payment Successful", "Transaction ID TXN44444444"],  # no amount at all
        ]
        for lines, exp in zip(images, expected):
            fields = w.parse_transaction_fields(make_lines(lines), "seq.jpg")
            self.assertEqual(fields["_amount_val"], exp)

    def test_no_stale_state_when_processing_same_amount_value_repeatedly(self):
        # Guards against any future accidental caching keyed by amount value itself.
        for _ in range(3):
            fields = w.parse_transaction_fields(make_lines(["PhonePe", "Payment Successful", "₹1,000", "Transaction ID TXN11111111"]), "repeat.jpg")
            self.assertEqual(fields["_amount_val"], 1000.0)
        fields_other = w.parse_transaction_fields(make_lines(["PhonePe", "Payment Successful", "₹2,000", "Transaction ID TXN22222222"]), "other.jpg")
        self.assertEqual(fields_other["_amount_val"], 2000.0)

    def test_no_global_or_cached_state_exists_in_module(self):
        """
        Part 6: structural guard via AST inspection, not a hand-picked name grep (the
        original version of this test only checked for two specific names -
        "_amount_cache"/"_last_amount" - and would have passed even if a bug introduced a
        differently-named global cache). Two checks, both over the actual parsed syntax
        tree of watch_ocr.py:
          1. No `global` statement exists anywhere in the module.
          2. No module-level dict/list/set literal (PAYEE_STRONG_TRIGGERS, APP_BRANDS, ...)
             is ever mutated in place anywhere else in the module (.append/.update/.add/...
             or subscript assignment) - every one of them is a read-only configuration
             table, never a runtime cache.
        The real proof that nothing leaks between images is the sequential-processing
        tests elsewhere in this class; this test proves WHY that holds structurally.
        """
        import inspect
        source = inspect.getsource(w)
        tree = ast.parse(source)

        global_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Global)]
        self.assertEqual(global_nodes, [], f"Found global statement(s) naming: {[n.names for n in global_nodes]}")

        mutable_literal_types = (ast.Dict, ast.List, ast.Set, ast.DictComp, ast.ListComp, ast.SetComp)
        module_level_mutable_names = {
            target.id
            for node in tree.body
            if isinstance(node, ast.Assign) and isinstance(node.value, mutable_literal_types)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        self.assertTrue(module_level_mutable_names, "sanity check: expected to find config tables like PAYEE_STRONG_TRIGGERS")

        mutating_methods = {"append", "update", "add", "extend", "pop", "clear", "insert", "remove", "discard", "popitem"}
        offenders = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in mutating_methods
                and isinstance(node.func.value, ast.Name) and node.func.value.id in module_level_mutable_names
            ):
                offenders.append((node.func.value.id, node.func.attr, node.lineno))
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id in module_level_mutable_names:
                        offenders.append((target.value.id, "subscript-assignment", node.lineno))

        self.assertEqual(offenders, [], f"Module-level mutable container(s) mutated in place: {offenders}")


class PromoAndFooterAmountTests(unittest.TestCase):
    """
    Part 4/5: promo-banner exclusion (adjacent-line wrap, block-start markers, footer-
    position), repetition confirmation, the zero-result fallback that must never turn a
    real present amount into Unknown just because it shares vocabulary with a promo
    banner, and the two last-resort recovery signals from Part 3 (marker-inference,
    currency-glyph mis-read) together with their Flags markers.
    """

    def test_promo_limit_wrapped_across_two_lines_still_excluded(self):
        _, amount = parse([
            "Transaction Successful", "11:51 am on 14 May 2026",
            "Paid to", "GUJJARI SRILATHA", "XXXXXXXX4097", "₹3,000",
            "Banking Name", "Gujjari Srilatha",
            "Transfer Details", "PhonePe Transaction ID", "T2605141150575215988797",
            "Debited from", "XXXXXXXXXXXX1058", "₹3,000",
            "UTR: 727028279020",
            "Send Again", "View History", "Split Expense", "Share Receipt",
            "Contact PhonePe Support",
            "Pay securely with fingerprint",
            "Enjoy seamless and safer payments up",
            "to ₹5,000",
            "Activate Now",
        ])
        self.assertEqual(amount, 3000.0)

    def test_headline_amount_no_marker_flags_amount_marker_inferred(self):
        val, conf, currency, flags = w.extract_amount(make_lines([
            "Payment successful", "100", "Paid to Merchant", "Transaction ID TXN12345678",
        ]))
        self.assertEqual(val, 100.0)
        self.assertIn("amount_marker_inferred", flags)

    def test_currency_marker_misread_as_question_mark(self):
        val, conf, currency, flags = w.extract_amount(make_lines([
            "Payment successful", "?100", "Transaction ID TXN12345678",
        ]))
        self.assertEqual(val, 100.0)
        self.assertIn("currency_glyph_repaired", flags)

    def test_currency_marker_misread_as_seven(self):
        val, conf, currency, flags = w.extract_amount(make_lines([
            "Payment successful", "7100", "Transaction ID TXN12345678",
        ]))
        self.assertEqual(val, 100.0)
        self.assertIn("currency_glyph_repaired", flags)

    def test_digit_glyph_misread_never_fires_far_from_status(self):
        # Regression for the exact false positive this tier originally produced against
        # real garbled OCR text (see RealOcrFixtureTests / phonepe_incoming_60_garbled):
        # a "2"/"7"-prefixed digit run far from any status line must NOT be treated as a
        # mis-read currency marker.
        val, conf, currency, flags = w.extract_amount(make_lines([
            "Payment successful", "filler", "filler", "filler", "filler", "filler", "filler", "filler", "7100",
        ]))
        self.assertIsNone(val)

    def test_repeated_amount_no_duplicate_confusion(self):
        _, amount = parse([
            "PhonePe", "Payment Successful", "Paid to X", "₹3,000",
            "Debited from", "XXXXXXXXXXXX1058", "₹3,000",
            "Transaction ID TXN12345678",
        ])
        self.assertEqual(amount, 3000.0)

    def test_repeated_marked_amount_flags_confirmed_by_repetition(self):
        val, conf, currency, flags = w.extract_amount(make_lines([
            "PhonePe", "Payment Successful", "Paid to X", "₹3,000",
            "Debited from", "XXXXXXXXXXXX1058", "₹3,000",
        ]))
        self.assertEqual(val, 3000.0)
        self.assertIn("amount_confirmed_by_repetition", flags)

    def test_promo_amount_below_footer_excluded_even_without_promo_vocabulary(self):
        # No "up to"/"limit"/"cashback" wording at all - purely excluded by POSITION
        # (after a footer marker), proving 4.3 survives promo text never seen before.
        _, amount = parse([
            "PhonePe", "Payment Successful", "Paid to X", "₹500",
            "Transaction ID TXN12345678",
            "Contact PhonePe Support",
            "Some brand new promo nobody has ever written before",
            "₹9999",
        ])
        self.assertEqual(amount, 500.0)

    def test_legitimate_limit_wording_not_filtered_to_unknown(self):
        _, amount = parse(["PhonePe", "Transaction limit: Rs.1,00,000", "Transaction ID TXN12345678"])
        self.assertEqual(amount, 100000.0)

    def test_legitimate_limit_wording_flags_promo_filter_bypassed(self):
        val, conf, currency, flags = w.extract_amount(make_lines(["PhonePe", "Transaction limit: Rs.1,00,000"]))
        self.assertEqual(val, 100000.0)
        self.assertIn("promo_filter_bypassed", flags)


class ReceiverValidationTests(unittest.TestCase):
    def test_receiver_never_a_upi_id(self):
        fields, _ = parse([
            "PhonePe", "Paid to 9876543210@ybl", "Transaction ID TXN33445566", "₹50",
        ])
        self.assertEqual(fields["Name"], w.UNKNOWN)
        self.assertEqual(fields["UPIID"], "9876543210@ybl")

    def test_receiver_never_an_app_name(self):
        fields, _ = parse(["PhonePe", "Paid to PhonePe", "Transaction ID TXN11111111", "₹10"])
        self.assertEqual(fields["Name"], w.UNKNOWN)

    def test_receiver_accepts_non_latin_script_name(self):
        fields, _ = parse([
            "PhonePe", "Payment Successful", "₹500.00",
            "Paid to राज कुमार",  # "Raj Kumar" in Devanagari
            "Transaction ID TXN12345678",
        ])
        self.assertEqual(fields["Name"], "राज कुमार")

    def test_receiver_never_an_amount(self):
        fields, _ = parse([
            "PhonePe", "Payment Successful", "Amount Paid Rs. 799.00", "Transaction ID TXN55566677",
        ])
        self.assertEqual(fields["Name"], w.UNKNOWN)


class BankValidationTests(unittest.TestCase):
    def test_bank_name_whole_line_suffix_pattern(self):
        fields, _ = parse([
            "PhonePe", "Payment Successful", "₹1000", "Paid to Ramesh Traders",
            "HDFC Bank", "Transaction ID TXN11223344",
        ])
        self.assertEqual(fields["BankName"], "HDFC Bank")

    def test_sender_bank_separate_from_receiver_bank(self):
        fields, _ = parse([
            "PhonePe", "₹500", "Beneficiary Bank: ICICI Bank",
            "Debited From: SBI Bank", "Transaction ID TXN77889900",
        ])
        self.assertEqual(fields["BankName"], "ICICI Bank")
        self.assertEqual(fields["SenderBank"], "SBI Bank")
        self.assertNotEqual(fields["BankName"], fields["SenderBank"])

    def test_bank_never_confused_with_app_name(self):
        fields, _ = parse(["PhonePe", "₹500", "Transaction ID TXN12312312"])
        self.assertEqual(fields["BankName"], w.UNKNOWN)
        self.assertNotEqual(fields["App"], w.UNKNOWN)

    def test_bank_name_value_cannot_be_generic_label_word(self):
        fields, _ = parse([
            "PhonePe", "Payment Successful", "₹1000", "Paid to Ramesh Traders",
            "Beneficiary Bank: Bank Name", "Transaction ID TXN11223344",
        ])
        self.assertEqual(fields["BankName"], w.UNKNOWN)


class ReferenceIdTruncationTests(unittest.TestCase):
    """
    A FamApp receipt's UUID-shaped transaction ID ('019f8060-8ad2-7a19-a5f9-709214ab447c')
    was recorded as '019f8060' - truncated at the first hyphen by a narrow
    `[A-Za-z0-9]+` character-class cleaner (see extract_reference_ids' id_cleaner). The
    traceability guard didn't catch it because a truncated PREFIX of a real token still
    passes a substring check. Two independent fixes are exercised here: whitespace-based
    tokenization (Part 2, id_cleaner) so this specific defect can't recur for reference
    IDs, and the general maximal-token guard (Part 4, _extend_to_maximal_token/
    _apply_maximal_token_guard) as defense-in-depth for every field it's wired into.
    """

    def test_uuid_transaction_id_never_truncated_at_hyphen(self):
        fields, amount = parse([
            "₹130", "to Sunkari Bhargavi", "9949991745-2@ybl",
            "Paid via FamApp", "Paid in 0.72 s",
            "20 Jul 2026 at 10:03 pm",
            "TXN ID:", "019f8060-8ad2-7a19-a5f9-709214ab447c",
            "View Details", "Pay Again",
        ])
        self.assertEqual(fields["TxnID"], "019f8060-8ad2-7a19-a5f9-709214ab447c")
        self.assertNotEqual(fields["TxnID"], "019f8060")
        self.assertEqual(fields["UPIID"], "9949991745-2@ybl")
        self.assertEqual(fields["Name"], "Sunkari Bhargavi")
        self.assertEqual(amount, 130.0)

    def test_google_transaction_id_with_hyphen_not_truncated(self):
        fields, _ = parse([
            "Google Pay", "Completed", "₹100",
            "UPI transaction ID", "207659623852",
            "Google transaction ID", "CICAgNiDyp-UQg",
        ])
        self.assertEqual(fields["TxnID"], "207659623852")
        self.assertNotEqual(fields["TxnID"], "CICAgNiDyp-UQg")

    def test_reference_id_with_underscore_survives_intact(self):
        fields, _ = parse([
            "PhonePe", "₹100", "Reference Number CICAgLiky_nafw",
        ])
        self.assertEqual(fields["ReferenceNumber"], "CICAgLiky_nafw")

    def test_maximal_token_guard_extends_proper_prefix_of_longer_token(self):
        ocr_lines = make_lines(["Ref: 019f8060-8ad2-7a19-a5f9-709214ab447c extra text"])
        flags = set()
        result = w._apply_maximal_token_guard(
            "019f8060", ocr_lines, "reference_id", w._is_plausible_reference_id, flags
        )
        self.assertEqual(result, "019f8060-8ad2-7a19-a5f9-709214ab447c")
        self.assertIn("value_extended_to_full_token", flags)

    def test_maximal_token_guard_rejects_value_that_cannot_be_validly_extended(self):
        ocr_lines = make_lines(["ref: 000000000000000"])
        flags = set()
        result = w._apply_maximal_token_guard(
            "000000", ocr_lines, "reference_id", w._is_plausible_reference_id, flags
        )
        self.assertIsNone(result)
        self.assertIn("value_truncated_rejected", flags)
        self.assertNotIn("value_extended_to_full_token", flags)

    def test_reference_label_and_value_on_separate_lines_resolves(self):
        fields, _ = parse([
            "FamApp", "₹130", "TXN ID:", "019f8060-8ad2-7a19-a5f9-709214ab447c",
        ])
        self.assertEqual(fields["TxnID"], "019f8060-8ad2-7a19-a5f9-709214ab447c")

    def test_reference_label_and_value_on_same_line_resolves(self):
        fields, _ = parse([
            "FamApp", "₹130", "TXN ID: 019f8060-8ad2-7a19-a5f9-709214ab447c",
        ])
        self.assertEqual(fields["TxnID"], "019f8060-8ad2-7a19-a5f9-709214ab447c")

    def test_legitimately_short_reference_id_not_rejected(self):
        self.assertTrue(w._is_plausible_reference_id("AB1234"))  # exactly the 6-char minimum
        fields, _ = parse(["PhonePe", "₹100", "Reference Number AB1234"])
        self.assertEqual(fields["ReferenceNumber"], "AB1234")

    def test_amount_fragment_rule_still_holds_after_unification(self):
        # 53 must never be extracted from a line whose real value is 135 - the
        # pre-existing amount guard (_is_amount_traceable) is unchanged by this task.
        fields, amount = parse([
            "6:26", "53", "To Someone", "135", "Completed",
        ])
        self.assertEqual(amount, 135.0)
        self.assertNotEqual(amount, 53.0)

    def test_existing_alphanumeric_only_id_unaffected(self):
        fields, _ = parse([
            "PhonePe", "₹100", "PhonePe Transaction ID T2605141150575215988797",
        ])
        self.assertEqual(fields["TxnID"], "T2605141150575215988797")


class UpiIdValidationTests(unittest.TestCase):
    def test_rejects_full_email_address(self):
        fields, _ = parse([
            "PhonePe", "Paid to John", "UPI ID john.doe@gmail.com",
            "Transaction ID TXN22334455", "₹300",
        ])
        self.assertEqual(fields["UPIID"], w.UNKNOWN)

    def test_rejects_url(self):
        self.assertFalse(w._is_valid_upi_id("https://phishing.example.com"))

    def test_accepts_real_looking_handle(self):
        fields, _ = parse([
            "PhonePe", "VPA ravi.kumar@okhdfcbank", "Transaction ID TXN99001122", "₹200",
        ])
        self.assertEqual(fields["UPIID"], "ravi.kumar@okhdfcbank")


class TransactionIdUtrFormatValidationTests(unittest.TestCase):
    def test_placeholder_utr_rejected(self):
        self.assertFalse(w._is_plausible_reference_id("000000000000"))
        self.assertFalse(w._is_plausible_reference_id("XXXXXXXXXXXX"))

    def test_too_short_id_rejected(self):
        self.assertFalse(w._is_plausible_reference_id("AB12"))

    def test_never_repairs_or_generates(self):
        # No alphanumeric run at all follows the label - nothing to repair or invent, so
        # the field must stay Unknown rather than fabricating a value from noise.
        fields, _ = parse(["PhonePe", "₹100", "UTR !!! ### %%%"])
        self.assertEqual(fields["UTR"], w.UNKNOWN)


class OcrErrorCorrectionTests(unittest.TestCase):
    def test_utr_digit_confusion_corrected(self):
        # O/o -> 0, so "3O2Ol2345678" resolves to the clean 12-digit UTR "302012345678"
        corrected = w._try_ocr_digit_correction("3O2Ol2345678")
        self.assertEqual(corrected, "302012345678")

    def test_transaction_id_never_auto_corrected(self):
        # Letters are legitimately part of Transaction ID formats - must NOT be touched
        fields, _ = parse(["GPay", "₹100", "Transaction ID TXNAB1O2345"])
        self.assertEqual(fields["TxnID"], "TXNAB1O2345")

    def test_correction_only_applied_when_result_is_clean_12_digits(self):
        # No clean resolution possible - correction must not fire, leaving the raw value
        self.assertIsNone(w._try_ocr_digit_correction("ABCDEFGHIJKL"))


class DuplicateDetectionTests(unittest.TestCase):
    def test_adjacent_duplicate_lines_merged(self):
        lines = make_lines([
            "PhonePe", "Paid to Store ABC",
            "Transaction ID TXN99887766", "Transaction ID TXN99887766", "₹250.00",
        ])
        deduped = w.deduplicate_ocr_lines(lines)
        self.assertEqual(len(deduped), 4)

    def test_distant_repeated_content_not_treated_as_duplicate(self):
        # The same amount shown near the top and again in a details section further down
        # must NOT be collapsed - it's genuinely repeated content, not a duplicate detection.
        lines = make_lines(
            ["₹500.00"] + [f"filler line {i}" for i in range(10)] + ["₹500.00"],
        )
        deduped = w.deduplicate_ocr_lines(lines)
        self.assertEqual(len(deduped), len(lines))

    def test_highest_confidence_copy_kept(self):
        lines = [
            w.OCRLine("Transaction ID TXN99887766", 0, None, 0.4),
            w.OCRLine("Transaction ID TXN99887766", 1, None, 0.9),
        ]
        deduped = w.deduplicate_ocr_lines(lines)
        self.assertEqual(len(deduped), 1)
        self.assertEqual(deduped[0].score, 0.9)


class MultipleReceiptsTests(unittest.TestCase):
    def test_two_stacked_receipts_detected(self):
        lines = make_lines([
            "PhonePe", "Payment Successful", "₹100", "Transaction ID TXN1",
            "PhonePe", "Payment Successful", "₹200", "Transaction ID TXN2",
        ])
        self.assertTrue(w.detect_multiple_receipts(lines))

    def test_single_receipt_with_one_txnid_and_one_utr_not_flagged(self):
        # A normal single receipt legitimately shows ONE Transaction ID line and ONE UTR
        # line together - this must NOT be mistaken for two receipts.
        lines = make_lines([
            "GPay", "Completed", "Rs. 100", "UTR 302012345678", "Transaction ID TXNAB123456",
        ])
        self.assertFalse(w.detect_multiple_receipts(lines))


class PreprocessingDecisionTests(unittest.TestCase):
    """Exercises the conditional preprocessing decisions directly via image metrics,
    without needing real screenshot files - dark/light mode and blur are just metric
    thresholds evaluated the same way preprocess_image() evaluates them."""

    @unittest.skipUnless(w.CV2_AVAILABLE, "OpenCV not installed")
    def test_dark_image_triggers_contrast_enhancement(self):
        img = w.np.full((200, 200), 20, dtype=w.np.uint8)  # near-black, dark-mode-like
        metrics = w._image_metrics(img)
        self.assertLess(metrics["brightness"], 90)

    @unittest.skipUnless(w.CV2_AVAILABLE, "OpenCV not installed")
    def test_bright_light_mode_image_within_normal_range(self):
        img = w.np.full((200, 200), 235, dtype=w.np.uint8)  # near-white, light-mode-like
        metrics = w._image_metrics(img)
        self.assertGreater(metrics["brightness"], 200)

    @unittest.skipUnless(w.CV2_AVAILABLE, "OpenCV not installed")
    def test_blurry_image_has_low_laplacian_variance(self):
        rng = w.np.random.default_rng(0)
        sharp = (rng.random((200, 200)) * 255).astype(w.np.uint8)
        blurred = w.cv2.GaussianBlur(sharp, (0, 0), 8)
        sharp_metrics = w._image_metrics(sharp)
        blurred_metrics = w._image_metrics(blurred)
        self.assertLess(blurred_metrics["blur"], sharp_metrics["blur"])

    @unittest.skipUnless(w.CV2_AVAILABLE, "OpenCV not installed")
    def test_missing_file_falls_back_gracefully(self):
        path, meta = w.preprocess_image(os.path.join(os.path.dirname(__file__), "does_not_exist.jpg"))
        self.assertEqual(meta, {})


class AmountUpscaleRetryTests(unittest.TestCase):
    """
    Part 3.3: the bounded, ONE-TIME 2x-upscale OCR retry. These tests never invoke
    PaddleOCR - only the pure decision function and the image-upscale helper itself, using
    a synthetic temp image the same way PreprocessingDecisionTests exercises
    preprocess_image()'s metric functions without needing a real screenshot.
    """

    def test_should_retry_only_when_amount_missing_and_cv2_available(self):
        self.assertEqual(w.should_retry_with_upscale(None), w.CV2_AVAILABLE)
        self.assertFalse(w.should_retry_with_upscale(100.0))
        self.assertFalse(w.should_retry_with_upscale(0.0))  # falsy-looking but not None - must not misfire

    @unittest.skipUnless(w.CV2_AVAILABLE, "OpenCV not installed")
    def test_should_retry_when_source_line_confidence_low(self):
        self.assertTrue(w.should_retry_with_upscale(100.0, source_line_score=0.3))
        self.assertFalse(w.should_retry_with_upscale(100.0, source_line_score=0.9))
        self.assertFalse(w.should_retry_with_upscale(100.0, source_line_score=None))

    def test_escalation_retry_gated_by_if_not_loop(self):
        # Part 4.5: "never a loop" - structural guard, not just behavioral. process_image
        # must contain no while-loop at all, and exactly two ocr_engine.predict() call
        # sites total (the original pass, and the single bounded retry).
        import inspect
        source = inspect.getsource(w.process_image)
        self.assertNotIn("while", source)
        self.assertEqual(source.count("ocr_engine.predict("), 2)

    def test_escalation_result_reuses_traceability_checked_extraction(self):
        # The retry path calls the exact same parse_transaction_fields() -> extract_amount()
        # used for the first pass - there is no separate, less-strict code path for
        # escalated results, so whatever it returns has already passed the Part 2
        # traceability guard by construction.
        import inspect
        source = inspect.getsource(w.process_image)
        retry_section = source[source.index("4b. Bounded"):]
        self.assertIn("parse_transaction_fields(retry_ocr_lines", retry_section)

    @unittest.skipUnless(w.CV2_AVAILABLE, "OpenCV not installed")
    def test_upscale_doubles_image_dimensions(self):
        src_path = os.path.join(w.PREPROCESS_DIR, "_test_upscale_src.png")
        w.cv2.imwrite(src_path, w.np.full((50, 80, 3), 200, dtype=w.np.uint8))
        out_path = None
        try:
            out_path = w.upscale_image_2x(src_path)
            self.assertIsNotNone(out_path)
            upscaled = w.cv2.imread(out_path)
            self.assertEqual(upscaled.shape[0], 100)
            self.assertEqual(upscaled.shape[1], 160)
        finally:
            if out_path and os.path.exists(out_path):
                os.remove(out_path)
            if os.path.exists(src_path):
                os.remove(src_path)

    @unittest.skipUnless(w.CV2_AVAILABLE, "OpenCV not installed")
    def test_upscale_missing_file_returns_none(self):
        result = w.upscale_image_2x(os.path.join(os.path.dirname(__file__), "does_not_exist.jpg"))
        self.assertIsNone(result)


class ReceiverGeneralisedValidationTests(unittest.TestCase):
    """
    Part 3: the receiver must justify itself against the OCR text, name plausibility, and
    structural position - never against a blacklist of specific branding phrases. Any
    trigger may match wrongly on a layout not seen before; these tests cover the BUG
    CLASS (branding-header fragments generally), not just the one reported phrase.
    """

    def test_navi_branding_header_never_becomes_receiver(self):
        fields, amount = parse([
            "Paid securely on", "navi UPI", "IN 1.8 SECONDS",
            "Payment successful", "to P N SRI NITHYA",
            "srinithyanyapathi12@oksbi", "₹50", "Paid via Navi UPI",
            "28 Nov 2025, 2:42 PM", "from AKUNOORU VASANTHI",
            "Karur Vysya Bank - 4819", "UPI txn ID : 569827163932",
        ])
        self.assertEqual(fields["Name"], "P N SRI NITHYA")
        self.assertNotEqual(fields["Name"], "securely on")
        self.assertEqual(amount, 50.0)

    def test_candidate_entirely_stopwords_rejected(self):
        self.assertFalse(w._looks_like_plausible_name("securely on"))
        self.assertFalse(w._looks_like_plausible_name("via"))
        self.assertFalse(w._looks_like_plausible_name("on"))

    def test_candidate_ending_in_dangling_preposition_rejected(self):
        self.assertFalse(w._looks_like_plausible_name("Karnam Chandra to"))
        self.assertFalse(w._looks_like_plausible_name("Paid via"))
        self.assertFalse(w._looks_like_plausible_name("Powered by"))

    def test_plausible_name_accepted(self):
        self.assertTrue(w._looks_like_plausible_name("P N SRI NITHYA"))
        self.assertTrue(w._looks_like_plausible_name("Karnam Chandra Shekar"))

    def test_single_word_merchant_name_still_accepted(self):
        for merchant in ("Swiggy", "Zomato"):
            with self.subTest(merchant=merchant):
                fields, _ = parse([
                    "PhonePe", "Payment Successful", f"Paid to {merchant}", "₹200",
                    "Transaction ID TXN12345678",
                ])
                self.assertEqual(fields["Name"], merchant)

    def test_name_with_lowercase_particle_still_accepted(self):
        for name in ("Ram das", "van Dijk"):
            with self.subTest(name=name):
                fields, _ = parse([
                    "PhonePe", "Payment Successful", f"Paid to {name}", "₹200",
                    "Transaction ID TXN12345678",
                ])
                self.assertEqual(fields["Name"], name)

    def test_weak_trigger_only_used_when_no_strong_trigger_flagged(self):
        # No "Paid to"/"To:"/standalone-"to"/"For" strong signal anywhere - only the bare
        # "paid" weak trigger can find this receipt's payee, and it must be flagged.
        ocr_lines = make_lines([
            "PhonePe", "Payment Successful", "Paid Ramesh Traders", "₹500",
            "Transaction ID TXN12345678",
        ])
        fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
        fields.pop("_amount_val")
        fields.pop("_amount_flags")
        fields.pop("_amount_source_score")
        receiver_flags = fields.pop("_receiver_flags")
        self.assertEqual(fields["Name"], "Ramesh Traders")
        self.assertIn("receiver_weak_trigger", receiver_flags)

    def test_strong_trigger_never_flagged_weak(self):
        ocr_lines = make_lines([
            "PhonePe", "Payment Successful", "Paid to Ramesh Traders", "₹500",
            "Transaction ID TXN12345678",
        ])
        fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
        fields.pop("_amount_val")
        fields.pop("_amount_flags")
        fields.pop("_amount_source_score")
        receiver_flags = fields.pop("_receiver_flags")
        self.assertEqual(fields["Name"], "Ramesh Traders")
        self.assertNotIn("receiver_weak_trigger", receiver_flags)

    def test_leading_to_and_from_never_conflated(self):
        # "to <X>" and "from <Y>" answer different questions (receiver vs sender) - a
        # receipt showing both must never treat them as disagreeing about the same field.
        fields, _ = parse([
            "Navi UPI", "Payment successful", "to P N SRI NITHYA", "₹50",
            "from AKUNOORU VASANTHI", "UPI txn ID : 569827163932",
        ])
        self.assertEqual(fields["Name"], "P N SRI NITHYA")
        self.assertNotEqual(fields["Name"], "AKUNOORU VASANTHI")

    def test_branding_header_suppressed_in_favor_of_post_status_candidate(self):
        # Generalised version of Failure A with a DIFFERENT branding phrase never seen
        # before ("Verified securely by") - proving the fix is structural, not a blacklist.
        ocr_lines = make_lines([
            "Verified securely by", "SomeFutureApp", "Payment successful",
            "Paid to Reliance Fresh", "₹200", "Transaction ID TXN12345678",
        ])
        fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
        fields.pop("_amount_val")
        self.assertEqual(fields["Name"], "Reliance Fresh")


class AmountTraceabilityTests(unittest.TestCase):
    """Part 2: the selected amount must be verifiable as a whole, complete OCR token -
    never a substring, reordering, or fragment of a longer number on the line."""

    def test_amount_never_fabricated_from_digit_fragment(self):
        fields, amount = parse([
            "To BAATHUKA KISHORE KUMAR", "₹135", "Pay again", "Completed",
            "26 May 2026, 8:39 pm", "Union Bank of India 1058",
            "UPI transaction ID", "614630778180",
            "Google transaction ID", "CICAgNiB49HILA",
        ])
        self.assertEqual(amount, 135.0)
        self.assertNotEqual(amount, 53.0)

    def test_untraceable_value_rejected(self):
        self.assertFalse(w._is_amount_traceable(53.0, make_lines(["135", "Payment successful"])))

    def test_traceable_value_accepted(self):
        self.assertTrue(w._is_amount_traceable(135.0, make_lines(["135", "Payment successful"])))

    def test_fragment_of_longer_number_rejected(self):
        self.assertFalse(w._is_amount_traceable(500.0, make_lines(["15000"])))
        self.assertFalse(w._is_amount_traceable(18.0, make_lines(["1,800"])))
        self.assertFalse(w._is_amount_traceable(53.0, make_lines(["135"])))

    def test_whole_number_still_accepted_not_treated_as_fragment(self):
        self.assertTrue(w._is_amount_traceable(15000.0, make_lines(["15000"])))
        self.assertTrue(w._is_amount_traceable(1800.0, make_lines(["1,800"])))

    def test_amount_untraceable_flag_raised_and_amount_becomes_unknown(self):
        # A candidate whose digits never appear as a complete token anywhere - simulated
        # via a receipt where the only numeric content is an excluded reference ID line,
        # so no legitimate candidate exists and the field correctly resolves to Unknown
        # rather than ever fabricating a value.
        fields, amount = parse(["PhonePe", "Payment Successful", "Transaction ID TXN12345678"])
        self.assertIsNone(amount)

    def test_utr_traceability_tolerates_narrow_digit_correction(self):
        # UTR is the one field allowed to differ from raw OCR text by exactly the
        # already-logged O/I/S/B/G digit-confusion substitutions - nothing else.
        fields, _ = parse(["PhonePe", "₹100", "UTR 3O2Ol2345678"])
        self.assertEqual(fields["UTR"], "302012345678")


class StatusBarZoneExclusionTests(unittest.TestCase):
    """
    Failure A: a status-bar battery percentage misread without its '%' glyph (a bare '60')
    was recorded as Amount instead of the receipt's real value. Two independent guards are
    exercised here: OCRLine.in_status_bar_zone (position-based, requires real geometry - see
    STATUS_BAR_ZONE_RATIO) combined into filter_relevant_lines(), and the content-based
    UI-chrome-context guard in _amount_last_resort (bare numbers adjacent to a time/network/
    battery-shaped line, or a '%'-suffixed line, are never amount candidates) which still
    protects fixtures with no geometry at all (see load_ocr_fixture's documented limitation).
    """

    def test_battery_percentage_never_becomes_amount(self):
        fields, amount = parse(
            ["7:12", "60", "4G", "To KAVANTHI", "₹80", "Completed",
             "6 Jul 2026, 8:26 pm", "UPI transaction ID", "618746428032"],
            tops=[5, 8, 10, 100, 150, 200, 250, 300, 320],
        )
        self.assertEqual(amount, 80.0)
        self.assertNotEqual(amount, 60.0)

    def test_battery_percentage_rejected_even_without_geometry(self):
        # No tops= supplied at all - in_status_bar_zone can't fire (needs real geometry),
        # so this exercises the content-based UI-chrome-context guard alone.
        fields, amount = parse([
            "7:12", "60", "4G", "To KAVANTHI", "₹80", "Completed",
            "6 Jul 2026, 8:26 pm", "UPI transaction ID", "618746428032",
        ])
        self.assertEqual(amount, 80.0)
        self.assertNotEqual(amount, 60.0)

    def test_currency_marked_amount_inside_status_bar_zone_still_excluded(self):
        # A receipt must never place its real amount inside the status-bar zone - even a
        # currency-marked candidate there is rejected, never trusted just because it has a ₹.
        fields, amount = parse(
            ["₹999", "4G", "To KAVANTHI", "₹80", "Completed",
             "6 Jul 2026, 8:26 pm", "UPI transaction ID", "618746428032"],
            tops=[2, 10, 100, 150, 200, 250, 300, 320],
        )
        self.assertEqual(amount, 80.0)
        self.assertNotEqual(amount, 999.0)

    def test_currency_marked_candidate_still_outranks_bare_number(self):
        # The pre-existing guarantee (currency-marked beats bare numbers) must still hold
        # after adding the new content-based UI-chrome guards.
        fields, amount = parse(["53", "To KAVANTHI", "₹135", "Completed"])
        self.assertEqual(amount, 135.0)


class AppPrefixedIdentityTests(unittest.TestCase):
    """
    Failure B: a "<App Brand><separator><identity>" line (e.g. "G Pay •
    srinithyanyapathi12@oksbi") had its brand recorded as if it were the party's identity.
    See _strip_app_brand_prefix and resolve_transaction_parties's bounded multi-line lookahead
    (the brand and identity can arrive on the same line, on adjacent lines, or - as in the
    real production fixture - with an interposed amount line between a brand-only line and
    the real identity two lines later).
    """

    def _resolve(self, lines):
        ocr_lines = make_lines(lines)
        fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
        fields.pop("_amount_val")
        return w.resolve_transaction_parties(ocr_lines, fields)

    def test_app_prefixed_identity_strips_brand_and_keeps_handle(self):
        ocr_lines = make_lines([
            "Transaction Successful", "08:48 am on 16 May 2026",
            "Received from", "XXXXXXXX6387", "₹10,000",
            "Transfer Details", "PhonePe Transaction ID",
            "T2605160848226696434024",
            "Credited to", "G Pay •", "srinithyanyapathi12@oksbi", "₹10,000",
            "UTR: 526178277039", "Contact PhonePe Support",
        ])
        fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
        sender, receiver, collision = w.resolve_transaction_parties(ocr_lines, fields)
        self.assertEqual(sender, "XXXXXXXX6387")
        self.assertNotEqual(receiver, "G Pay")
        self.assertNotIn("Pay", receiver.split("•")[0])
        self.assertNotEqual(sender, receiver)

    def test_brand_separator_variants_all_resolve_to_handle_not_brand(self):
        cases = [
            (["Received from", "XXXXXXXX1111", "Credited to", "Google Pay • user@bank"], "user@bank"),
            (["Received from", "XXXXXXXX2222", "Credited to", "PhonePe • 9876543210@ybl"], "9876543210@ybl"),
            (["Received from", "XXXXXXXX3333", "Credited to", "Paytm - user@ptyes"], "user@ptyes"),
        ]
        for lines, expected_receiver in cases:
            with self.subTest(lines=lines):
                sender, receiver, collision = self._resolve(lines)
                self.assertEqual(receiver, expected_receiver)
                self.assertNotIn("Pay", receiver)
                self.assertNotIn("Paytm", receiver)

    def test_brand_and_identity_on_same_line(self):
        sender, receiver, collision = self._resolve([
            "Received from", "XXXXXXXX4444", "Credited to", "GPay-someone@okhdfcbank",
        ])
        self.assertEqual(receiver, "someone@okhdfcbank")

    def test_brand_and_identity_on_two_separate_lines(self):
        sender, receiver, collision = self._resolve([
            "Received from", "XXXXXXXX5555", "Credited to", "G Pay", "someone@okaxis",
        ])
        self.assertEqual(receiver, "someone@okaxis")

    def test_legitimate_payee_named_after_brand_like_word_not_over_stripped(self):
        # "Cred Kumar" must never be mistaken for the CRED app brand - _looks_like_app_or_bank
        # only matches an exact (whitespace/case-insensitive) brand name or keyword, never a
        # substring, so a real name that merely starts with a brand-like word survives intact.
        sender, receiver, collision = self._resolve([
            "Received from", "XXXXXXXX6666", "Credited to", "Cred Kumar",
        ])
        self.assertEqual(receiver, "Cred Kumar")


class TraceabilityTests(unittest.TestCase):
    """Req 17: every finalized value must be traceable to literal OCR text."""

    def test_verify_traceable_discards_untraceable_value(self):
        fields = {"Name": "Someone Not In OCR Text"}
        lines = make_lines(["PhonePe", "₹100.00", "Paid to Real Name"])
        result = w._verify_traceable(dict(fields), lines, "t.jpg")
        self.assertEqual(result["Name"], w.UNKNOWN)

    def test_verify_traceable_keeps_valid_value(self):
        fields = {"Name": "Real Name"}
        lines = make_lines(["PhonePe", "₹100.00", "Paid to Real Name"])
        result = w._verify_traceable(dict(fields), lines, "t.jpg")
        self.assertEqual(result["Name"], "Real Name")

    def test_verify_traceable_substring_alone_does_not_imply_legitimate_extraction(self):
        """
        Part 6: _verify_traceable() is deliberately scoped to ONE question - is this value
        literal OCR text, or was it hallucinated out of nowhere? It is NOT a semantic "was
        this actually a legitimate extraction" check - that job belongs entirely to each
        field's own validator (_looks_like_id_not_name, _looks_like_other_field_label,
        etc.), which run BEFORE a value is ever finalized. Demonstrated here: "Bank" is a
        literal substring of the real OCR line "HDFC Bank", so _verify_traceable correctly
        (and, by design, only) lets it through - even though no real extractor would ever
        have produced a value like this as a receiver name. The two-line fixture used by
        the other tests in this class never exercises that this really is JUST a substring
        check; this proves it, and proves separately that the real pipeline's own
        validators are what actually keep "Bank" from ever reaching this point.
        """
        lines = make_lines(["PhonePe", "₹100.00", "HDFC Bank", "Paid to Real Name"])
        fields = {"Name": "Bank"}  # never actually produced by extract_receiver_name - illustrative only
        result = w._verify_traceable(dict(fields), lines, "t.jpg")
        self.assertEqual(result["Name"], "Bank")  # not discarded - "bank" IS a real substring

        # The REAL pipeline never actually produces this value in the first place - proof
        # that semantic correctness comes from the extractors' own validators, not from
        # _verify_traceable (which only ever runs after they've already done their job).
        parsed_fields = w.parse_transaction_fields(lines, "t.jpg")
        self.assertNotEqual(parsed_fields["Name"], "Bank")


def _llm_result(fields=None, error=None, raw=None, latency=1.0):
    return le.LlmExtractionResult(fields=fields, raw_response=raw, error=error, latency_seconds=latency)


def _blank_receipt_fields():
    return {k: w.UNKNOWN for k in (
        "Date", "Time", "App", "Name", "UPIID", "Currency", "TxnID", "UTR",
        "ReferenceNumber", "BankName", "SenderBank", "Status", "PaymentMethod",
        "Remarks", "TxnIDType",
    )}


class OllamaFallbackUnitTests(unittest.TestCase):
    """
    Part 8: the local LLM fallback (see llm_extract.py + watch_ocr.py's _merge_llm_fields/
    _run_llm_fallback/_should_try_llm_fallback). Every test here mocks the Ollama client or
    calls extract_fields_via_llm/is_ollama_reachable with settings.enabled=False - none of
    them touch a real model, the network, or notify_telegram_success() (this deployment has
    a live bot token configured in config.ini).
    """

    def _settings(self, enabled=True, timeout_seconds=60):
        return le.OllamaSettings(enabled=enabled, model="qwen2.5:1.5b", host="http://localhost:11434", timeout_seconds=timeout_seconds)

    # --- Part 8.3 required cases ---

    def test_llm_value_not_present_in_ocr_text_is_rejected(self):
        ocr_lines = make_lines(["Paid to Ramesh Kumar", "₹250", "Completed"])
        fields = _blank_receipt_fields()
        llm_fields = {"payee_name": "Someone Else Entirely", "direction": "outgoing"}
        fields, amount_val, resolved, rejected = w._merge_llm_fields(fields, None, ocr_lines, llm_fields, "t.jpg")
        self.assertEqual(fields["Name"], w.UNKNOWN)
        self.assertNotIn("Name", resolved)
        self.assertIn("Name", rejected)

    def test_llm_amount_fragment_of_longer_number_is_rejected(self):
        # "53" is a substring of "135" but never a valid standalone match (see
        # _is_amount_traceable's whole-token guard) - the exact class of bug Failure B
        # (gpay_amount_fragment_53_vs_135) fixed for the rules pipeline; the LLM path must
        # be held to the identical bar.
        ocr_lines = make_lines(["To Someone", "₹135", "Completed"])
        fields = _blank_receipt_fields()
        llm_fields = {"amount": "53"}
        fields, amount_val, resolved, rejected = w._merge_llm_fields(fields, None, ocr_lines, llm_fields, "t.jpg")
        self.assertIsNone(amount_val)
        self.assertNotIn("Amount", resolved)
        self.assertIn("Amount", rejected)

    def test_llm_recovers_a_value_the_rules_missed(self):
        ocr_lines = make_lines(["Paid to Ramesh Kumar", "UPI transaction ID", "884215907341"])
        fields = _blank_receipt_fields()
        llm_fields = {"amount": "250", "currency": "₹"}
        # amount genuinely missing from this receipt text in this synthetic case - simulates
        # the rules pipeline having found nothing for Amount at all.
        fields, amount_val, resolved, rejected = w._merge_llm_fields(fields, None, ocr_lines, llm_fields, "t.jpg")
        self.assertIsNone(amount_val)  # "250" isn't actually in the OCR text here - stays rejected
        ocr_lines2 = make_lines(["Paid to Ramesh Kumar", "₹250", "UPI transaction ID", "884215907341"])
        fields2 = _blank_receipt_fields()
        fields2, amount_val2, resolved2, rejected2 = w._merge_llm_fields(fields2, None, ocr_lines2, llm_fields, "t.jpg")
        self.assertEqual(amount_val2, 250.0)
        self.assertIn("Amount", resolved2)

    def test_rules_valid_value_never_overwritten_by_llm(self):
        ocr_lines = make_lines(["Paid to Ramesh Kumar", "₹250", "Completed"])
        fields = _blank_receipt_fields()
        fields["Name"] = "Ramesh Kumar"  # already resolved by rules
        llm_fields = {"payee_name": "Some Other Name", "direction": "outgoing"}
        fields, amount_val, resolved, rejected = w._merge_llm_fields(fields, 250.0, ocr_lines, llm_fields, "t.jpg")
        self.assertEqual(fields["Name"], "Ramesh Kumar")
        self.assertNotIn("Name", resolved)

    def test_ollama_unreachable_pipeline_completes_rules_only_no_crash(self):
        ocr_lines = make_lines(["Paid to Ramesh Kumar", "Completed"])
        fields = _blank_receipt_fields()
        settings = self._settings(enabled=True)
        with patch.object(le, "extract_fields_via_llm", return_value=_llm_result(error="unreachable")):
            fields_out, amount_out, resolved, extra_flags = w._run_llm_fallback(
                ocr_lines, fields, None, settings, "t.jpg", "t"
            )
        self.assertEqual(fields_out, fields)
        self.assertIsNone(amount_out)
        self.assertEqual(resolved, set())

    def test_timeout_preserves_rules_result_and_flags(self):
        ocr_lines = make_lines(["Paid to Ramesh Kumar", "₹250"])
        fields = _blank_receipt_fields()
        fields["Name"] = "Ramesh Kumar"
        settings = self._settings(enabled=True)
        with patch.object(le, "extract_fields_via_llm", return_value=_llm_result(error="timeout", latency=60.0)):
            fields_out, amount_out, resolved, extra_flags = w._run_llm_fallback(
                ocr_lines, fields, 250.0, settings, "t.jpg", "t"
            )
        self.assertEqual(fields_out["Name"], "Ramesh Kumar")
        self.assertEqual(amount_out, 250.0)
        self.assertIn("llm_timeout", extra_flags)

    def test_schema_invalid_after_retry_falls_back_gracefully(self):
        ocr_lines = make_lines(["Paid to Ramesh Kumar", "₹250"])
        fields = _blank_receipt_fields()
        settings = self._settings(enabled=True)
        with patch.object(le, "extract_fields_via_llm", return_value=_llm_result(error="invalid_schema", raw="not json")):
            fields_out, amount_out, resolved, extra_flags = w._run_llm_fallback(
                ocr_lines, fields, None, settings, "t.jpg", "t"
            )
        self.assertEqual(resolved, set())
        self.assertIn("llm_invalid_response", extra_flags)

    def test_disabled_settings_never_invoke_ollama_client(self):
        settings = self._settings(enabled=False)
        with patch.object(le, "ollama") as mock_ollama:
            result = le.extract_fields_via_llm("Paid to Ramesh Kumar\n₹250", settings)
        self.assertEqual(result.error, "disabled")
        mock_ollama.Client.assert_not_called()

    # --- llm_extract.py's own retry-once-on-schema-invalid contract ---

    def test_extract_fields_via_llm_retries_once_on_schema_invalid_then_gives_up(self):
        settings = self._settings(enabled=True)
        mock_client = type("MockClient", (), {})()
        call_count = {"n": 0}

        class FakeMessage:
            content = "not valid json at all"

        class FakeResponse:
            message = FakeMessage()

        def fake_chat(**kwargs):
            call_count["n"] += 1
            return FakeResponse()

        mock_client.chat = fake_chat
        with patch.object(le, "_get_client", return_value=mock_client):
            result = le.extract_fields_via_llm("some ocr text", settings)
        self.assertEqual(result.error, "invalid_schema")
        self.assertEqual(call_count["n"], 2)  # exactly one retry, then give up

    def test_extract_fields_via_llm_success_parses_schema(self):
        settings = self._settings(enabled=True)
        mock_client = type("MockClient", (), {})()

        class FakeMessage:
            content = json.dumps({"amount": "250", "payee_name": "Ramesh Kumar"})

        class FakeResponse:
            message = FakeMessage()

        mock_client.chat = lambda **kwargs: FakeResponse()
        with patch.object(le, "_get_client", return_value=mock_client):
            result = le.extract_fields_via_llm("some ocr text", settings)
        self.assertTrue(result.ok)
        self.assertEqual(result.fields["amount"], "250")
        self.assertEqual(result.fields["payee_name"], "Ramesh Kumar")

    # --- trigger condition ---

    def test_trigger_fires_when_amount_missing(self):
        fields = _blank_receipt_fields()
        fields["Name"] = "Ramesh Kumar"
        fields["Date"] = "2026-05-14"
        fields["TxnID"] = "884215907341"
        self.assertTrue(w._should_try_llm_fallback(fields, None, set()))

    def test_trigger_does_not_fire_when_everything_resolved_confidently(self):
        fields = _blank_receipt_fields()
        fields["Name"] = "Ramesh Kumar"
        fields["Date"] = "2026-05-14"
        fields["TxnID"] = "884215907341"
        self.assertFalse(w._should_try_llm_fallback(fields, 250.0, set()))

    def test_trigger_fires_on_suspicion_flag_even_with_all_fields_present(self):
        fields = _blank_receipt_fields()
        fields["Name"] = "Ramesh Kumar"
        fields["Date"] = "2026-05-14"
        fields["TxnID"] = "884215907341"
        self.assertTrue(w._should_try_llm_fallback(fields, 250.0, {"receiver_weak_trigger"}))


def load_ocr_fixture(filename):
    """
    Loads a verbatim ocr_text/*.txt dump and builds OCRLine objects from it exactly the
    way build_ocr_lines() would from a real PaddleOCR pass: one line of text per detected
    line, in the same order process_image() wrote them (see its "3. Always write raw OCR
    text..." step - the .txt dump is a direct 1:1 transcription of that same order).

    LIMITATION: a plain-text dump carries no bounding-box geometry, so every OCRLine here
    has top=None/img_height=None - status-bar-zone filtering falls back to its "only the
    very first line" heuristic (see is_probable_status_bar_line), same as it does for
    every synthetic fixture elsewhere in this suite. This is a real gap in fixture
    fidelity (a real image can crop the status bar out of vertical order); it is not
    something this text-only fixture layer can close without capturing raw bounding boxes
    alongside the text dump.
    """
    path = os.path.join(FIXTURES_DIR, filename)
    with open(path, encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f if line.strip() != ""]
    return [w.OCRLine(t, i, None, 0.95, img_height=None) for i, t in enumerate(lines)]


class RealOcrFixtureTests(unittest.TestCase):
    """
    Part 2: runs parse_transaction_fields() against VERBATIM real PaddleOCR output
    (tests/fixtures/*.txt) rather than hand-typed synthetic OCRLine strings. Every prior
    test in this file tests the parser against assumptions about what OCR produces; these
    fixtures are what OCR actually produced for two real screenshots that failed in
    production despite passing synthetic tests that closely mirrored them - proof that
    synthetic fixtures alone cannot catch OCR-shaped failures (lines split, merged,
    dropped, or glyphs mis-read in ways a hand-typed string never reproduces).

    New rule: every future production parsing bug adds its real ocr_text/*.txt as a
    fixture here, with hand-verified expected values in tests/fixtures/expected.json.
    Synthetic tests stay (they're fast and precisely isolate one behavior at a time) but
    this layer is what would have caught both Failure A and Failure B before they shipped.
    """

    @classmethod
    def setUpClass(cls):
        with open(os.path.join(FIXTURES_DIR, "expected.json"), encoding="utf-8") as f:
            cls.expected = json.load(f)
        cls.field_pass = {}   # field name -> [pass_count, total_count]
        cls.app_pass = {}     # app name -> [pass_count, total_count]

    @classmethod
    def tearDownClass(cls):
        print("\n" + "=" * 60)
        print("RealOcrFixtureTests - per-field accuracy across all fixtures")
        print("=" * 60)
        for field, (passed, total) in sorted(cls.field_pass.items()):
            print(f"  {field:16s} {passed}/{total}")
        print("-" * 60)
        for app, (passed, total) in sorted(cls.app_pass.items()):
            print(f"  app={app:16s} {passed}/{total} fields correct")
        print("=" * 60)

    def _check_fixture(self, fixture_name):
        expected = self.expected[fixture_name]
        ocr_lines = load_ocr_fixture(fixture_name)
        fields = w.parse_transaction_fields(ocr_lines, fixture_name)
        amount = fields.pop("_amount_val")
        payment = w.is_payment(fields, amount, ocr_lines)
        sender, receiver, collision = w.resolve_transaction_parties(ocr_lines, fields)

        actual = {
            "Amount": amount, "Currency": fields["Currency"], "App": fields["App"],
            "Name": fields["Name"], "Sender": sender, "Receiver": receiver,
            "TxnID": fields["TxnID"], "UTR": fields["UTR"],
            "Date": fields["Date"], "Time": fields["Time"], "Status": fields["Status"],
            "is_payment": payment, "party_collision": collision, "Direction": fields["Direction"],
        }

        app_key = expected.get("App", "Unknown")
        for field, expected_val in expected.items():
            if field.startswith("_"):
                continue
            got = actual.get(field)
            passed = got == expected_val
            p, t = self.field_pass.get(field, [0, 0])
            self.field_pass[field] = [p + int(passed), t + 1]
            p2, t2 = self.app_pass.get(app_key, [0, 0])
            self.app_pass[app_key] = [p2 + int(passed), t2 + 1]
            with self.subTest(fixture=fixture_name, field=field):
                self.assertEqual(got, expected_val, f"{fixture_name}: field '{field}' expected {expected_val!r}, got {got!r}")

    def test_gpay_incoming_100_fixture(self):
        self._check_fixture("gpay_incoming_100.txt")

    def test_phonepe_incoming_60_garbled_fixture(self):
        self._check_fixture("phonepe_incoming_60_garbled.txt")

    def test_gpay_outgoing_1975_fixture(self):
        self._check_fixture("gpay_outgoing_1975.txt")

    def test_phonepe_outgoing_3000_fixture(self):
        # The wrong-value regression: originally produced Amount=5000.0 from an unrelated
        # fingerprint-enrollment promo banner instead of the real, twice-repeated 3000.
        self._check_fixture("phonepe_outgoing_3000.txt")

    def test_navi_branding_header_receiver_fixture(self):
        # Failure A: the bare "paid" trigger originally matched the branding header
        # "Paid securely on", extracting "securely on" as the receiver.
        self._check_fixture("navi_branding_header_receiver.txt")

    def test_gpay_amount_fragment_53_vs_135_fixture(self):
        # Failure B: a stray "53" (status-bar/battery noise) positioned before the real
        # amount "135" was originally selected as Amount instead of the closer, real value.
        self._check_fixture("gpay_amount_fragment_53_vs_135.txt")

    def test_gpay_battery_60_vs_amount_80_fixture(self):
        # Failure A: a status-bar battery percentage misread without its '%' glyph ('60')
        # was originally recorded as Amount instead of the real receipt value ('80').
        self._check_fixture("gpay_battery_60_vs_amount_80.txt")

    def test_phonepe_app_prefixed_identity_fixture(self):
        # Failure B: 'Credited to' / 'G Pay' / <interposed amount> / real UPI handle -
        # originally recorded Receiver='G Pay' instead of the real counterparty identity.
        self._check_fixture("phonepe_app_prefixed_identity.txt")

    def test_famapp_uuid_txnid_hyphen_fixture(self):
        # Reference ID Truncation task: a UUID-shaped TxnID ('TXN ID:' on its own line,
        # the full 36-char UUID on the next) was originally truncated to '019f8060' at the
        # first hyphen by a narrow [A-Za-z0-9]+ character-class cleaner.
        self._check_fixture("famapp_uuid_txnid_hyphen.txt")

    def test_famapp_uuid_split_across_lines_fixture(self):
        # A harder, related FamApp receipt where OCR splits the UUID itself mid-token
        # across two physical lines - NOT reconstructed (see expected.json's _source for
        # this fixture); locks in the safe, non-fabricating outcome.
        self._check_fixture("famapp_uuid_split_across_lines.txt")

    def test_phonepe_incoming_direction_aware_fixture(self):
        # The real receipt the Direction-Aware Sender/Receiver Resolution task's brief was
        # built around - locks in Sender/Receiver/Direction="In" together.
        self._check_fixture("phonepe_incoming_direction_aware.txt")

    def test_phonepe_incoming_direction_aware_fixture_2(self):
        self._check_fixture("phonepe_incoming_direction_aware_2.txt")

    def test_never_crashes_on_any_fixture(self):
        # Independent of field correctness - the pipeline must never raise on real,
        # possibly-garbled OCR text.
        for fixture_name in self.expected:
            with self.subTest(fixture=fixture_name):
                ocr_lines = load_ocr_fixture(fixture_name)
                fields = w.parse_transaction_fields(ocr_lines, fixture_name)
                amount = fields.pop("_amount_val")
                w.is_payment(fields, amount, ocr_lines)
                w.resolve_transaction_parties(ocr_lines, fields)


class LlmHybridFixtureTests(unittest.TestCase):
    """
    Part 8.4: four real production receipts, run through the actual HYBRID code path
    (rules -> trigger check -> merge), not just the rules pipeline RealOcrFixtureTests
    already covers. All four (battery-as-amount, G Pay-as-receiver, branding-header-as-
    payee, and - since the Direction-Aware Sender/Receiver task's Part 3 UI-chrome-label
    validator (_looks_like_ui_chrome_label) closed this specific rules gap - "Pay again"
    button text taken as payee) are now fixed by rules alone; all four are included here to
    prove the trigger correctly stays silent and never needlessly calls the LLM (Part 6.1)
    even when handed a bad canned response. The Ollama client is fully mocked throughout -
    a canned, pre-verified response stands in for a real model call.
    """

    def _run_hybrid(self, fixture_name, canned_llm_fields):
        ocr_lines = load_ocr_fixture(fixture_name)
        fields = w.parse_transaction_fields(ocr_lines, fixture_name)
        amount_val = fields.pop("_amount_val")
        amount_flags = fields.pop("_amount_flags")
        receiver_flags = fields.pop("_receiver_flags")
        fields.pop("_maximal_token_flags")
        fields.pop("_amount_source_score")
        suspicion = set(amount_flags) | set(receiver_flags)
        settings = le.OllamaSettings(enabled=True, model="qwen2.5:1.5b", host="http://localhost:11434", timeout_seconds=60)
        triggered = w._should_try_llm_fallback(fields, amount_val, suspicion)
        with patch.object(le, "extract_fields_via_llm", return_value=_llm_result(fields=canned_llm_fields)) as mock_call:
            if triggered:
                fields, amount_val, resolved, extra_flags = w._run_llm_fallback(
                    ocr_lines, fields, amount_val, settings, fixture_name, "test", suspicion
                )
        sender, receiver, collision = w.resolve_transaction_parties(ocr_lines, fields)
        return fields, amount_val, sender, receiver, collision, triggered

    def test_pay_again_button_as_payee_resolved_by_hybrid_path(self):
        # "Pay again" is now rejected directly by _looks_like_ui_chrome_label (Part 3 of
        # the Direction-Aware task) - rules resolve this correctly on their own, so the
        # canned LLM response below is never even consulted (triggered=False).
        canned = {
            "amount": "20", "currency": "₹", "payer_name": None, "payee_name": "Mr Mohammed Ibrahim",
            "payer_upi_id": None, "payee_upi_id": "bharatpe.9c0z0d0l1z281387@unitype",
            "date": "6 Jul 2026", "time": "12:43 pm", "transaction_id": "655393775857", "utr": None,
            "app": "Google Pay", "status": "Completed", "direction": "outgoing", "bank_name": "Union Bank of India",
        }
        fields, amount_val, sender, receiver, collision, triggered = self._run_hybrid(
            "gpay_pay_again_button_as_payee.txt", canned
        )
        self.assertFalse(triggered)
        self.assertEqual(fields["Name"], "Mr Mohammed Ibrahim")
        self.assertNotEqual(fields["Name"], "Pay again")
        self.assertEqual(amount_val, 20.0)

    def test_battery_as_amount_still_correct_through_hybrid_path(self):
        # Rules already resolve this correctly (Amount=80.0) - the trigger must stay silent,
        # so even a bad canned LLM value ("60") is never consulted at all.
        fields, amount_val, sender, receiver, collision, triggered = self._run_hybrid(
            "gpay_battery_60_vs_amount_80.txt", {"amount": "60"}
        )
        self.assertFalse(triggered)
        self.assertEqual(amount_val, 80.0)
        self.assertNotEqual(amount_val, 60.0)

    def test_g_pay_as_receiver_still_correct_through_hybrid_path(self):
        fields, amount_val, sender, receiver, collision, triggered = self._run_hybrid(
            "phonepe_app_prefixed_identity.txt", {"payee_name": "G Pay"}
        )
        self.assertFalse(triggered)
        self.assertNotEqual(receiver, "G Pay")

    def test_branding_header_as_payee_still_correct_through_hybrid_path(self):
        fields, amount_val, sender, receiver, collision, triggered = self._run_hybrid(
            "navi_branding_header_receiver.txt", {"payee_name": "securely on"}
        )
        self.assertFalse(triggered)
        self.assertEqual(fields["Name"], "P N SRI NITHYA")
        self.assertNotEqual(fields["Name"], "securely on")


class TelegramNotificationTests(unittest.TestCase):
    """
    Inbox/done/failed/not_payment Telegram status notifications (see telegram_notify.py,
    the shared module both watch_ocr.py and telegram_bot.py send through). Only ever
    tests message-BUILDING (pure string functions) and send_telegram_message with a
    mocked/absent config or a mocked network layer - never a real HTTP call, matching the
    same constraint every other Telegram-adjacent test in this suite already follows (see
    TelegramSenderReceiverTests' docstring - this deployment has a live bot token).
    """

    def test_build_inbox_notification_contains_required_fields(self):
        text = tn.build_inbox_notification("TG_20260101_120000_1_test.jpg", received_at="2026-01-01 12:00:00")
        self.assertIn("New Image Received", text)
        self.assertIn("Filename: TG_20260101_120000_1_test.jpg", text)
        self.assertIn("Saved in: inbox", text)
        self.assertIn("Time: 2026-01-01 12:00:00", text)

    def test_build_done_notification_contains_required_fields(self):
        text = tn.build_done_notification(
            "x.jpg", amount="130.00", receiver="Sunkari Bhargavi", bank="Union Bank of India",
            transaction_id="019f8060-8ad2-7a19-a5f9-709214ab447c", date="2026-07-20", time_="22:03",
            ocr_confidence=92.5, status="Completed",
        )
        self.assertIn("Payment Processed Successfully", text)
        self.assertIn("Saved in: done", text)
        self.assertIn("Amount: ₹130.00", text)
        self.assertIn("Receiver: Sunkari Bhargavi", text)
        self.assertIn("Bank: Union Bank of India", text)
        self.assertIn("Transaction ID: 019f8060-8ad2-7a19-a5f9-709214ab447c", text)
        self.assertIn("Date: 2026-07-20", text)
        self.assertIn("Time: 22:03", text)
        self.assertIn("OCR Confidence: 92%", text)
        self.assertIn("Status: Completed", text)

    def test_build_done_notification_handles_missing_ocr_confidence(self):
        text = tn.build_done_notification(
            "x.jpg", amount="100.00", receiver="Someone", bank=w.UNKNOWN,
            transaction_id="123456", date="2026-01-01", time_="10:00",
            ocr_confidence=None, status="Completed",
        )
        self.assertIn("OCR Confidence: N/A", text)

    def test_build_failed_notification_single_reason(self):
        text = tn.build_failed_notification("x.jpg", ["Unexpected exception: division by zero"])
        self.assertIn("Processing Failed", text)
        self.assertIn("Saved in: failed", text)
        self.assertIn("Reason: Unexpected exception: division by zero", text)

    def test_build_not_payment_notification_multiple_reasons_all_included(self):
        text = tn.build_not_payment_notification("x.jpg", [
            "No amount detected",
            "No payment reference (Transaction ID/UTR/Reference Number) found",
        ])
        self.assertIn("Not a Payment Screenshot", text)
        self.assertIn("Saved in: not_payment", text)
        self.assertIn("No amount detected", text)
        self.assertIn("No payment reference (Transaction ID/UTR/Reference Number) found", text)
        self.assertIn("Reasons:", text)  # plural label whenever there's more than one

    def test_send_telegram_message_never_calls_network_when_unconfigured(self):
        with patch.object(tn, "load_telegram_settings", return_value=(None, None)):
            with patch("urllib.request.urlopen") as mock_urlopen:
                result = tn.send_telegram_message("test message")
        self.assertFalse(result)
        mock_urlopen.assert_not_called()

    def test_send_telegram_message_never_raises_on_network_failure(self):
        with patch.object(tn, "load_telegram_settings", return_value=("fake-token", "12345")):
            with patch("urllib.request.urlopen", side_effect=Exception("network down")):
                result = tn.send_telegram_message("test message")  # must not raise
        self.assertFalse(result)

    def test_send_telegram_message_posts_to_configured_chat_when_available(self):
        with patch.object(tn, "load_telegram_settings", return_value=("fake-token", "12345")):
            with patch("urllib.request.urlopen") as mock_urlopen:
                mock_urlopen.return_value.__enter__.return_value.read.return_value = b"{}"
                result = tn.send_telegram_message("hello")
        self.assertTrue(result)
        mock_urlopen.assert_called_once()

    def test_notify_telegram_success_still_never_touches_network_when_unconfigured(self):
        # notify_telegram_success now delegates to telegram_notify.send_telegram_message -
        # confirms that refactor didn't reopen a path to a real network call in tests.
        row_dict = {
            "Date": "2026-01-01", "Time": "10:00", "Name": "Some Merchant",
            "SenderBank": w.UNKNOWN, "TxnID": "TXN1", "UTR": w.UNKNOWN,
            "Currency": "Rs", "Amount": "10.00", "Sender": "Srinithya",
        }
        with patch.object(tn, "load_telegram_settings", return_value=(None, None)):
            with patch("urllib.request.urlopen") as mock_urlopen:
                w.notify_telegram_success(row_dict)
        mock_urlopen.assert_not_called()


class DirectionAwarePartyResolutionTests(unittest.TestCase):
    """
    Direction-Aware Sender/Receiver Resolution task. detect_direction() determines In/Out/
    Unknown from the receipt's own label vocabulary alone (never from App - Part 4);
    resolve_transaction_parties() then assigns Sender/Receiver from the direction-
    appropriate anchor (Part 2). Part 0.1: fields["Name"] keeps its existing, unchanged
    counterparty semantics throughout - only the message-facing Sender/Receiver logic and
    the new Direction field are new here.
    """

    def test_incoming_sender_from_received_from_receiver_from_credited_to(self):
        ocr_lines = make_lines([
            "Transaction Successful",
            "Received from", "XXXXXXXX8707", "+918790088707", "₹300",
            "Credited to", "GPay • srinithyanyapathi12@oksbi",
            "PhonePe Transaction ID", "T2601111434489934773085",
            "UTR", "397191040205",
        ])
        fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
        amount = fields.pop("_amount_val")
        sender, receiver, collision = w.resolve_transaction_parties(ocr_lines, fields)

        self.assertEqual(sender, "XXXXXXXX8707")
        self.assertNotEqual(sender, w.UNKNOWN)
        self.assertNotEqual(receiver, "XXXXXXXX8707")
        self.assertNotIn("GPay", receiver)
        self.assertNotEqual(sender, receiver)
        self.assertEqual(fields["Direction"], "In")
        self.assertEqual(fields["Name"], "XXXXXXXX8707")   # counterparty - unchanged
        self.assertEqual(fields["TxnID"], "T2601111434489934773085")
        self.assertEqual(fields["UTR"], "397191040205")
        self.assertEqual(amount, 300.0)

    def test_outgoing_phonepe_unchanged(self):
        ocr_lines = make_lines([
            "Transaction Successful", "Paid to", "D LAHARI VARMA", "₹100",
            "PhonePe Transaction ID", "T2607101908111719813488",
            "Debited From", "XXXXXXXXXXXX1058",
        ])
        fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
        fields.pop("_amount_val")
        sender, receiver, collision = w.resolve_transaction_parties(ocr_lines, fields)
        self.assertEqual(fields["SenderBank"], "XXXXXXXXXXXX1058")
        self.assertEqual(sender, "Current User")
        self.assertEqual(receiver, "D LAHARI VARMA")
        self.assertFalse(collision)

    def test_credited_to_never_resolves_as_sender_on_any_app(self):
        for app_hint in ("PhonePe", "Google Pay", "Paytm"):
            with self.subTest(app=app_hint):
                ocr_lines = make_lines([
                    app_hint, "Transaction Successful",
                    "Received from", "XXXXXXXX1234",
                    "Credited to", "Some Merchant Name",
                ])
                fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
                fields.pop("_amount_val")
                sender, receiver, collision = w.resolve_transaction_parties(ocr_lines, fields)
                self.assertNotEqual(sender, "Some Merchant Name")

    def test_debited_from_never_resolves_as_receiver_on_any_app(self):
        for app_hint in ("PhonePe", "Google Pay", "Paytm"):
            with self.subTest(app=app_hint):
                ocr_lines = make_lines([
                    app_hint, "Transaction Successful",
                    "Paid to", "Some Merchant Name", "₹100",
                    "Debited From", "XXXXXXXXXXXX9999",
                ])
                fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
                fields.pop("_amount_val")
                sender, receiver, collision = w.resolve_transaction_parties(ocr_lines, fields)
                self.assertNotEqual(receiver, "XXXXXXXXXXXX9999")

    def test_both_directional_markers_present_nearest_to_amount_wins_and_flagged(self):
        ocr_lines = make_lines([
            "Transaction Successful",
            "Received from", "Old Unrelated Note",
            "Paid to", "Store XYZ", "₹500", "Completed",
        ])
        direction, flags = w.detect_direction(ocr_lines, amount_val=500.0)
        self.assertEqual(direction, "Out")  # "Paid to" (idx 3) is nearer the ₹500 (idx 5) than "Received from" (idx 1)
        self.assertIn("direction_ambiguous", flags)

    def test_no_directional_marker_direction_unknown_not_assumed_outgoing(self):
        ocr_lines = make_lines([
            "Navi UPI", "Payment successful", "to", "P N SRI NITHYA", "₹300",
            "Paid via Navi UPI", "from", "AKUNOORU VASANTHI", "UPI txn ID :", "532968607258",
        ])
        fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
        fields.pop("_amount_val")
        self.assertEqual(fields["Direction"], w.UNKNOWN)

    def test_configured_handle_substituted_and_flagged(self):
        sender, receiver, flags = w.apply_identity_config(
            "XXXXXXXX8707", "srinithyanyapathi12@oksbi",
            {"srinithyanyapathi12@oksbi": "Srinithya Nyapathi"},
        )
        self.assertEqual(receiver, "Srinithya Nyapathi")
        self.assertEqual(sender, "XXXXXXXX8707")
        self.assertIn("identity_from_config", flags)

    def test_unconfigured_handle_used_verbatim_never_derived_name(self):
        sender, receiver, flags = w.apply_identity_config(
            "XXXXXXXX8707", "someoneelse99@oksbi", {"srinithyanyapathi12@oksbi": "Srinithya Nyapathi"},
        )
        self.assertEqual(receiver, "someoneelse99@oksbi")
        self.assertNotIn("identity_from_config", flags)

    def test_party_name_and_upi_handle_both_present_both_captured(self):
        ocr_lines = make_lines([
            "PhonePe", "Payment Successful", "Paid to John Doe", "₹500",
            "UPI ID: john.doe99@oksbi", "Transaction ID TXN12345678",
        ])
        fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
        fields.pop("_amount_val")
        self.assertEqual(fields["Name"], "John Doe")
        self.assertEqual(fields["UPIID"], "john.doe99@oksbi")

    def test_sender_receiver_identical_collision_flagged_weaker_set_unknown(self):
        ocr_lines = make_lines(["Transaction Successful", "Received from", "XXXXXXXX3759"])
        fields = w.parse_transaction_fields(ocr_lines, "x.jpg")
        fields.pop("_amount_val")
        sender, receiver, collision = w.resolve_transaction_parties(ocr_lines, fields)
        self.assertEqual(sender, "XXXXXXXX3759")
        self.assertEqual(receiver, w.UNKNOWN)
        self.assertTrue(collision)

    def test_every_part3_label_rejected_as_party_name(self):
        labels = [
            "Transaction Successful", "Transfer Details", "View History", "Contact Support",
            "Contact PhonePe Support", "Contact Google Pay Support", "Share Receipt",
            "Paid Successfully", "Processing", "Send Again", "Split Expense", "Pay again",
            "Having issues?", "Banking Name", "Powered by", "Bank Name", "Powered by ads",
        ]
        for label in labels:
            with self.subTest(label=label):
                self.assertFalse(w._party_validator(label), f"{label!r} should never be a valid party identity")
                self.assertTrue(w._looks_like_ui_chrome_label(label), f"{label!r} should be recognized as UI chrome")


class DuplicateDetectionTests(unittest.TestCase):
    """
    Duplicate Detection & File Processing task. Level 1 (compute_image_hash/
    load_processed_hashes/save_processed_hash) and Level 2 (_find_duplicate_transaction)
    are tested directly against temp files/CSVs - never the real project's
    processed_hashes.json/transactions.csv (patched via CSV_FILE/PROCESSED_HASHES_JSON for
    the duration of each test), and never touching PaddleOCR, the network, or
    notify_telegram_success(), matching every other test in this suite.
    """

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)

    def _write_temp_image(self, name, content=b"fake image bytes for hashing"):
        path = os.path.join(self._tmpdir.name, name)
        with open(path, "wb") as f:
            f.write(content)
        return path

    def _row(self, **overrides):
        row = {
            "Date": "2026-01-01", "Time": "10:00", "App": "PhonePe", "Name": "D LAHARI VARMA",
            "UPIID": w.UNKNOWN, "SenderUPIID": w.UNKNOWN, "Direction": "Out", "CountsAsPayment": "Yes",
            "Amount": "100.00", "Currency": "₹", "TxnID": w.UNKNOWN, "TxnIDType": w.UNKNOWN,
            "UTR": w.UNKNOWN, "ReferenceNumber": w.UNKNOWN, "BankName": w.UNKNOWN, "SenderBank": w.UNKNOWN,
            "Status": "Completed", "PaymentMethod": w.UNKNOWN, "Remarks": w.UNKNOWN,
            "SourceFile": "a.jpg", "OCRFile": "a.txt", "Sender": "someone", "ProcessedAt": "2026-01-01T10:00:00",
            "Verified": "No", "ExtractionMethod": "rules", "SchemaVersion": w.CSV_SCHEMA_VERSION, "Flags": "",
        }
        row.update(overrides)
        return row

    # --- Level 1: SHA-256 image hash ---

    def test_compute_image_hash_is_deterministic_for_same_bytes(self):
        path1 = self._write_temp_image("one.jpg", b"identical content")
        path2 = self._write_temp_image("two.jpg", b"identical content")
        self.assertEqual(w.compute_image_hash(path1), w.compute_image_hash(path2))

    def test_compute_image_hash_differs_for_different_bytes(self):
        path1 = self._write_temp_image("one.jpg", b"content A")
        path2 = self._write_temp_image("two.jpg", b"content B")
        self.assertNotEqual(w.compute_image_hash(path1), w.compute_image_hash(path2))

    def test_same_file_uploaded_twice_second_hash_recognized_as_duplicate(self):
        hashes_path = os.path.join(self._tmpdir.name, "processed_hashes.json")
        with patch.object(w, "PROCESSED_HASHES_JSON", hashes_path):
            path = self._write_temp_image("receipt.jpg", b"a real receipt's bytes")
            h1 = w.compute_image_hash(path)
            self.assertNotIn(h1, w.load_processed_hashes())
            w.save_processed_hash(h1)
            # Second upload, same bytes, different filename entirely.
            path2 = self._write_temp_image("receipt_copy_renamed.png", b"a real receipt's bytes")
            h2 = w.compute_image_hash(path2)
            self.assertEqual(h1, h2)
            self.assertIn(h2, w.load_processed_hashes())

    def test_processed_hashes_survive_reload_not_only_in_ram(self):
        hashes_path = os.path.join(self._tmpdir.name, "processed_hashes.json")
        with patch.object(w, "PROCESSED_HASHES_JSON", hashes_path):
            w.save_processed_hash("abc123")
        # Fresh call, simulating a restart - reads from disk, not any in-RAM state.
        with patch.object(w, "PROCESSED_HASHES_JSON", hashes_path):
            reloaded = w.load_processed_hashes()
        self.assertIn("abc123", reloaded)

    def test_load_processed_hashes_empty_when_file_absent(self):
        with patch.object(w, "PROCESSED_HASHES_JSON", os.path.join(self._tmpdir.name, "nope.json")):
            self.assertEqual(w.load_processed_hashes(), set())

    # --- Level 2: transaction-level duplicate (CSV) ---

    def _csv_path(self):
        return os.path.join(self._tmpdir.name, "transactions.csv")

    def _write_csv(self, rows):
        import csv as csv_module
        path = self._csv_path()
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv_module.DictWriter(f, fieldnames=w.CSV_FIELDNAMES, extrasaction='ignore')
            writer.writeheader()
            for r in rows:
                normalized = r.copy()
                if "Receiver" not in normalized or "Sender" not in normalized:
                    sender_val, receiver_val = w.resolve_parties_from_row(normalized)
                    normalized["Sender"] = sender_val if sender_val != w.UNKNOWN else ""
                    normalized["Receiver"] = receiver_val if receiver_val != w.UNKNOWN else ""
                if "Transaction ID" not in normalized:
                    txn_id = w.resolve_txnid_from_row(normalized)
                    normalized["Transaction ID"] = txn_id if txn_id != w.UNKNOWN else ""
                if "S.No" not in normalized:
                    normalized["S.No"] = "1"
                writer.writerow(normalized)
        return path

    def test_duplicate_txnid_detected(self):
        self._write_csv([self._row(TxnID="TXN111")])
        with patch.object(w, "CSV_FILE", self._csv_path()):
            reason = w._find_duplicate_transaction(self._row(TxnID="TXN111", SourceFile="b.jpg"))
        self.assertIsNotNone(reason)
        self.assertIn("Date+Time+Sender+Receiver+Amount+TransactionID", reason)

    def test_unknown_txnid_falls_back_to_amount_date_time_name(self):
        self._write_csv([self._row(TxnID=w.UNKNOWN, Amount="500.00", Date="2026-02-02", Time="11:00", Name="Ramesh Kumar")])
        with patch.object(w, "CSV_FILE", self._csv_path()):
            reason = w._find_duplicate_transaction(
                self._row(TxnID=w.UNKNOWN, Amount="500.00", Date="2026-02-02", Time="11:00", Name="Ramesh Kumar", SourceFile="b.jpg")
            )
        self.assertIsNotNone(reason)
        self.assertIn("Date+Time+Sender+Receiver+Amount+TransactionID", reason)

    def test_different_screenshots_of_same_transaction_caught_via_txnid(self):
        # Two genuinely different image files (different bytes -> Level 1 would NOT catch
        # this) but the same underlying payment - Level 2's TxnID match still catches it.
        self._write_csv([self._row(TxnID="TXN999")])
        with patch.object(w, "CSV_FILE", self._csv_path()):
            reason = w._find_duplicate_transaction(self._row(TxnID="TXN999", SourceFile="different_crop.jpg"))
        self.assertIsNotNone(reason)

    def test_different_payments_same_amount_both_allowed(self):
        self._write_csv([self._row(TxnID=w.UNKNOWN, Amount="500.00", Date="2026-02-02", Time="11:00", Name="Ramesh Kumar")])
        with patch.object(w, "CSV_FILE", self._csv_path()):
            reason = w._find_duplicate_transaction(
                self._row(TxnID=w.UNKNOWN, Amount="500.00", Date="2026-02-03", Time="12:00", Name="Suresh Babu", SourceFile="b.jpg")
            )
        self.assertIsNone(reason)

    def test_different_txnids_same_date_time_both_allowed(self):
        self._write_csv([self._row(TxnID="TXN_A", Date="2026-02-02", Time="11:00")])
        with patch.object(w, "CSV_FILE", self._csv_path()):
            reason = w._find_duplicate_transaction(
                self._row(TxnID="TXN_B", Date="2026-02-02", Time="11:00", SourceFile="b.jpg")
            )
        self.assertIsNone(reason)

    def test_no_csv_file_yet_never_a_duplicate(self):
        with patch.object(w, "CSV_FILE", os.path.join(self._tmpdir.name, "does_not_exist.csv")):
            self.assertIsNone(w._find_duplicate_transaction(self._row()))

    def test_try_write_row_once_writes_new_row_and_skips_duplicate(self):
        with patch.object(w, "CSV_FILE", self._csv_path()):
            first = w._try_write_row_once(self._row(TxnID="TXN777", SourceFile="a.jpg"))
            second = w._try_write_row_once(self._row(TxnID="TXN777", SourceFile="b.jpg"))
        self.assertEqual(first, "written")
        self.assertEqual(second, "duplicate")
        with open(self._csv_path(), encoding="utf-8-sig") as f:
            import csv as csv_module
            rows = list(csv_module.DictReader(f))
        self.assertEqual(len(rows), 1)  # only one row ever written, exactly the point


if __name__ == "__main__":
    unittest.main(verbosity=2)
