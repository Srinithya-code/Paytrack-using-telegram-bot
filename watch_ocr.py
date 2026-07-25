import os
import sys
import re
import csv
import json
import time
import math
import shutil
import logging
import traceback
import atexit
import subprocess
import configparser
import urllib.request
import urllib.parse
import hashlib
from datetime import datetime
from logging.handlers import RotatingFileHandler
from paddleocr import PaddleOCR

import llm_extract
import telegram_notify

try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except Exception:
    CV2_AVAILABLE = False

# =====================================================================
# CONFIGURATION BLOCK - FIELD ALIASES, PATTERNS, TRIGGERS, AND SETTINGS
# =====================================================================
#
# This parser is app-independent by design: instead of hardcoded layouts
# or fixed coordinates for a single UPI app, every field is identified by
# a set of label ALIASES (semantic meaning) searched across the OCR text,
# combined with light validation of the value that follows. Adding
# support for a new/future UPI app is usually just adding a keyword to
# one of the lists below - no code changes required.

# Polling interval and folder paths
POLL_INTERVAL = 5  # seconds
INBOX_DIR = "inbox"
OCR_TEXT_DIR = "ocr_text"
DONE_DIR = "done"
NOT_PAYMENT_DIR = "not_payment"
FAILED_DIR = "failed"
LLM_OUTPUT_DIR = "llm_output"  # raw LLM responses + merge/rejection audit trail (see Part 5 Ollama integration)
PREPROCESS_DIR = "_preprocess_tmp"  # transient, cleaned up after every image
CSV_FILE = "transactions.csv"
PROCESSED_JSON = "processed.json"
# Level 1 duplicate detection (Duplicate Detection & File Processing task): SHA-256 hashes
# of every image byte-for-byte already handled, independent of filename - a re-upload or
# copy under a different name still hashes identically and is caught here, before OCR ever
# runs. Kept as its own file (not merged into processed.json), matching this project's
# existing pattern of one single-purpose JSON file per concern.
PROCESSED_HASHES_JSON = "processed_hashes.json"
PENDING_WRITES_FILE = "pending_writes.json"  # rows waiting because the CSV was locked (e.g. open in Excel)
LOCK_FILE = "watch_ocr.lock"  # prevents two copies of this program running at once
CONFIG_FILE = "config.ini"
LOG_FILE = "ocr_log.txt"

UNKNOWN = "Unknown"  # returned whenever a field cannot be verified with enough confidence - never a guess

# Minimum confidence (0.0-1.0) a field needs to be accepted; below this it becomes "Unknown".
MIN_CONFIDENCE = 0.30

# Receiver/payee name triggers. Covers PhonePe/GPay/Paytm/BHIM/CRED/etc. phrasing.
# Split into two tiers: the unambiguous multi-word labels below may have their value
# split onto the next OCR line (safe - "Paid to" is never itself a value). The bare
# single-word triggers ("to", "paid") are far more likely to land on an unrelated line
# (e.g. an amount like "Paid Rs.300") so they only ever accept a same-line match.
PAYEE_STRONG_TRIGGERS = [
    "paid to",
    "sent to",
    "payment to",
    "transferred to",
    "received from",  # incoming-payment counterparty (e.g. PhonePe "Received from XXXXXXXX6425")
    "beneficiary name",
    "beneficiary",
    "recipient",
    "receiver name",
    "receiver",
    "merchant",
]
# NOTE: "credited to" is deliberately NOT a trigger - on incoming-payment receipts it
# describes the OWN linked account being credited ("Credited to G Pay -
# srinithyanyapathi12@oksbi"), never the counterparty's name; "received from" above is the
# correct counterparty signal for that same receipt shape.
PAYEE_WEAK_TRIGGERS = ["to", "paid"]

# Direction-of-transfer marker vocabulary (Direction-Aware Sender/Receiver Resolution
# task) - used ONLY by detect_direction()/resolve_transaction_parties() for the Telegram
# message's Sender/Receiver and the CSV Direction column. Deliberately separate from
# PAYEE_STRONG_TRIGGERS above (which decides CSV "Name" - the counterparty - and must keep
# its own, unchanged semantics per Part 0.1: "credited to" is a real DIRECTION marker here
# even though it is not, and must never become, a Name trigger).
INCOMING_DIRECTION_MARKERS = [
    "received from", "collected from", "money received from",
    "credited to", "deposited to", "received in", "credited",
]
OUTGOING_DIRECTION_MARKERS = [
    "paid to", "sent to", "transferred to", "payment to",
    "debited from", "paid from", "debited",
]
# Anchor phrases used to actually RESOLVE the sender/receiver value once direction is
# known (Part 2) - a narrower subset of the direction markers above: only the labels that
# are genuinely followed by a party identity, never the bare "credited"/"debited" verb
# forms (which appear alone in some receipts with no anchor value at all).
INCOMING_SENDER_TRIGGERS = ["received from", "collected from", "money received from"]
INCOMING_RECEIVER_TRIGGERS = ["credited to", "deposited to", "received in"]
OUTGOING_RECEIVER_TRIGGERS = ["paid to", "sent to", "transferred to", "payment to"]
OUTGOING_SENDER_TRIGGERS = ["debited from", "paid from", "from account"]
PAYEE_TRIGGERS = PAYEE_STRONG_TRIGGERS + PAYEE_WEAK_TRIGGERS  # kept for backward-compatible customization (see README)
# Standalone-line labels: the ENTIRE OCR line must equal one of these (not a substring
# match anywhere in the line) before its next line is treated as the value. This is the
# only safe way to use a single generic word as a receiver label - e.g. Paytm's
# "For\n<merchant>" pattern, or Navi's lowercase "to\n<name>" / "from\n<name>" pattern. A
# plain substring alias like the others above would false-fire on totally unrelated text
# ("for using PhonePe", "thanks for paying", "valid for 30 mins").
PAYEE_STANDALONE_LABEL_TRIGGERS = ["for", "to"]

# UPI ID / VPA aliases
UPI_ID_LABEL_ALIASES = [
    "virtual payment address",
    "upi address",
    "upi id",
    "vpa",
]
UPI_HANDLE_RE = re.compile(r"^[\w.\-]{2,}@[a-zA-Z]{2,}$")

# Transaction ID vs UTR - kept as two completely separate alias sets so one can
# never be mistaken for (or copied into) the other. This directly fixes the
# historical bug where UTR values were leaking into the Transaction ID column.
# NOTE: "google transaction id" is deliberately NOT in this list - GPay shows both a "UPI
# Transaction ID" (the real cross-bank/NPCI reference) and a "Google Transaction ID" (an
# internal Google-only reference) on the same receipt; only the former should ever be
# stored as TxnID. GOOGLE_TXN_ID_EXCLUDE_RE below also stops that line from matching the
# generic "transaction id" alias (which is otherwise a substring of "Google transaction ID").
TRANSACTION_ID_LABEL_ALIASES = [
    "upi transaction id",
    "phonepe transaction id",
    "bank transaction id",
    "upi txn id",
    "transaction reference id",
    "transaction reference number",
    "transaction number",
    "transaction id",
    "txn number",
    "txn id",
    "order id",
    "payment id",
]
GOOGLE_TXN_ID_EXCLUDE_RE = re.compile(r"google\s+transaction\s+id", re.IGNORECASE)
# Per-app Transaction ID label, tried BEFORE the generic alias list above (see
# extract_reference_ids) - lets each app's own wording win even when a receipt happens to
# show multiple ID-shaped lines. Falls back to the generic list when the app couldn't be
# identified, or its own label isn't present on this particular receipt.
APP_TRANSACTION_ID_ALIASES = {
    "PhonePe": ["phonepe transaction id"],
    "Google Pay": ["upi transaction id"],
    "Paytm": ["order id"],
    "BHIM": ["transaction id"],
    "Amazon Pay": ["transaction id"],
    "CRED": ["transaction id"],
    "SuperMoney": ["transaction id"],
    "Navi": ["upi txn id"],
    "WhatsApp Pay": ["transaction id"],
}
UTR_LABEL_ALIASES = [
    "upi reference number",
    "bank reference number",
    "upi ref no",
    "upi ref number",
    "bank reference no",
    "utr number",
    "utr no",
    "utr",
    "rrn",  # Retrieval Reference Number - bank-side equivalent of a UTR
]
# Generic "Reference Number" wording that isn't already qualified as UPI/Bank/UTR above.
REFERENCE_NUMBER_LABEL_ALIASES = [
    "reference number",
    "reference id",
    "reference no",
    "ref no",
]
# Leading/trailing punctuation stripped off a reference-ID token (never internal
# punctuation - a UUID's or Google transaction ID's hyphens/underscores are part of the
# value, not noise around it). See id_cleaner in extract_reference_ids.
_REF_ID_EDGE_PUNCT = ":,;'\"()[]{}"
# Common OCR letter/digit confusions. Applied narrowly (see _try_ocr_digit_correction) -
# only to normalize an otherwise-valid canonical UTR shape, never to Transaction ID or
# any other field, since letters are often legitimately part of those formats.
OCR_DIGIT_CONFUSION_MAP = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "S": "5", "B": "8", "G": "6"})

# Bank name aliases (receiver/beneficiary side vs sender/debited side).
# Deliberately excludes a bare "bank" alias: real bank names are usually written as
# "<Name> Bank" (e.g. "HDFC Bank", "State Bank of India") with "bank" as a SUFFIX of the
# value, not a "Label: Value" prefix - see the whole-line fallback in extract_bank_name.
BANK_NAME_LABEL_ALIASES = [
    "beneficiary bank",
    "receiver bank",
    "credited to bank",
    "bank name",
]
SENDER_BANK_LABEL_ALIASES = [
    "debited from",
    "paid from",
    "sender bank",
    "source bank",
    "from bank",
    "account debited from",
]

# Payment status aliases -> matched case-insensitively but the ORIGINAL text is kept verbatim
STATUS_KEYWORDS = [
    "payment successful",
    "transaction successful",
    "payment completed",
    "transaction completed",
    "payment failed",
    "transaction failed",
    "payment pending",
    "transaction pending",
    "successful",
    "completed",
    "failed",
    "pending",
]
# Used only for detect_multiple_receipts() - a genuine single receipt shows a status
# phrase or an ID label exactly once; seeing either twice suggests two receipts stacked
# in one screenshot (e.g. a gallery collage or two screenshots merged together).
MULTI_RECEIPT_STATUS_RE = re.compile(
    r"payment (successful|completed|failed)|transaction (successful|completed|failed)", re.IGNORECASE
)
# Kept as separate patterns (not one alternation) - a single normal receipt legitimately
# shows ONE "Transaction ID" line AND ONE "UTR" line together; only a repeat of the SAME
# label type is a multi-receipt signal, not the co-occurrence of different ones.
MULTI_RECEIPT_TXNID_LABEL_RE = re.compile(r"\b(transaction id|txn id)\b", re.IGNORECASE)
MULTI_RECEIPT_UTR_LABEL_RE = re.compile(r"\butr\b", re.IGNORECASE)

PAYMENT_METHOD_LABEL_ALIASES = [
    "payment mode",
    "paid using",
    "payment method",
    "paid via",
]
PAYMENT_METHOD_KEYWORDS = [
    "debit card",
    "credit card",
    "net banking",
    "wallet",
]
# "UPI" is handled by its own pattern with a negative lookahead so a "UPI ID:" / "UPI
# Address:" label line is never mistaken for "paid via UPI" payment-method wording.
PAYMENT_METHOD_UPI_RE = re.compile(r"\bupi\b(?!\s*(?:id|address))", re.IGNORECASE)

REMARKS_LABEL_ALIASES = [
    "remarks",
    "note",
    "message",
    "description",
]

# Brand keywords for App classification (semantic content match, not layout/position based).
# Extend this list to support any future UPI app - no other code changes needed.
APP_BRANDS = {
    "PhonePe": ["phonepe", "ybl", "axl", "ibe"],
    "Google Pay": ["google pay", "gpay", "tez", "okaxis", "okhdfcbank", "oksbi", "okicici"],
    "Paytm": ["paytm"],
    "BHIM": ["bhim upi", "bhim"],
    "Amazon Pay": ["amazon pay", "amazonpay", "apl"],
    "CRED": ["cred upi", "cred"],
    "SuperMoney": ["supermoney", "super money"],
    "Navi": ["navi upi", "navi"],
    "WhatsApp Pay": ["whatsapp pay", "wa upi"],
    "PayPal": ["paypal"],
}

# Date format patterns (Day-first, Indian standard preference)
# Configured as tuples: (regex_pattern, type_key)
DATE_PATTERNS = [
    (r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", "YMD"),
    (r"\b(\d{1,2})[-/](\d{1,2})[-/](\d{4})\b", "DMY"),
    (r"\b(\d{1,2})\s+([a-zA-Z]{3,})\s+(\d{4})\b", "DMnameY"),
    (r"\b([a-zA-Z]{3,})\s+(\d{1,2}),?\s+(\d{4})\b", "MnameDY"),
]

MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

# Timestamp label priority, per spec:
# 1. Payment Completed  2. Paid On  3. Transaction Time  4. Receipt
# Device/status-bar clocks are excluded entirely (see is_probable_status_bar_line).
TIMESTAMP_PRIORITY_LABELS = [
    ["payment completed", "payment successful on"],
    ["paid on", "completed on"],
    ["transaction time", "transaction date"],
    ["receipt", "generated on"],
]
TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})(?::\d{2})?\s*([AaPp]\.?[Mm]\.?)?\b")
# A date/time candidate on a line carrying any of these is almost certainly a chat bubble,
# notification, or gallery/screenshot overlay timestamp, not the receipt's own timestamp -
# excluded even from the last-resort fallback tier.
NEGATIVE_TIMESTAMP_CONTEXT = ["forwarded", "delivered", "seen", "typing", "online", "last seen", "screenshot"]

# Key symbols used to identify currency amounts (includes common OCR misreads of the Rupee sign)
RUPEE_MARKERS = ["₹", "rs", "inr", "r5", "ks", "1nr", "rs.", "ks."]
# Only used to normalize the *display* of the currency symbol for known OCR misreads of ₹.
# Never applied to the amount digits or any other field - exact-value preservation still holds there.
CURRENCY_DISPLAY_MAP = {
    "₹": "₹", "rs": "Rs", "rs.": "Rs.", "inr": "INR",
    "r5": "₹", "ks": "₹", "ks.": "₹", "1nr": "INR",
}
AMOUNT_DIRECT_RE = re.compile(r"(?:[₹₹]|rs\.?|inr|r5|ks|1nr)\s*([\d,]+(?:\.\d{1,2})?)")
AMOUNT_NUM_RE = re.compile(r"\b\d{1,3}(?:,\d+)*(?:\.\d{1,2})?\b")
# A candidate amount on a line carrying one of these words is boosted - it's describing
# the actual money movement, not a side figure.
POSITIVE_AMOUNT_CONTEXT = ["amount paid", "amount sent", "amount debited", "total paid", "paid", "sent", "debited", "payment"]
# Amount candidates found on a line with any of these words are suppressed entirely -
# they're cashback/reward/balance/fee figures, not the actual transaction amount.
NEGATIVE_AMOUNT_CONTEXT = [
    "cashback", "reward", "bonus", "coupon", "offer", "scratch card", "win", "prize",
    "wallet balance", "available balance", "balance", "processing fee", "convenience fee",
    "gst", "discount", "surcharge", "get up to", "up to", "limit",
]

# Lines matching any of these are treated as promotional noise and skipped by every extractor.
# NOTE: bare "up to" / "limit" are deliberately NOT here (only "get up to", an unambiguous
# promo phrase) - unlike the words above, they also appear on legitimate receipts
# ("Transaction limit: Rs.1,00,000") and this filter runs for EVERY field, not just the
# amount. Excluding them here would delete the line before extract_amount's own
# amount-specific handling (NEGATIVE_AMOUNT_CONTEXT, promo-block/footer-position exclusion,
# and the "promo_filter_bypassed" zero-result fallback - see Part 4/5) ever gets to run.
PROMO_NOISE_RE = re.compile(
    r"\bcashback\b|\brewards?\b|\bscratch\s+card\b|\bwin\b.*\bprize\b|\bcoupon\b|\bearn\s+upto\b|\bget\s+up\s+to\b|\bpowered\s+by\b|\bpay\s+again\b|^\s*share\b|\bshare\s+receipt\b|^\s*download\b|\bdownload\s+receipt\b|\bneed\s+help\b|^\s*help\s*$|\boffers?\b|^\s*qr\s*$|^\s*qr\s+code\s*$|\bqr\s+scanner\b|\bscan\s+qr\b|\bicons?\b|\bbuttons?\b|\bnavigation\b",
    re.IGNORECASE,
)

# Status-bar / device-UI exclusion zone: the top fraction of the screenshot's height where
# clock, battery %, and signal icons live. Lines OCR'd from this zone are excluded from
# date/time/amount/etc. extraction - they describe the phone, not the payment.
STATUS_BAR_ZONE_RATIO = 0.07
BARE_TIME_RE = re.compile(r"^\d{1,2}:\d{2}(?::\d{2})?$")
BATTERY_RE = re.compile(r"^\d{1,3}\s?%$")
NETWORK_ICON_RE = re.compile(r"^(4g|5g|lte|3g|2g|wifi|wi-fi|vo(?:lte|wifi))$", re.IGNORECASE)

# Trigger threshold for high-value audit flags
HIGH_VALUE_THRESHOLD = 10000.0

# =====================================================================
# END OF CONFIGURATION BLOCK
# =====================================================================

# Set up logging (rolling logs at 5MB, keep 3 backup files)
log_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

file_handler = RotatingFileHandler(LOG_FILE, maxBytes=5*1024*1024, backupCount=3, encoding="utf-8")
file_handler.setFormatter(log_formatter)

console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(log_formatter)

logging.basicConfig(
    level=logging.INFO,
    handlers=[file_handler, console_handler]
)

# Quieten noisy third-party loggers
logging.getLogger("ppgame").setLevel(logging.WARNING)
logging.getLogger("ppx").setLevel(logging.WARNING)
logging.getLogger("paddle").setLevel(logging.WARNING)

logger = logging.getLogger("watch_ocr")

if not CV2_AVAILABLE:
    logger.warning("OpenCV not available - image preprocessing (deskew/CLAHE/denoise) will be skipped; OCR still runs on the original image.")


def load_ocr_settings() -> str:
    """
    Reads the OCR recognition language from config.ini ([ocr] lang = ...), default "en".
    Checks if the language is supported natively by the installed PaddleOCR.
    Unsupported scripts fall back to 'en' with a warning log to prevent startup crashes.
    """
    if not os.path.exists(CONFIG_FILE):
        return "en"
    cfg = configparser.ConfigParser()
    try:
        cfg.read(CONFIG_FILE)
        lang = cfg.get("ocr", "lang", fallback="en").strip() or "en"
    except Exception as e:
        logger.error(f"Could not read OCR settings from '{CONFIG_FILE}': {e}")
        return "en"

    # Supported specific languages and script groups in standard PaddleOCR
    supported_specific = {'ch', 'en', 'korean', 'japan', 'chinese_cht', 'te', 'ka', 'ta', 'th', 'el'}
    supported_groups_union = {
        # Devanagari (Hindi, Marathi, etc.)
        'mai', 'ang', 'new', 'sck', 'bgc', 'mah', 'sa', 'hi', 'mr', 'ne', 'bho', 'gom', 'bh',
        # Arabic
        'ku', 'ur', 'bal', 'ps', 'ug', 'sd', 'fa', 'ar',
        # Eslav / Cyrillic / Latin
        'ru', 'be', 'uk', 'mk', 'abq', 'udm', 'che', 'lbe', 'lez', 'tab', 'tt', 'kk', 'sah',
        'rs_cyrillic', 'ky', 'xal', 'ady', 'tg', 'kv', 'os', 'mo', 'ava', 'bg', 'cv', 'mn',
        'tyv', 'kbd', 'dar', 'mhr', 'ba', 'kaa', 'bua', 'inh', 'eu', 'cs', 'german', 'mt',
        'vi', 'es', 'af', 'pl', 'cy', 'uz', 'de', 'sk', 'is', 'sl', 'sv', 'lt', 'ga', 'lb',
        'sq', 'gl', 'mi', 'sw', 'nl', 'da', 'bs', 'et', 'la', 'ca', 'oc', 'lv', 'no', 'az',
        'it', 'ms', 'ro', 'fr', 'hu', 'rs_latin', 'fi', 'pi', 'rm', 'pt', 'qu', 'tl', 'french',
        'hr', 'tr', 'id'
    }

    if lang in supported_specific or lang in supported_groups_union:
        return lang

    logger.warning(
        f"Language '{lang}' is not supported natively by the installed PaddleOCR version. "
        f"Falling back to 'en' to prevent startup/runtime failure."
    )
    return "en"


OCR_LANG = load_ocr_settings()

# Setup folder directories
for folder in [INBOX_DIR, OCR_TEXT_DIR, DONE_DIR, NOT_PAYMENT_DIR, FAILED_DIR, LLM_OUTPUT_DIR, PREPROCESS_DIR]:
    os.makedirs(folder, exist_ok=True)

# ---------------------------------------------------------------------
# OCR LINE MODEL
# ---------------------------------------------------------------------

class OCRLine:
    """
    One recognized line of text plus its position on the source image (when available).
    norm_top is the line's top y-coordinate as a fraction of image height (0=top, 1=bottom) -
    used to detect and exclude the device status bar without ever touching the raw text file.
    """
    __slots__ = ("text", "index", "top", "score", "norm_top", "in_status_bar_zone")

    def __init__(self, text, index, top=None, score=None, img_height=None):
        self.text = text
        self.index = index
        self.top = top
        self.score = score
        self.norm_top = (top / img_height) if (top is not None and img_height) else None
        # Pure POSITION flag, computed ONCE here at construction - "implemented once, at
        # the point OCR lines are built, so no extractor can forget it". Deliberately
        # independent of text shape/content (a battery percentage with its "%" glyph
        # dropped by OCR - "60" instead of "60%" - is still excluded by position alone;
        # is_probable_status_bar_line's stricter clock/battery/network text-pattern check
        # is a separate, narrower signal kept for other uses, e.g. debug annotation).
        #
        # Deliberately ONLY true when REAL geometry places the line in the zone - never a
        # blanket "index 0" guess. Without geometry there is no position signal at all, so
        # guessing by index alone would just as easily exclude a genuinely first-line VALUE
        # (a cropped receipt's amount, a merchant name) as it would device chrome; that
        # narrower, text-shape-gated fallback already exists and stays exactly as
        # conservative as before - see is_probable_status_bar_line, applied alongside this
        # flag in filter_relevant_lines, not folded into it.
        self.in_status_bar_zone = self.norm_top is not None and self.norm_top <= STATUS_BAR_ZONE_RATIO


def build_ocr_lines(result_pages, img_height=None) -> list:
    """Flattens PaddleOCR's page results into OCRLine objects (single pass, no re-OCR)."""
    lines = []
    running_idx = 0
    for page in result_pages:
        if "rec_texts" not in page:
            continue
        texts = page["rec_texts"]
        boxes = page.get("rec_boxes")
        scores = page.get("rec_scores")
        for i, text in enumerate(texts):
            top = None
            if boxes is not None and i < len(boxes):
                try:
                    top = float(boxes[i][1])
                except Exception:
                    top = None
            score = None
            if scores is not None and i < len(scores):
                try:
                    score = float(scores[i])
                except Exception:
                    score = None
            lines.append(OCRLine(text, running_idx, top, score, img_height))
            running_idx += 1
    return lines


def is_probable_status_bar_line(line: "OCRLine") -> bool:
    """True for device-UI chrome (clock/battery/signal) living in the top status-bar zone."""
    txt = line.text.strip()
    if line.norm_top is not None:
        in_zone = line.norm_top <= STATUS_BAR_ZONE_RATIO
    else:
        # No geometry available (older PaddleOCR result or preprocessing failure) - fall
        # back to treating only the very first recognized line as a possible status bar.
        in_zone = line.index == 0
    if not in_zone:
        return False
    return bool(BARE_TIME_RE.match(txt) or BATTERY_RE.match(txt) or NETWORK_ICON_RE.match(txt))


def filter_relevant_lines(ocr_lines: list) -> list:
    """
    Drops status-bar/device-UI lines and promotional/cashback banner noise before field
    extraction. This is THE single choke point nearly every extractor draws from (via
    `relevant = filter_relevant_lines(ocr_lines)` in parse_transaction_fields), so
    status-bar exclusion is applied uniformly everywhere that matters. The one deliberate,
    documented exception is extract_app, which intentionally scans the full, unfiltered
    ocr_lines - see its docstring.

    Two independent signals are combined:
      - OCRLine.in_status_bar_zone - POSITION alone, only ever true with real geometry -
        excludes anything in the top band regardless of text shape (a battery percentage
        with its "%" glyph dropped by OCR - "60" instead of "60%" - is still excluded,
        because this never depended on recognizing that shape).
      - is_probable_status_bar_line - the narrower, text-shape-gated check, which is what
        provides safe coverage when geometry is unavailable (only the very first line, and
        only if it also LOOKS like a clock/battery/network reading - guessing by index
        alone with no shape check would just as easily exclude a genuine first-line value,
        e.g. a cropped receipt's amount).
    """
    excluded = [l for l in ocr_lines if l.in_status_bar_zone or is_probable_status_bar_line(l)]
    if excluded:
        logger.debug(f"filter_relevant_lines: excluding {len(excluded)} status-bar-zone line(s) - {[l.text for l in excluded]}")
    return [
        l for l in ocr_lines
        if not l.in_status_bar_zone and not is_probable_status_bar_line(l) and not PROMO_NOISE_RE.search(l.text)
    ]


def _dedupe_key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def deduplicate_ocr_lines(ocr_lines: list) -> list:
    """
    Collapses duplicate OCR detections of the same physical text (a common artifact of
    overlapping detection boxes) down to a single line - the highest recognition-confidence
    copy - so a field extractor can never match the same label/value twice. Genuinely
    repeated content at clearly different positions in the receipt (e.g. an amount shown
    both near the top and again in a details section) is NOT considered a duplicate and
    both occurrences are kept; only text clustered at (near-)identical positions, or
    immediately adjacent in detection order, is merged. Single O(n) pass, no re-OCR.
    """
    groups = {}
    order = []
    for line in ocr_lines:
        key = _dedupe_key(line.text)
        if not key:
            continue
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(line)

    kept = []
    for key in order:
        group = groups[key]
        if len(group) == 1:
            kept.append(group[0])
            continue
        clusters = []
        for line in sorted(group, key=lambda l: l.index):
            merged = False
            for cluster in clusters:
                ref = cluster[-1]
                same_position = (
                    line.norm_top is not None and ref.norm_top is not None
                    and abs(line.norm_top - ref.norm_top) <= 0.02
                )
                adjacent_detection = line.index - ref.index <= 2
                if same_position or adjacent_detection:
                    cluster.append(line)
                    merged = True
                    break
            if not merged:
                clusters.append([line])
        for cluster in clusters:
            best = max(cluster, key=lambda l: (l.score if l.score is not None else 0.0))
            kept.append(best)

    kept.sort(key=lambda l: l.index)
    return kept

# ---------------------------------------------------------------------
# IMAGE PREPROCESSING (conditional - only applied when it will actually help)
# ---------------------------------------------------------------------

def _image_metrics(gray) -> dict:
    return {
        "brightness": float(np.mean(gray)),
        "contrast": float(np.std(gray)),
        "blur": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    }


def _estimate_skew_angle(gray) -> float:
    """Small-angle tilt detection (not 90-degree rotation, which PaddleOCR's own
    orientation classifier handles). Uses adaptive thresholding to isolate text/edges
    before a Hough line search, so it stays robust across light and dark receipts."""
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )
    edges = cv2.Canny(thresh, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=150,
        minLineLength=max(gray.shape[1] // 3, 50), maxLineGap=20,
    )
    if lines is None:
        return 0.0
    angles = []
    for x1, y1, x2, y2 in lines[:, 0]:
        if x2 == x1:
            continue
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if -20 <= angle <= 20:
            angles.append(angle)
    if not angles:
        return 0.0
    return float(np.median(angles))


def preprocess_image(filepath: str) -> tuple:
    """
    Conditionally enhances a screenshot before OCR: deskew, CLAHE contrast normalization
    (helps both dark-mode and light-mode receipts), light denoise, and sharpening - each
    applied only when the image metrics indicate it will help, to keep latency low.
    Rotation to 0/90/180/270 is handled separately by PaddleOCR's own orientation
    classifier (enabled in the engine config) rather than duplicated here.

    Returns (path_to_feed_ocr, {"height": h, "width": w}). Falls back to the original
    file untouched if OpenCV is unavailable or preprocessing fails for any reason.
    """
    if not CV2_AVAILABLE:
        return filepath, {}

    try:
        img = cv2.imread(filepath, cv2.IMREAD_COLOR)
        if img is None:
            return filepath, {}
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        metrics = _image_metrics(gray)

        processed = img
        steps_applied = []

        angle = _estimate_skew_angle(gray)
        if 0.4 <= abs(angle) <= 15:
            center = (w / 2, h / 2)
            rot_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            processed = cv2.warpAffine(
                processed, rot_matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
            )
            steps_applied.append(f"deskew({angle:.1f} deg)")

        # CLAHE contrast normalization - benefits dark-mode receipts (low brightness) and
        # washed-out/overexposed light-mode screenshots alike.
        if metrics["contrast"] < 45 or metrics["brightness"] < 90 or metrics["brightness"] > 200:
            lab = cv2.cvtColor(processed, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            l_ch = clahe.apply(l_ch)
            processed = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
            steps_applied.append("clahe_contrast")

        # Denoise only genuinely noisy/low-quality images (e.g. compressed WhatsApp forwards)
        if metrics["blur"] < 60:
            processed = cv2.fastNlMeansDenoisingColored(processed, None, 5, 5, 7, 15)
            steps_applied.append("denoise")
        # Mild blur (but not extreme noise) benefits from sharpening instead
        elif metrics["blur"] < 150:
            blur_layer = cv2.GaussianBlur(processed, (0, 0), 3)
            processed = cv2.addWeighted(processed, 1.5, blur_layer, -0.5, 0)
            steps_applied.append("sharpen")

        if not steps_applied:
            logger.debug(f"Preprocessing: no steps needed for '{os.path.basename(filepath)}' (image already within good metric ranges).")
            return filepath, {"height": h, "width": w}

        logger.debug(f"Preprocessing applied to '{os.path.basename(filepath)}': {', '.join(steps_applied)}")
        tmp_path = os.path.join(PREPROCESS_DIR, os.path.basename(filepath))
        cv2.imwrite(tmp_path, processed)
        return tmp_path, {"height": h, "width": w}

    except Exception as e:
        logger.warning(f"Preprocessing failed for '{filepath}', using original image: {e}")
        return filepath, {}


AMOUNT_SOURCE_LINE_SCORE_THRESHOLD = 0.6  # OCR recognition confidence (OCRLine.score), not parser confidence


def should_retry_with_upscale(amount_val, source_line_score=None) -> bool:
    """
    Decides whether process_image should attempt the bounded 2x-upscale OCR retry (see
    upscale_image_2x): when the amount is missing entirely (None - this already covers
    both "no candidate found" AND "a candidate was found but rejected by the amount
    traceability guard", since both resolve to amount_val=None), OR a value WAS found but
    the OCR line it came from has a low recognition confidence of its own
    (`source_line_score`, PaddleOCR's per-line score - distinct from this parser's
    heuristic confidence) - a low-confidence read of a large, thin headline font is
    exactly the situation upscaling can fix. Always requires OpenCV to even attempt it.
    This is a pure decision function (no I/O) so it can be unit-tested without invoking OCR.
    """
    if not CV2_AVAILABLE:
        return False
    if amount_val is None:
        return True
    return source_line_score is not None and source_line_score < AMOUNT_SOURCE_LINE_SCORE_THRESHOLD


def upscale_image_2x(filepath: str) -> str:
    """
    Writes a 2x-upscaled copy (cv2.INTER_CUBIC) of `filepath` into PREPROCESS_DIR and
    returns its path, or None if OpenCV is unavailable or upscaling fails for any reason.
    This is the ONLY preprocessing ever applied as part of the amount-recovery retry (see
    process_image) - re-running OCR on an unchanged image is pointless since PaddleOCR is
    deterministic; only a changed input (a larger image, giving small/thin glyphs like the
    "?" rupee symbol more pixels to be recognized correctly) can change the result. Caller
    is responsible for deleting the returned temp file once done with it.
    """
    if not CV2_AVAILABLE:
        return None
    try:
        img = cv2.imread(filepath, cv2.IMREAD_COLOR)
        if img is None:
            return None
        h, w = img.shape[:2]
        upscaled = cv2.resize(img, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
        tmp_path = os.path.join(PREPROCESS_DIR, f"upscale2x_{os.path.basename(filepath)}")
        cv2.imwrite(tmp_path, upscaled)
        return tmp_path
    except Exception as e:
        logger.warning(f"2x upscale retry failed for '{filepath}': {e}")
        return None

# ---------------------------------------------------------------------
# GENERIC LABEL-DRIVEN FIELD EXTRACTION (app-independent, semantic matching)
# ---------------------------------------------------------------------

def _clean_tail(text: str) -> str:
    return re.sub(r"^[\s:\-\.]+", "", text).strip()


def extract_labeled_field(ocr_lines: list, aliases: list, cleaner=None, validator=None,
                           same_line_conf=0.85, next_line_conf=0.65, allow_next_line=True,
                           exclude_idx=None):
    """
    Core semantic-matching primitive shared by most field extractors: scans lines for any
    of `aliases` (longest alias wins on a given line), takes the trailing text on the same
    line as the value, or - if OCR split the label and value across two lines - the next
    line. Returns (value_or_None, confidence, matched_line_index).

    Important: the next-line fallback only fires when the label line has NO trailing text
    at all (a genuine OCR line-split). If a same-line value IS present but fails
    validation (garbage/wrong shape), that is treated as "no valid value here" and the
    search moves on - it must never cascade into grabbing an unrelated next line (e.g. the
    start of the next receipt's content) and mistaking it for the real value.
    """
    exclude_idx = exclude_idx or set()
    sorted_aliases = sorted(aliases, key=len, reverse=True)
    for idx, line in enumerate(ocr_lines):
        if idx in exclude_idx:
            continue
        low = line.text.lower()
        for alias in sorted_aliases:
            m = re.search(r"\b" + re.escape(alias) + r"\b", low)
            if not m:
                continue
            tail = _clean_tail(line.text[m.end():])
            if cleaner:
                tail = cleaner(tail)
            if tail:
                if not validator or validator(tail):
                    return tail, same_line_conf, idx
                break  # same-line value present but invalid - do NOT fall through to next line
            if allow_next_line and idx + 1 < len(ocr_lines):
                nxt = ocr_lines[idx + 1].text.strip()
                if cleaner:
                    nxt = cleaner(nxt)
                if nxt and (not validator or validator(nxt)):
                    return nxt, next_line_conf, idx
    return None, 0.0, -1


def _is_clean_standalone_trigger_line(line_text: str, aliases: list) -> bool:
    """
    True when a line is essentially JUST one of `aliases` (optionally with a trailing
    colon/whitespace) - a genuine label-on-its-own-line OCR split ("Received from" on one
    line, the value on the next). False when the alias instead landed somewhere inside a
    longer, unrelated line ("Pay to BharatPe Merchant" containing "merchant") - there, a
    next-line fallback resolved from that match is a structurally weaker signal (see
    extract_receiver_name's receiver_next_line_fallback flag).
    """
    stripped = re.sub(r"[:\s]+$", "", line_text.strip().lower())
    return stripped in aliases


_UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")


def _is_plausible_reference_id(v: str) -> bool:
    """
    Format/sanity check shared by Transaction ID, UTR, and Reference Number: a real
    bank/app reference is 6-64 characters (letters, digits, and internal -/_/. all
    legitimate - see id_cleaner's tokenization) and isn't an OCR artifact or masked
    placeholder like '000000000000' or 'XXXXXXXXXX'. Invalid -> caller treats it as no
    match at all (never repaired, never fabricated - just Unknown).

    The upper bound is 64, not the old 30 - a standard UUID (FamApp's transaction ID shape,
    8-4-4-4-12 hex with hyphens) is 36 characters and must never be rejected outright by a
    length cap that predates that format ever being seen. UUID shape is explicitly accepted
    below for clarity/audit even though the general shape check would also accept it.
    """
    if not v or not (6 <= len(v) <= 64):
        return False
    if _UUID_RE.match(v):
        return True
    if len(set(v.upper())) <= 2:
        return False
    if not re.search(r"[A-Za-z0-9]", v):
        return False
    return True


def _try_ocr_digit_correction(v: str) -> str:
    """
    Narrow, auditable OCR-confusion fix for UTR only: a UTR is canonically exactly 12
    digits (NPCI/UPI standard). If the matched value is almost that shape except for
    characters commonly confused with digits by OCR (O/0, I/1, S/5, B/8, G/6), normalize
    just those characters - this resolves genuine pixel-level ambiguity the OCR engine
    already "saw", it never invents a character that wasn't detected. Only ever applied
    when the corrected result is a clean 12-digit number; returns None otherwise, and the
    original (uncorrected) value is kept. Deliberately NOT applied to Transaction ID or
    Reference Number, since letters are legitimately part of those formats.
    """
    if v.isdigit():
        return None
    corrected = v.translate(OCR_DIGIT_CONFUSION_MAP)
    if corrected.isdigit() and len(corrected) == 12:
        return corrected
    return None


def _utr_confidence(value: str, base_conf: float) -> float:
    """Grades UTR confidence by how closely it matches the canonical 12-digit shape,
    without ever hard-rejecting a labeled but non-canonical bank reference number."""
    if value.isdigit() and len(value) == 12:
        return base_conf  # canonical UTR shape
    if value.isdigit() and 9 <= len(value) <= 16:
        return base_conf - 0.1  # numeric but non-standard length - still solid
    return base_conf - 0.25  # alphanumeric bank reference - accepted, lower confidence


def extract_reference_ids(ocr_lines: list, filename: str = "", app_name: str = None) -> tuple:
    """
    Single pass extracting Transaction ID, UTR, and generic Reference Number.
    UTR is matched first from its own alias list, and any line it consumes is excluded
    from the Transaction ID pass (and vice-versa) - so a UTR value can never end up
    copied into the Transaction ID column, and neither is ever fabricated when absent.
    Each candidate is validated against a plausible reference-ID shape (see
    _is_plausible_reference_id) before being accepted - format-invalid matches are
    discarded rather than repaired or guessed at.

    Transaction ID uses app-specific rules first (APP_TRANSACTION_ID_ALIASES, e.g. "PhonePe
    Transaction ID" / "UPI Transaction ID" for Google Pay) and only falls back to the
    generic TRANSACTION_ID_LABEL_ALIASES list if the app wasn't identified or its own label
    isn't present - this is what stops e.g. a "Google Transaction ID" line (explicitly
    excluded below) or an unrelated ID-shaped line from ever outranking the receipt's real
    per-app Transaction ID label.

    Returns (results_dict, consumed_line_indices, flags) - the consumed set lets other
    field extractors (e.g. bank name) avoid mistaking an ID-labeled line for their own
    field; flags carries "value_extended_to_full_token"/"value_truncated_rejected" from
    the Part 4 maximal-token guard applied to each of the three fields below.
    """
    consumed = set()
    results = {}
    flags = set()

    def id_cleaner(v):
        stripped = v.strip()
        if not stripped:
            return ""
        token = stripped.split()[0]
        return token.strip(_REF_ID_EDGE_PUNCT)

    google_txnid_idx = {idx for idx, line in enumerate(ocr_lines) if GOOGLE_TXN_ID_EXCLUDE_RE.search(line.text)}

    # Paytm specific rule: Use only IMPS Ref ID as Transaction ID, ignore all other IDs.
    if app_name == "Paytm":
        results["utr"] = (UNKNOWN, 0.0)
        results["reference_number"] = (UNKNOWN, 0.0)
        value, confidence, idx = extract_labeled_field(
            ocr_lines, ["imps reference id", "imps ref id", "imps ref no", "imps reference", "imps ref"], 
            cleaner=id_cleaner, validator=_is_plausible_reference_id,
            same_line_conf=0.9, next_line_conf=0.75, exclude_idx=google_txnid_idx,
        )
        if value:
            value = _apply_maximal_token_guard(
                value, ocr_lines, "reference_id", _is_plausible_reference_id, flags, candidate_idx=[idx, idx + 1]
            )
            if value is None:
                confidence = 0.0
        results["transaction_id"] = (value or UNKNOWN, confidence)
        consumed_set = {idx} if idx >= 0 else set()
        return results, consumed_set, flags

    # 1. UTR - own alias list, matched first so its line is excluded from the ID pass below.
    value, confidence, idx = extract_labeled_field(
        ocr_lines, UTR_LABEL_ALIASES, cleaner=id_cleaner, validator=_is_plausible_reference_id,
        same_line_conf=0.9, next_line_conf=0.75, exclude_idx=consumed,
    )
    if value:
        value = _apply_maximal_token_guard(
            value, ocr_lines, "reference_id", _is_plausible_reference_id, flags, candidate_idx=[idx, idx + 1]
        )
        if value is None:
            confidence = 0.0
    if value:
        corrected = _try_ocr_digit_correction(value)
        if corrected:
            logger.info(f"'{filename}': OCR digit-confusion correction applied to UTR: '{value}' -> '{corrected}'")
            value = corrected
        confidence = _utr_confidence(value, confidence)
    results["utr"] = (value, confidence)
    if idx >= 0:
        consumed.add(idx)
        if idx + 1 < len(ocr_lines) and value == ocr_lines[idx + 1].text.strip():
            consumed.add(idx + 1)

    # 2. Transaction ID - app-specific label first, generic alias list as fallback.
    txnid_exclude = consumed | google_txnid_idx
    value, confidence, idx = None, 0.0, -1
    app_aliases = APP_TRANSACTION_ID_ALIASES.get(app_name)
    if app_aliases:
        value, confidence, idx = extract_labeled_field(
            ocr_lines, app_aliases, cleaner=id_cleaner, validator=_is_plausible_reference_id,
            same_line_conf=0.9, next_line_conf=0.75, exclude_idx=txnid_exclude,
        )
    if not value:
        value, confidence, idx = extract_labeled_field(
            ocr_lines, TRANSACTION_ID_LABEL_ALIASES, cleaner=id_cleaner, validator=_is_plausible_reference_id,
            same_line_conf=0.9, next_line_conf=0.75, exclude_idx=txnid_exclude,
        )
    if value:
        value = _apply_maximal_token_guard(
            value, ocr_lines, "reference_id", _is_plausible_reference_id, flags, candidate_idx=[idx, idx + 1]
        )
        if value is None:
            confidence = 0.0
            
    # PhonePe specific rule: Transaction ID must start with T (usually T2).
    if app_name == "PhonePe" and value:
        is_real_phonepe = any("phonepe" in l.text.lower() for l in ocr_lines)
        if is_real_phonepe and not value.upper().startswith("T"):
            logger.info(f"'{filename}': Discarding PhonePe transaction ID candidate '{value}' because it does not start with 'T'.")
            value = None
            confidence = 0.0

    results["transaction_id"] = (value, confidence)
    if idx >= 0:
        consumed.add(idx)
        if idx + 1 < len(ocr_lines) and value == ocr_lines[idx + 1].text.strip():
            consumed.add(idx + 1)

    # 3. Generic Reference Number - lowest priority, catches wording not already claimed above.
    value, confidence, idx = extract_labeled_field(
        ocr_lines, REFERENCE_NUMBER_LABEL_ALIASES, cleaner=id_cleaner, validator=_is_plausible_reference_id,
        same_line_conf=0.75, next_line_conf=0.6, exclude_idx=consumed,
    )
    if value:
        value = _apply_maximal_token_guard(
            value, ocr_lines, "reference_id", _is_plausible_reference_id, flags, candidate_idx=[idx, idx + 1]
        )
        if value is None:
            confidence = 0.0
    results["reference_number"] = (value, confidence)
    if idx >= 0:
        consumed.add(idx)
        if idx + 1 < len(ocr_lines) and value == ocr_lines[idx + 1].text.strip():
            consumed.add(idx + 1)

    return results, consumed, flags


_AMOUNT_LABEL_RE = re.compile(r"\bamount\b", re.IGNORECASE)
_STATUS_PROXIMITY_WINDOW = 2  # lines
_AMOUNT_LABEL_PROXIMITY_WINDOW = 1  # lines

# Receipt-footer action buttons - always at the very bottom of a real UPI receipt, after
# every transactional detail. Any currency amount from the FIRST such marker onward is
# structurally outside the receipt body (promo banners, cross-sell cards, "Activate Now"
# offers all live below this line) and is never a candidate - by position, not vocabulary,
# so this survives promo wording that's never been seen before.
FOOTER_MARKERS = [
    "contact phonepe support", "contact google pay support", "contact support",
    "having issues", "powered by", "send again", "view history",
    "split expense", "share receipt",
]
# A second, independent position signal - the promo/cross-sell block's own opening line,
# for receipts where it isn't (or isn't yet) preceded by a footer marker.
PROMO_BLOCK_START_MARKERS = [
    "pay securely with fingerprint", "enjoy seamless", "activate now",
    "get up to", "cashback offer", "scratch card",
]
# Common OCR mis-reads of the ₹ glyph directly against a digit run with no space ("?100",
# "R500") - only ever accepted when it is the WHOLE line (nothing else), the same
# "standalone" discipline as the no-marker-at-all last resort, so this can never match a
# stray digit inside a phone number, date, or account number.
CURRENCY_GLYPH_MISREAD_RE = re.compile(r"^[?27R¥E]\s?([\d,]+(?:\.\d{2})?)$")


def _amount_collect(ocr_lines: list) -> list:
    """
    STAGE 1 - COLLECT: gather every numeric candidate that survives basic sanity checks
    (valid float conversion, not ID-shaped, positive), tagged with its line index, tier
    ("marked" = has an explicit currency marker, "bare" = merely shares a line with one
    somewhere nearby), and the raw matched text. No negative-context/promo/footer
    filtering and no scoring happens here - this stage only answers "what numbers exist on
    this receipt at all?". A rupee marker OCR detected as its own separate line, split
    apart from the digits it belongs to (a real Google Pay pattern: "₹" and "70" as two
    adjacent detections instead of one merged "₹70"), is bridged into the bare tier via
    the immediately preceding/following line.
    """
    rupee_marker_idx = {i for i, l in enumerate(ocr_lines) if any(marker in l.text.lower() for marker in RUPEE_MARKERS)}
    raw = []

    for idx, line in enumerate(ocr_lines):
        line_lower = line.text.lower()

        for m in AMOUNT_DIRECT_RE.finditer(line_lower):
            val_str = m.group(1).replace(",", "")
            try:
                val = float(val_str)
            except ValueError:
                continue
            if val_str.replace(".", "").isdigit() and len(val_str.split(".")[0]) >= 8:
                continue  # looks like an account/transaction number, not an amount
            if val <= 0:
                continue
            marker = re.search(r"[₹₹]|rs\.?|inr|r5|ks|1nr", m.group(0))
            currency = CURRENCY_DISPLAY_MAP.get(marker.group(0), "₹") if marker else "₹"
            raw.append({"idx": idx, "val": val, "currency": currency, "tier": "marked", "raw": m.group(0)})

        has_rupee_nearby = (
            any(marker in line_lower for marker in RUPEE_MARKERS)
            or (idx - 1) in rupee_marker_idx
            or (idx + 1) in rupee_marker_idx
        )
        if not has_rupee_nearby:
            continue
        for m in AMOUNT_NUM_RE.finditer(line_lower):
            val_str = m.group(0).replace(",", "")
            try:
                val = float(val_str)
            except ValueError:
                continue
            if val_str.isdigit() and len(val_str) >= 8:
                continue
            if val <= 0:
                continue
            if any(c["idx"] == idx and abs(c["val"] - val) < 0.001 and c["tier"] == "marked" for c in raw):
                continue  # already captured this exact spot as a currency-marked hit
            raw.append({"idx": idx, "val": val, "currency": "₹", "tier": "bare", "raw": m.group(0)})

    logger.debug(f"extract_amount/collect: {len(raw)} raw candidate(s) before any filtering")
    return raw


def _footer_position_boundary(ocr_lines: list) -> int:
    """
    The index of the first receipt-footer or promo-block marker, if any - everything from
    that line onward is structurally outside the receipt body (see FOOTER_MARKERS /
    PROMO_BLOCK_START_MARKERS). Returns None if neither ever appears.

    Despite the name's origin (originally amount-only), this is a general receipt-body
    boundary reused by any extractor that needs to stay out of the promo/footer zone - see
    extract_receiver_name, which reuses it directly (confirmed live bug via baseline
    measurement: a receipt with no payee label at all let the weak "to"/"paid" trigger
    match "to" inside an unrelated stock-tips promo card - "...insights to pick stocks" -
    below the footer, once nothing better was found above it. Reusing this one boundary
    everywhere it's needed, rather than duplicating a parallel promo-zone check per
    extractor, is exactly what "a guard that exists in one extractor and not the others is
    a latent bug" means in practice.
    """
    starts = [i for i in (
        next((i for i, l in enumerate(ocr_lines) if any(m in l.text.lower() for m in FOOTER_MARKERS)), None),
        next((i for i, l in enumerate(ocr_lines) if any(m in l.text.lower() for m in PROMO_BLOCK_START_MARKERS)), None),
    ) if i is not None]
    return min(starts) if starts else None


def _amount_filter(raw_candidates: list, ocr_lines: list, exclude_idx: set, position_excluded_from) -> list:
    """
    STAGE 2 - FILTER: removes candidates via negative context (own line joined with the
    immediately PRECEDING line - so a promo/limit phrase wrapped across two OCR lines,
    "...payments up" / "to Rs.5,000", is still caught even though neither line alone
    contains the full phrase "up to"), promo-block/footer position (see
    _footer_position_boundary), and (bare-number tier only) exclude_idx - lines already
    claimed by Transaction ID/UTR/Reference Number.

    This stage never reverts itself on a zero-result - see extract_amount's orchestration
    for the recovery order (last-resort tiers are tried before ever reviving an explicitly
    excluded promo/footer candidate).
    """
    def negative_context_nearby(idx):
        prev = ocr_lines[idx - 1].text.lower() if idx > 0 else ""
        joined = f"{prev} {ocr_lines[idx].text.lower()}"
        return any(kw in joined for kw in NEGATIVE_AMOUNT_CONTEXT)

    def passes(c):
        if c["tier"] == "bare" and c["idx"] in exclude_idx:
            return False
        if position_excluded_from is not None and c["idx"] >= position_excluded_from:
            return False
        if negative_context_nearby(c["idx"]):
            return False
        return True

    filtered = [c for c in raw_candidates if passes(c)]
    logger.debug(f"extract_amount/filter: {len(raw_candidates) - len(filtered)} candidate(s) removed by filtering, {len(filtered)} remain")
    return filtered


def _amount_score(filtered_candidates: list, ocr_lines: list) -> list:
    """
    STAGE 3 - SCORE: currency-marked always outranks a bare number - preserved exactly
    across the refactor (base 100 vs base 50, an unbridgeable 50-point gap no combination
    of the tie-break bonuses below can cross). Bonuses layered on top: "Paid"/"Amount
    Paid" wording on the line, proximity to a payment-status line, proximity to an
    explicit "Amount" label, and the candidate's own line being standalone (nothing else
    on it, besides its own matched text).
    """
    status_idx = {i for i, l in enumerate(ocr_lines) if any(kw in l.text.lower() for kw in STATUS_KEYWORDS)}
    label_idx = {i for i, l in enumerate(ocr_lines) if _AMOUNT_LABEL_RE.search(l.text)}

    def near_status(i):
        return any(abs(i - s) <= _STATUS_PROXIMITY_WINDOW for s in status_idx)

    def near_label(i):
        return any(abs(i - a) <= _AMOUNT_LABEL_PROXIMITY_WINDOW for a in label_idx)

    scored = []
    for c in filtered_candidates:
        idx = c["idx"]
        line_lower = ocr_lines[idx].text.lower()
        positive_bonus = 40 if any(kw in line_lower for kw in POSITIVE_AMOUNT_CONTEXT) else 0
        base = 100 if c["tier"] == "marked" else 50
        standalone_bonus = 1 if ocr_lines[idx].text.strip() == c["raw"].strip() else 0
        scored.append({
            **c,
            "score": base + positive_bonus,
            "status_bonus": 1 if near_status(idx) else 0,
            "label_bonus": 1 if near_label(idx) else 0,
            "standalone_bonus": standalone_bonus,
        })
        logger.debug(f"extract_amount/score: line {idx} ('{ocr_lines[idx].text}') tier={c['tier']} val={c['val']} score={scored[-1]['score']}")
    return scored


def _amount_rank(scored_candidates: list) -> dict:
    """
    STAGE 4 - RANK: tie-breaks applied ONLY between candidates already equal on the
    primary score from Stage 3 (so no tie-break signal can ever override the
    currency-marked-vs-bare-number guarantee), in priority order: proximity to an
    "Amount" label, proximity to a payment-status line, how many times this exact value
    repeats elsewhere on the receipt (a value repeated with a currency marker is almost
    certainly the real amount - see amount_confirmed_by_repetition), the candidate's line
    being standalone, then the largest value.

    "Box height" (relative on-screen text size) is intentionally NOT ranked on: OCRLine
    carries only a single top y-coordinate, never a bounding-box height, so this signal is
    structurally unavailable from the data this parser receives - never fabricated as a
    proxy for it.
    """
    for c in scored_candidates:
        c["repetition_count"] = sum(1 for o in scored_candidates if abs(o["val"] - c["val"]) < 0.001)

    scored_candidates.sort(
        key=lambda x: (x["score"], x["label_bonus"], x["status_bonus"], x["repetition_count"], x["standalone_bonus"], x["val"]),
        reverse=True,
    )
    best = scored_candidates[0]
    logger.debug(
        f"extract_amount/rank: selected val={best['val']} score={best['score']} tier={best['tier']} "
        f"repetition_count={best['repetition_count']} out of {len(scored_candidates)} candidate(s)"
    )
    return best


_LAST_RESORT_STATUS_WINDOW = 6  # lines - wider than the main scoring tie-break's window
# (_STATUS_PROXIMITY_WINDOW = 2): this tier only ever runs when nothing else was found at
# all, so it can afford to look further; a real receipt (PhonePe, see
# ocr_text/TG_20260721_151045_97_Srinithya.txt) placed its headline amount 4 lines from
# the status line ("Transaction Successful", "...", "Paid to", "<name>", "3,000").


def _amount_last_resort(ocr_lines: list, exclude_idx: set, position_excluded_from, all_ocr_lines: list = None) -> tuple:
    """
    `all_ocr_lines`: the UNFILTERED original OCR line list (before filter_relevant_lines
    removed status-bar/promo lines), used only by looks_like_ui_chrome_context below to
    find a candidate's TRUE original neighbor via OCRLine.index. This matters because the
    candidate's real neighbor - the very status-bar clock/battery line that makes it
    suspicious - is often exactly what filter_relevant_lines already removed from
    `ocr_lines` itself; checking positional adjacency within the already-filtered list
    (as this used to) makes the guard blind in precisely the cases it exists to catch
    (confirmed baseline-measurement bug: a device battery reading with no geometry
    available was selected as Amount because its true neighbor, the clock line, had
    already been filtered out before this check ever ran). Defaults to `ocr_lines` when
    not supplied, preserving positional-adjacency-only behavior for any caller without the
    original list at hand.

    Reached only when nothing survived normal collection+filtering. Two narrow, low-
    confidence signals, tried in order - both require the ENTIRE line to be just the
    marker+number (never a number embedded in a longer line: a phone number, an OTP, a
    date fragment), both require a nearby payment-status line, and both stay OUT of the
    promo/footer zone (position_excluded_from - see _footer_position_boundary), so this
    never guesses at an arbitrary number on an unrelated screenshot or inside a promo
    banner:

      3.1 - a standalone bare number next to a status line - the currency glyph was
            dropped by OCR entirely (a real observed Google Pay/PhonePe failure mode; see
            ocr_text/TG_20260721_130954_84_Srinithya.txt: "100" alone, no rupee marker
            anywhere in the whole file) - flagged "amount_marker_inferred". When MULTIPLE
            such candidates exist, the one CLOSEST to the status line wins, never simply
            the first one encountered - a real receipt (see
            ocr_text/TG_20260721_182724_100_Srinithya.txt) had a stray status-bar/battery
            digit fragment ("53", likely a battery percentage with the "%" dropped)
            positioned earlier in the OCR text than the real amount ("135"); picking the
            first match instead of the closest one fabricated Amount=53 from a genuinely
            separate, real OCR token that simply wasn't the amount.
      3.2 - a standalone line matching a common OCR mis-read of the "₹" glyph directly
            against digits ("?100", "R500") - flagged "currency_glyph_repaired".

    Returns (candidate_dict_or_None, flags: set).
    """
    all_ocr_lines = all_ocr_lines if all_ocr_lines is not None else ocr_lines
    original_by_index = {l.index: l for l in all_ocr_lines}
    status_idx = {i for i, l in enumerate(ocr_lines) if any(kw in l.text.lower() for kw in STATUS_KEYWORDS)}

    def distance_to_status(i):
        return min((abs(i - s) for s in status_idx), default=None)

    def near_status(i):
        d = distance_to_status(i)
        return d is not None and d <= _LAST_RESORT_STATUS_WINDOW

    def looks_like_ui_chrome_context(idx):
        """
        Content-based guard, independent of the position-based zone exclusion in
        filter_relevant_lines - defense against a stray UI number surviving on a cropped,
        scaled, or otherwise geometry-unreliable screenshot where zone exclusion can't be
        trusted. A candidate line whose IMMEDIATE neighbor is a bare clock time or a
        network indicator (4G/5G/Wi-Fi/LTE), or whose own text carries a "%" character
        (a battery reading OCR merged onto the same line, e.g. "60 %"), is treated as
        still-status-bar-adjacent content, never an amount.

        Neighbor lookup uses OCRLine.index (the line's position in the ORIGINAL, unfiltered
        OCR order - see all_ocr_lines above), not this list's own position - the candidate's
        true neighbor is frequently a status-bar line filter_relevant_lines already removed
        before `ocr_lines` (the filtered list) was even built, and checking positional
        adjacency within that already-filtered list would never find it.
        """
        candidate = ocr_lines[idx]
        if "%" in candidate.text:
            return True
        for neighbor_original_idx in (candidate.index - 1, candidate.index + 1):
            neighbor = original_by_index.get(neighbor_original_idx)
            if neighbor is None:
                continue
            neighbor_text = neighbor.text.strip()
            if BARE_TIME_RE.match(neighbor_text) or NETWORK_ICON_RE.match(neighbor_text) or BATTERY_RE.match(neighbor_text):
                return True
        return False

    def in_bounds(idx):
        if idx in exclude_idx or not near_status(idx):
            return False
        if position_excluded_from is not None and idx >= position_excluded_from:
            return False
        if looks_like_ui_chrome_context(idx):
            return False
        return True

    def sane_amount(val_str, val):
        if val <= 0:
            return False
        if val_str.isdigit() and (len(val_str) >= 8 or len(val_str) < 2):
            return False  # too long (looks like an ID) or a lone single digit (too weak a signal)
        return True

    bare_candidates = []
    for idx, line in enumerate(ocr_lines):
        if not in_bounds(idx):
            continue
        line_lower = line.text.lower()
        if any(kw in line_lower for kw in NEGATIVE_AMOUNT_CONTEXT):
            continue
        stripped = line.text.strip()
        if not AMOUNT_NUM_RE.fullmatch(stripped):
            continue  # not a standalone bare number - the whole line must be just the number
        val_str = stripped.replace(",", "")
        try:
            val = float(val_str)
        except ValueError:
            continue
        if not sane_amount(val_str, val):
            continue
        logger.debug(f"extract_amount/last_resort: standalone-near-status candidate on line {idx} ('{line.text}') val={val} distance_to_status={distance_to_status(idx)}")
        bare_candidates.append({
            "idx": idx, "val": val, "currency": "₹", "tier": "bare", "raw": stripped,
            "score": 35, "status_bonus": 0, "label_bonus": 0, "standalone_bonus": 1,
        })

    if bare_candidates:
        best = min(bare_candidates, key=lambda c: distance_to_status(c["idx"]))
        logger.debug(f"extract_amount/last_resort: {len(bare_candidates)} standalone-near-status candidate(s) - selected line {best['idx']} val={best['val']} (closest to status)")
        return best, {"amount_marker_inferred"}

    for idx, line in enumerate(ocr_lines):
        # Same in-bounds discipline as the plain-bare-number tier above - required here
        # even more than there: "2"/"7" as stand-ins for a mis-read "₹" are indistinguishable
        # from a perfectly ordinary leading digit of an unrelated number (a real garbled
        # receipt's "2763" fragment was misread as "₹2" + "763" = 763.0 without this check -
        # see ocr_text/TG_20260721_140401_91_Srinithya.txt line 10, RealOcrFixtureTests).
        if not in_bounds(idx):
            continue
        line_lower = line.text.lower()
        if any(kw in line_lower for kw in NEGATIVE_AMOUNT_CONTEXT):
            continue
        stripped = line.text.strip()
        m = CURRENCY_GLYPH_MISREAD_RE.match(stripped)
        if not m:
            continue
        val_str = m.group(1).replace(",", "")
        try:
            val = float(val_str)
        except ValueError:
            continue
        if not sane_amount(val_str, val):
            continue
        logger.debug(f"extract_amount/last_resort: currency-glyph-misread candidate on line {idx} ('{line.text}') val={val}")
        cand = {"idx": idx, "val": val, "currency": "₹", "tier": "bare", "raw": stripped,
                "score": 35, "status_bonus": 0, "label_bonus": 0, "standalone_bonus": 1}
        return cand, {"currency_glyph_repaired"}

    return None, set()


_AMOUNT_TOKEN_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _amount_string_variants(val: float) -> set:
    """Plain-digit-string forms of `val` that a genuine OCR token could take - integer
    ("799"), the same value with two decimals ("799.00"), or (for a genuinely fractional
    value) the full decimal and its trailing-zero-trimmed form."""
    if val == int(val):
        return {str(int(val)), f"{int(val)}.00"}
    s2 = f"{val:.2f}"
    return {s2, s2.rstrip("0").rstrip(".")}


# =====================================================================
# MAXIMAL-TOKEN GUARD (Part 4) - a companion to the traceability guard (_verify_traceable/
# _is_text_traceable), applied to every extracted text field. The traceability guard asks
# "does this value appear in the OCR text?" - a truncated PREFIX of a real token still
# passes that check, since it IS present, just incomplete (this is exactly how "019f8060"
# was accepted from OCR text reading "019f8060-8ad2-7a19-a5f9-709214ab447c" - a real
# production bug, see extract_reference_ids' old ID_VALUE_RE character-class cleaner).
# This guard asks the complementary question: "is there more of the SAME kind of
# character immediately touching this match?" If so, whatever produced the value cut it
# short at a point that isn't a real token boundary.
#
# _is_amount_traceable() below already embodies this exact principle for Amount - a
# numeric OCR token found via _AMOUNT_TOKEN_RE is matched maximally by construction (the
# regex is greedy over its own character class, so there is nothing to extend), and
# amounts are compared by NUMERIC EQUALITY across renderings (comma variants, glyph-prefix
# stripping) - a different technique from the anchor-and-extend approach below, suited to
# text fields whose boundaries aren't as cheaply enumerable as "a run of digits". Both
# guards enforce the identical "maximal, not fragment" rule; each uses the technique
# natural to its own domain rather than forcing one implementation to serve both.
# =====================================================================

_MAXIMAL_TOKEN_CHARSETS = {
    "reference_id": re.compile(r"[A-Za-z0-9\-_/.]"),
    "upi_id": re.compile(r"[\w.\-@]"),
    "name": re.compile(r"[^\W\d_]", re.UNICODE),  # letters, any script - never digits/punctuation
}


def _extend_to_maximal_token(value: str, ocr_lines: list, charset_key: str, candidate_idx=None) -> tuple:
    """
    Part 4: extends `value` to the full token it's a fragment of, if it is one. Finds
    `value` as a literal (case-insensitive) substring of an OCR line, then walks outward
    from both ends while the touching character belongs to `charset_key`'s character
    class - single line only, never concatenating across two physical OCR lines (that
    would risk fabricating a value never actually printed as one token - a genuinely
    OCR-split token, as seen in a second real FamApp receipt during this task, is left as
    a documented, honest limitation rather than reconstructed).

    `candidate_idx` (an int or iterable of ints) lets the caller name the specific line(s)
    it knows the value actually came from, checked before any other line - without it, an
    unrelated line elsewhere on the receipt that happens to contain the same substring
    could be matched instead, extending/rejecting based on the wrong occurrence.

    Returns (extended_value, was_extended: bool). When `value` isn't found on any
    considered line, returns (value, False) unchanged.
    """
    charset = _MAXIMAL_TOKEN_CHARSETS[charset_key]
    low_value = value.lower()

    def try_line(line):
        text = line.text
        start = text.lower().find(low_value)
        if start < 0:
            return None
        end = start + len(value)
        while start > 0 and charset.match(text[start - 1]):
            start -= 1
        while end < len(text) and charset.match(text[end]):
            end += 1
        return text[start:end]

    ordered_idx = []
    if candidate_idx is not None:
        ordered_idx = [candidate_idx] if isinstance(candidate_idx, int) else list(candidate_idx)
    for i in ordered_idx:
        if 0 <= i < len(ocr_lines):
            result = try_line(ocr_lines[i])
            if result is not None:
                return result, (result != value)

    for line in ocr_lines:
        result = try_line(line)
        if result is not None:
            return result, (result != value)
    return value, False


def _apply_maximal_token_guard(value, ocr_lines: list, charset_key: str, validator, flags: set, candidate_idx=None):
    """
    Applies the maximal-token guard to a single already-extracted value: extend, then
    re-validate with the SAME validator the field's own extractor already holds candidates
    to. Mutates `flags` with "value_extended_to_full_token" (extension changed the result
    and the extended value is still plausible) or "value_truncated_rejected" (extension
    changed the result but the extended value fails validation - discarded rather than
    ever keeping the known-truncated fragment). Returns the value unchanged when there was
    nothing to extend, the extended value when extension succeeded, or None when the
    extended value was rejected.
    """
    if not value:
        return value
    extended, was_extended = _extend_to_maximal_token(value, ocr_lines, charset_key, candidate_idx)
    if not was_extended:
        return value
    if validator(extended):
        flags.add("value_extended_to_full_token")
        return extended
    flags.add("value_truncated_rejected")
    return None


def _is_amount_traceable(val: float, ocr_lines: list, allow_glyph_prefix_strip: bool = False) -> bool:
    """
    Verifies the selected amount's digit sequence appears verbatim in the OCR text as a
    single, COMPLETE numeric token - normalizing only for thousands separators (a parsed
    1975 satisfies an OCR token "1,975") - never satisfied by a value that is merely a
    substring, reordering, or fragment of a LONGER number on the line. Each OCR numeric
    run is compared to the target as a WHOLE (via regex-extracted tokens, never a raw
    substring/`in` search on the blob) - "53" is never satisfied by a line containing only
    "135", "500" is never satisfied by "15000", "18" is never satisfied by "1,800".

    `allow_glyph_prefix_strip` is the ONE narrow, explicit exception: when the candidate
    came from the currency-glyph-misread tier (see _amount_last_resort 3.2 -
    "currency_glyph_repaired"), the OCR token legitimately looks like "7100" because a
    misread "₹" glyph is fused onto the front of the real digits - stripping exactly ONE
    leading character from that already-audited glyph class before comparing is the same
    category of narrow correction as the UTR digit-confusion fix, not a loosening of the
    fragment guard for arbitrary candidates.

    This is a narrower, stricter sibling of _verify_traceable (used for text fields) -
    Amount is numeric and a wrong NUMBER is the single most dangerous failure mode in an
    accounting system, so the bar here is "matches a real, complete token", not merely
    "is a substring somewhere".
    """
    targets = _amount_string_variants(val)
    for line in ocr_lines:
        for m in _AMOUNT_TOKEN_RE.finditer(line.text):
            token = m.group(0).replace(",", "")
            if token in targets:
                return True
            if allow_glyph_prefix_strip and CURRENCY_GLYPH_MISREAD_RE.match(m.group(0)):
                if CURRENCY_GLYPH_MISREAD_RE.match(m.group(0)).group(1).replace(",", "") in targets:
                    return True
    return False


def _amount_source_line_score(amount_val, ocr_lines):
    """
    Best-effort lookup of the OCR recognition score (OCRLine.score, PaddleOCR's own
    per-line confidence) of a line containing amount_val's digit sequence as a whole
    token - used only to decide whether the Part 4 upscale-retry is worth attempting for a
    value that WAS found. Returns None when unavailable (no OCR score data at all, e.g.
    the text-only fixtures in this test suite) - never treated as "low confidence" by
    should_retry_with_upscale, only an explicitly low score is.
    """
    if amount_val is None:
        return None
    targets = _amount_string_variants(amount_val)
    for line in ocr_lines:
        for m in _AMOUNT_TOKEN_RE.finditer(line.text):
            if m.group(0).replace(",", "") in targets:
                return line.score
    return None


def extract_amount(ocr_lines: list, exclude_idx=None, all_ocr_lines: list = None) -> tuple:
    """
    `all_ocr_lines`: the UNFILTERED original OCR lines (before filter_relevant_lines), passed
    through to _amount_last_resort so its content-based UI-chrome guard can find a
    candidate's true original neighbor even when that neighbor was itself already filtered
    out of `ocr_lines` - see _amount_last_resort's docstring. Defaults to `ocr_lines`.

    Determines the payment amount via four explicit, independently-logged stages (see
    _amount_collect / _amount_filter / _amount_score / _amount_rank) - split out of what
    used to be one large function once it started carrying scoring, tie-breaks, negative
    context, adjacency bridging, promo filtering, footer-position exclusion, and
    repetition counting all at once.

    Recovery order when normal filtering leaves nothing (deliberately in this order, not
    interchangeable): (1) the narrow last-resort tiers - a standalone bare number or
    glyph-misread near a status line, confined to the receipt body (never inside the
    promo/footer zone) - are tried FIRST; only if THOSE also find nothing does filtering
    get reverted to revive an explicitly promo/footer-excluded candidate as an absolute
    last resort ("promo_filter_bypassed" - for a genuinely promo-vocabulary-only receipt,
    e.g. "Transaction limit: Rs.1,00,000" with nothing else present at all). Reviving the
    excluded candidate FIRST would be wrong: a real receipt can have its headline amount
    missing a currency marker (see _amount_last_resort) AND a currency-marked promo value
    in the footer at the same time - reviving the promo value first would silently prefer
    the wrong one even though the real amount was recoverable from the receipt body.

    Every list built here is a fresh local, assembled entirely from THIS call's
    `ocr_lines` argument - there is no module-level or otherwise shared mutable state
    anywhere in this function (or file), so nothing here can ever leak an amount from a
    previously processed image into the next one.

    `exclude_idx` (typically the lines already consumed as Transaction ID/UTR/Reference
    Number - see extract_reference_ids) only ever suppresses the WEAKER bare-number tier -
    never the unambiguous currency-marked match, which is real regardless of what else is
    on that line (excluding the whole line would silently drop a genuine amount whenever
    OCR merges it onto the same physical line as a reference ID).

    Returns (amount_float_or_None, confidence, currency_symbol_or_None, flags: set) -
    flags names every heuristic that fired so an unusual result can always be traced back
    to the specific rule that produced it (see the CSV Flags column in process_image).
    """
    exclude_idx = exclude_idx or set()
    flags = set()

    position_excluded_from = _footer_position_boundary(ocr_lines)
    raw = _amount_collect(ocr_lines)
    filtered = _amount_filter(raw, ocr_lines, exclude_idx, position_excluded_from)

    if filtered:
        best = _amount_rank(_amount_score(filtered, ocr_lines))
    else:
        last_resort, lr_flags = _amount_last_resort(ocr_lines, exclude_idx, position_excluded_from, all_ocr_lines)
        if last_resort:
            flags |= lr_flags
            best = last_resort
        elif raw:
            # Absolute last resort: revert NEGATIVE-CONTEXT filtering unconditionally (see
            # the docstring above - "Transaction limit: Rs.1,00,000" with nothing else
            # present at all must still be recovered, even though "limit" matches
            # NEGATIVE_AMOUNT_CONTEXT). POSITION exclusion (promo/footer zone - see
            # _footer_position_boundary) is reverted ONLY for a candidate near a status
            # line (or when the receipt has no status line concept at all) - a value the
            # receipt places after "Contact PhonePe Support"/"View History"/etc. AND far
            # from any status line is structurally a promo/cross-sell figure, not the
            # transaction amount, no matter how little else survived OCR (confirmed live
            # bug via baseline measurement: a real receipt whose true amount was
            # unreachable by any earlier tier fell all the way through to this one, which
            # revived a promo banner's "up to ₹5,000" - far from the status line - instead
            # of the safe Unknown). A candidate near status but past an early, oddly-placed
            # button line (e.g. "Send Again ₹2,500" appearing before the real status/amount
            # in a garbled capture) is still legitimately revivable - status proximity, not
            # blanket position, is the deciding signal here.
            logger.debug("extract_amount: filtering left nothing and no in-body last-resort candidate found - reverting filter (promo_filter_bypassed)")
            flags.add("promo_filter_bypassed")
            status_idx_all = {i for i, l in enumerate(ocr_lines) if any(kw in l.text.lower() for kw in STATUS_KEYWORDS)}

            def near_any_status(idx):
                return not status_idx_all or min(abs(idx - s) for s in status_idx_all) <= _LAST_RESORT_STATUS_WINDOW

            reverted = [
                c for c in raw
                if not (c["tier"] == "bare" and c["idx"] in exclude_idx)
                and (position_excluded_from is None or c["idx"] < position_excluded_from or near_any_status(c["idx"]))
            ]
            best = _amount_rank(_amount_score(reverted, ocr_lines)) if reverted else None
        else:
            best = None

    if best is None:
        logger.debug("extract_amount: no amount candidates found in OCR text -> None")
        return None, 0.0, None, flags

    if not _is_amount_traceable(best["val"], ocr_lines, allow_glyph_prefix_strip="currency_glyph_repaired" in flags):
        logger.error(
            f"extract_amount: candidate val={best['val']} (line {best['idx']}: '{ocr_lines[best['idx']].text}') "
            f"is not traceable to a whole numeric token anywhere in the OCR text - discarding to {UNKNOWN} "
            f"as a safety measure (this should not normally happen)."
        )
        return None, 0.0, None, {"amount_untraceable"}

    if best["tier"] == "marked" and best.get("repetition_count", 1) > 1:
        flags.add("amount_confirmed_by_repetition")
    return best["val"], min(best["score"] / 100.0, 1.0), best["currency"], flags


def _looks_like_id_not_name(v: str) -> bool:
    """A real recipient name has spaces or is a short word; a long single alphanumeric
    token is almost always a merchant ID, QR ID, or account/UPI reference, not a name.
    EXCEPTION: a masked account number ('XXXXXXXX6425', '******4321') is deliberately NOT
    rejected here - when a receipt shows no counterparty name at all (e.g. PhonePe
    "Received from XXXXXXXX6425"), that masked account is the only identifier available and
    must be preserved exactly, never discarded to Unknown - see _looks_like_masked_account."""
    stripped = v.strip()
    if _looks_like_masked_account(stripped):
        return False
    if " " not in stripped and len(stripped) >= 10 and re.search(r"\d", stripped):
        return True
    return bool(UPI_HANDLE_RE.match(stripped))  # a bare UPI ID slipped in instead of a name


def _looks_like_app_or_bank(v: str) -> bool:
    """
    Rejects the receiver field ever holding an app brand name (e.g. the label match
    accidentally landed on the app's own header text instead of a real recipient). Matched
    whitespace-insensitively - "G Pay" (with a space) must be rejected exactly like "gpay"
    (the form actually listed in APP_BRANDS' keyword lists) - a real production bug: the
    exact-match-only version of this check let "G Pay" through as if it were a receiver
    name. Shared by both extract_receiver_name's CSV Name validator and
    resolve_transaction_parties' _party_validator, so fixing it here closes the gap for
    both at once rather than patching either call site separately.
    """
    low = re.sub(r"\s+", "", v.strip().lower())
    if not low:
        return True
    for app_name, keywords in APP_BRANDS.items():
        if low == re.sub(r"\s+", "", app_name.lower()):
            return True
        if any(low == re.sub(r"\s+", "", kw.lower()) for kw in keywords):
            return True
    return False


# Separators PaddleOCR renders between an app brand and the identity that follows it on the
# same line ("Google Pay • srinithyanyapathi12@okicici", "PhonePe·7286887509-2@axl"). U+00B7
# (middle dot) and U+2022 (bullet) are both seen in production - OCR conflates the two glyphs.
_APP_BRAND_SEPARATOR_RE = re.compile(r"[•·\-–|:]")


def _strip_app_brand_prefix(text: str):
    """
    Recognizes the "<App Brand><separator><identity>" construction a receipt uses to name
    which app an incoming payment landed in before naming the actual counterparty identity
    (e.g. "Google Pay • srinithyanyapathi12@okicici", "PhonePe·7286887509-2@axl"). Brand
    matching is whitespace/case-insensitive against APP_BRANDS (names and keywords alike),
    so "GPay", "G Pay", "Google Pay" are all recognized the same way.

    Returns:
    - the identity substring with the brand prefix removed, when a recognized brand prefix
      is found before a separator;
    - None, when the whole line IS just a brand name with nothing following it (a bare
      "G Pay" line) - the caller must look at a further line for the real identity;
    - the original text unchanged, when no brand prefix is present at all.
    """
    stripped = text.strip()
    if not stripped:
        return text
    if _looks_like_app_or_bank(stripped):
        return None
    match = _APP_BRAND_SEPARATOR_RE.search(stripped)
    if not match:
        return text
    prefix = re.sub(r"\s+", "", stripped[:match.start()].strip().lower())
    if not prefix:
        return text
    for app_name, keywords in APP_BRANDS.items():
        candidates = [app_name] + keywords
        if any(prefix == re.sub(r"\s+", "", c.lower()) for c in candidates):
            suffix = stripped[match.end():].strip()
            return suffix if suffix else None
    return text


_AMOUNT_SHAPED_RE = re.compile(r"^(?:rs\.?|inr|₹)?\s*[\d,]+(?:\.\d{1,2})?$", re.IGNORECASE)


def _looks_like_amount(v: str) -> bool:
    """Rejects an amount ('Rs. 799.00', '₹300') masquerading as a name - happens when a
    generic 'Paid'/'Amount Paid' trigger's tail is actually the money figure, not a name."""
    return bool(_AMOUNT_SHAPED_RE.match(v.strip()))


_MASKED_ACCOUNT_RE = re.compile(r"^[xX*]{2,}\d{2,}$")


def _looks_like_masked_account(v: str) -> bool:
    """True for a masked account number shape ('XXXXXXXXXXXX1058', '******4321', 'XXXX1234').
    Used two ways: (1) as a rejection for BankName specifically - a masked account isn't a
    literal bank NAME like 'HDFC Bank'; (2) as an explicit ACCEPTANCE exception for
    Name/SenderBank - a masked account is a legitimate account identifier in its own right
    and must be preserved exactly (never discarded, expanded, or replaced) when it's the
    only identifying value a receipt actually shows."""
    return bool(_MASKED_ACCOUNT_RE.match(v.strip()))


def _looks_like_linked_account_display(v: str) -> bool:
    """Rejects an '<App> - name@handle' linked-account display line ('Google Pay -
    srinithyanyapathi12@oksbi', 'PhonePe - 9949772773@axl') from being mistaken for a
    person/merchant name. This is how GPay/PhonePe show which of the receipt OWNER's own
    linked apps/accounts is involved (e.g. after a 'To:'/'Credited to' label pointing at the
    device owner's own account) - it is never the counterparty's actual name."""
    stripped = v.strip()
    if "@" not in stripped:
        return False
    prefix = re.split(r"[•·|]", stripped, maxsplit=1)[0].strip().lower()
    return any(prefix == app.lower() or prefix in kws for app, kws in APP_BRANDS.items())


def _looks_like_datetime(v: str) -> bool:
    """Rejects a payment-timestamp fragment ('at 08:12 AM, 02 May 2026') masquerading as a
    name - happens when an ambiguous single-word trigger like bare 'Paid' lands on a
    timestamp line (e.g. 'Paid at 08:12 AM, 02 May 2026') instead of the actual name line."""
    return bool(TIME_RE.search(v)) or parse_date_to_iso(v) is not None


# Lines that can never be receiver text, and can never even be considered as a receiver
# label/value match in the first place - a payment timestamp phrase, wherever it appears,
# must never be folded into (or mistaken for) the receiver name. "paid" as a bare weak
# trigger must never match a "Paid at"/"Paid on" line - excluding the whole line up front
# (rather than relying only on cleaning/validating its tail) guarantees that.
RECEIVER_BLOCKED_LINE_RE = re.compile(
    r"\bpaid\s+at\b|\bpaid\s+on\b|\bpayment\s+at\b|\btimestamp\b|\btoday\b|\byesterday\b|\bdate\b|\btime\b",
    re.IGNORECASE,
)
# A candidate receiver value that is itself the START of another field's own label (e.g.
# "Order ID 123456", "UPI Ref No 123456") is that other field leaking in, never a real name.
_OTHER_FIELD_LABEL_RE = re.compile(
    r"^(order\s+id|upi\s+ref\s*no\.?|upi\s+reference\s+number|utr(\s+no\.?)?|"
    r"transaction\s+id|txn\s+id|upi\s+id|reference\s+(number|id|no\.?))\b",
    re.IGNORECASE,
)
# Section-boundary labels: when accumulating a (possibly word-wrapped, multi-line) receiver
# value - see _extract_paytm_for_receiver - a line STARTING with one of these marks the next
# field/section on the receipt, so value accumulation must stop before it, never include it.
RECEIVER_SECTION_STOP_RE = re.compile(
    r"^(from|paid\s+at|paid\s+on|payment\s+at|order\s+id|upi\s+ref\s*no\.?|upi\s+reference\s+number|"
    r"upi\s+id|view\s+details|view\s+history|transaction\s+id|txn\s+id|utr|bank\s+reference|"
    r"transfer\s+details|banking\s+name|split\s+this\s+payment|split\s+expense)\b",
    re.IGNORECASE,
)


def _looks_like_other_field_label(v: str) -> bool:
    return bool(_OTHER_FIELD_LABEL_RE.match(v.strip()))


# Part 3.1 - a receiver candidate must justify itself structurally, not merely avoid
# looking like some OTHER field. These are the words a branding/marketing header is built
# from ("Paid securely on", "Powered by", "Paid via", "Paid using") - never blacklisting a
# specific phrase (a new app's header wording is unbounded), just the grammatical function
# words that can never, on their own, BE a payee name.
_NAME_STOPWORDS = {
    "on", "via", "by", "at", "with", "to", "from", "in", "for",
    "securely", "successfully", "using", "powered",
}
_DANGLING_PREPOSITION_RE = re.compile(
    r"\b(?:on|via|by|at|with|to|from|in|for)$", re.IGNORECASE
)


def _looks_like_plausible_name(v: str) -> bool:
    """
    Part 3.1: rejects a receiver candidate unless it has real name content - at least one
    token that isn't a stopword/preposition, isn't entirely lowercase function words, is
    long enough and alphabetic, and doesn't dangle off a trailing preposition. This is
    what stops "securely on" (from PhonePe/Navi's "Paid securely on" branding header) -
    and the equivalent fragment from any app's branding wording we haven't seen yet -
    without ever naming that specific phrase.
    """
    stripped = v.strip()
    if len(stripped) < 3 or not re.search(r"[^\W\d_]", stripped, re.UNICODE):
        return False
    tokens = re.findall(r"[^\W\d_]+", stripped, re.UNICODE)
    if not tokens:
        return False
    if not any(t.lower() not in _NAME_STOPWORDS for t in tokens):
        return False  # every token is a stopword/preposition - no real name content at all
    if all(t.lower() in _NAME_STOPWORDS for t in tokens):
        return False  # entirely function words (redundant with above, kept explicit per spec)
    if _DANGLING_PREPOSITION_RE.search(stripped):
        return False  # "... on" / "... via" / "... by" - a branding fragment, not a name
    return True


# Part 3 (Direction-Aware Sender/Receiver Resolution task) - receipt UI chrome (status
# lines, action buttons, branding footers) that must never be accepted as a party name,
# wherever it's found. Rejected at VALUE validation, not by anchor position, so a future
# trigger/anchor that happens to land on one of these is caught the same way
# _looks_like_plausible_name already catches branding fragments above - reused by every
# name-consuming validator (extract_receiver_name's Name validator, _party_validator, and
# the LLM fallback's shape check - see _LLM_FIELD_SHAPE_VALIDATORS) so this is exactly one
# list, not three copies that can drift apart.
_UI_CHROME_LABELS = {
    "transaction successful", "transfer details", "view history", "share receipt",
    "paid successfully", "processing", "send again", "split expense", "pay again",
    "having issues", "banking name", "powered by", "bank name", "powered by ads",
}
# "Contact <brand> Support" is matched structurally (any brand) rather than listed per
# app - a not-yet-seen app's own "Contact X Support" line is caught the same way, with no
# branch on which app produced it (Part 4).
_CONTACT_SUPPORT_RE = re.compile(r"(?i)^contact\b.*\bsupport$")


def _looks_like_ui_chrome_label(v: str) -> bool:
    """True for a Part 3 UI-chrome/button/branding label - never a real party name or
    receiver, regardless of which trigger/anchor happened to find it."""
    normalized = re.sub(r"[?.:!]+$", "", v.strip().lower())
    if normalized in _UI_CHROME_LABELS:
        return True
    return bool(_CONTACT_SUPPORT_RE.match(normalized))


def _extract_value_after_standalone_label(ocr_lines: list, labels: list, exclude_idx=None) -> tuple:
    """
    Matches only when an ENTIRE OCR line (trimmed, case-insensitive) equals one of `labels`
    exactly - not a substring match anywhere in the line. This is the safe way to use a
    single generic word (e.g. "For") as a label: a substring match would false-fire on
    unrelated text elsewhere in the receipt. Returns (next_line_text_or_None, label_line_index).
    """
    exclude_idx = exclude_idx or set()
    label_set = {l.lower() for l in labels}
    for idx, line in enumerate(ocr_lines):
        if idx in exclude_idx:
            continue
        if line.text.strip().lower() in label_set and idx + 1 < len(ocr_lines):
            return ocr_lines[idx + 1].text.strip(), idx
    return None, -1


def _extract_paytm_for_receiver(ocr_lines: list, cleaner, validator) -> tuple:
    """
    Paytm's "For" merchant-purpose label, handled more robustly than a plain standalone-line
    match: OCR sometimes keeps "For" alone on its own line, and sometimes merges it onto the
    same line as the start of the (often word-wrapped) merchant heading below it - both
    shapes are accepted here. The value is then accumulated across up to 2 lines total (to
    reassemble a heading that visually wraps onto a second line, e.g. "Hyderabad Metro QR" +
    "Tickets"), stopping the instant a section-boundary label (RECEIVER_SECTION_STOP_RE) or a
    timestamp-like line (RECEIVER_BLOCKED_LINE_RE) is seen, so a timestamp or the next
    field's label can never be swept into the merchant name.
    Returns (value_or_None, label_line_index).
    """
    for idx, line in enumerate(ocr_lines):
        text = line.text.strip()
        low = text.lower()
        if low == "for":
            lead, start_idx = "", idx + 1
        elif low.startswith("for ") and not RECEIVER_SECTION_STOP_RE.match(text[4:].strip()):
            lead, start_idx = text[4:].strip(), idx + 1
        else:
            continue

        parts = [lead] if lead else []
        j = start_idx
        while j < len(ocr_lines) and len(parts) < 2:
            nxt = ocr_lines[j].text.strip()
            if not nxt or RECEIVER_SECTION_STOP_RE.match(nxt) or RECEIVER_BLOCKED_LINE_RE.search(nxt):
                break
            parts.append(nxt)
            j += 1

        if not parts:
            continue
        candidate = cleaner(" ".join(parts))
        if candidate and validator(candidate):
            return candidate, idx
    return None, -1


# Part 3.3 - a line whose FIRST WORD is "to" (optionally followed by ":") is a STRONG
# structural signal ("to P N SRI NITHYA", "To: BAATHUKA KISHORE KUMAR") - fundamentally
# different from the WEAK case of bare "to" appearing as a substring anywhere mid-line,
# which is far more likely to land on unrelated text (a branding header, an amount line).
# One pattern covers both the bare and colon-suffixed forms so "to X" and "To: X" are
# resolved by the same mechanism rather than two that could silently disagree.
#
# Deliberately "to" ONLY, never "from": a leading "from"/"From:" line identifies the
# SENDER (see resolve_transaction_parties), a different question entirely - "to" and
# "from" must never be pooled as if disagreeing about the same field. A receipt showing
# both "to P N SRI NITHYA" and "from AKUNOORU VASANTHI" has a definite receiver (the "to"
# one) and a definite, DIFFERENT sender - not an ambiguous receiver.
_LEADING_TO_RE = re.compile(r"^to\s*:?\s+(.+)$", re.IGNORECASE)


def _extract_leading_to_from_receiver(ocr_lines: list, cleaner, validator) -> tuple:
    """
    Collects EVERY line matching the strong leading-"to" pattern (not just the first), so
    that if multiple such lines disagree on the name (Part 3.4 - "to <X>" and "To: <Y>"
    naming different people), that disagreement can be resolved deliberately - preferring
    whichever candidate's line sits closest to the receipt's amount line - rather than
    silently returning whichever happened to be scanned first.

    Returns (value, line_index, ambiguous: bool) or (None, -1, False).
    """
    matches = []
    for idx, line in enumerate(ocr_lines):
        m = _LEADING_TO_RE.match(line.text.strip())
        if not m:
            continue
        candidate = cleaner(m.group(1))
        if candidate and validator(candidate):
            matches.append((idx, candidate))

    if not matches:
        return None, -1, False

    distinct_values = {v for _, v in matches}
    if len(distinct_values) == 1:
        idx, value = matches[0]
        return value, idx, False

    amount_idx = next(
        (i for i, l in enumerate(ocr_lines) if AMOUNT_DIRECT_RE.search(l.text.lower())),
        None,
    )
    if amount_idx is not None:
        idx, value = min(matches, key=lambda c: abs(c[0] - amount_idx))
    else:
        idx, value = matches[0]
    logger.debug(f"extract_receiver_name: leading to/from tier found DISAGREEING candidates {sorted(distinct_values)} - picked '{value}' (nearest the amount line) - receiver_ambiguous")
    return value, idx, True


def _extract_weak_trigger_receiver(ocr_lines: list, cleaner, validator) -> tuple:
    """
    Part 3.2 - bare "paid"/"to"/"from" as a same-line substring: the most ambiguous
    signal, since these words appear constantly in branding/marketing headers ("Paid
    securely on", "Powered by", ...) as well as genuine payee labels. Every same-line
    match is collected (not just the first); when a payment-status line ("Payment
    successful", "Completed", ...) is present, any candidate found BEFORE the status line
    is dropped whenever at least one candidate exists AFTER it - on a real receipt, the
    branding/marketing header always precedes the status line, and the payee details
    always follow it. Returns (value, line_index) or (None, -1).

    Lines at or past the first footer/promo-block marker (_footer_position_boundary,
    shared with extract_amount) are never scanned here - confirmed live bug via baseline
    measurement: a receipt with no payee label at all let this bare substring match "to"
    inside an unrelated stock-tips promo card below the footer, once nothing better was
    found above it. Scoped to ONLY this weakest tier (not the strong/standalone/leading-
    to-from tiers tried first, nor resolve_transaction_parties' own anchored "From"/"to"
    lookups) - those are already anchored to an explicit label and, per a real Paytm
    receipt (tests/fixtures/paytm_bill_payment_235.txt) that legitimately places its
    "From"/sender section after a "View Details"/"View History" button, must never be
    bounded by this same cutoff.
    """
    footer_boundary = _footer_position_boundary(ocr_lines)
    status_lines = [i for i, l in enumerate(ocr_lines) if any(kw in l.text.lower() for kw in STATUS_KEYWORDS)]
    first_status = min(status_lines) if status_lines else None

    candidates = []
    for idx, line in enumerate(ocr_lines):
        if footer_boundary is not None and idx >= footer_boundary:
            continue
        low = line.text.lower()
        for alias in sorted(PAYEE_WEAK_TRIGGERS, key=len, reverse=True):
            m = re.search(r"\b" + re.escape(alias) + r"\b", low)
            if not m:
                continue
            tail = cleaner(_clean_tail(line.text[m.end():]))
            if tail and validator(tail):
                candidates.append((idx, tail))
            break  # longest-alias-wins per line, same convention as extract_labeled_field

    if not candidates:
        return None, -1

    if first_status is not None:
        after_status = [c for c in candidates if c[0] > first_status]
        if after_status:
            if len(after_status) != len(candidates):
                logger.debug(
                    f"extract_receiver_name: suppressed {len(candidates) - len(after_status)} weak-trigger "
                    f"candidate(s) found before the status line (line {first_status}) in favor of one found after it"
                )
            candidates = after_status

    idx, value = candidates[0]
    return value, idx


def extract_receiver_name(ocr_lines: list, app_name: str = None) -> tuple:
    def cleaner(name_part: str) -> str:
        # A masked account number ('XXXXXXXX6425', '******4321') IS the whole value in its
        # own right when it's the only counterparty identifier a receipt shows (e.g. PhonePe
        # "Received from XXXXXXXX6425") - preserved byte-for-byte, never run through the
        # stripping rules below (which exist to remove a masked-account FRAGMENT trailing a
        # longer name like "D Lahari Varma XXXX1234", not to blank out a value that IS one).
        trimmed = name_part.strip()
        if _looks_like_masked_account(trimmed):
            return trimmed
        # A leading "to" survives when the weak "paid" trigger matches a "Paid to X" line
        # (the strong "paid to" alias already tried and rejected that same line first) -
        # strip it so a leftover "to 9876543210" can't be mistaken for part of a name.
        name_part = re.sub(r"(?i)^to\s+", "", name_part)
        name_part = re.sub(r"@[a-zA-Z0-9]+", "", name_part)
        name_part = re.sub(r"(?i)\b(?:a/c|acc|account|ac)\s*(?:no\.?)?\s*[\*xX\d]+", "", name_part)
        name_part = re.sub(r"(?i)\bxx+\d+\b", "", name_part)
        name_part = re.sub(r"(?i)\b\*\*+\d+\b", "", name_part)
        # A trailing bare amount fragment - OCR sometimes merges the label, name, AND
        # amount onto one physical line with no separator at all ("To:Fortune heights co.
        # op.ho... 22,000" - confirmed live bug via baseline measurement, real Paytm money-
        # transfer receipt). A real name never legitimately ends in a comma-grouped/
        # decimal number, so stripping one trailing whitespace-separated numeric run here
        # is safe and narrowly scoped - it never touches a number embedded mid-name.
        name_part = re.sub(r"\s+[\d,]+(?:\.\d{1,2})?\s*$", "", name_part)
        collapsed = re.sub(r"\s+", " ", name_part).strip()
        # A trailing "..." is the app's own truncation marker (a real Paytm receipt UI
        # genuinely displays "Fortune heights co. op.ho..." with no fuller name ever shown
        # anywhere - see paytm_bank_transfer_22000.txt), never OCR noise to clean up -
        # preserved as-is rather than falling into the blanket trailing-punctuation strip
        # below, which would otherwise silently eat it and understate the truncation.
        if collapsed.endswith("..."):
            return collapsed
        return collapsed.strip(" -:.,")

    def validator(v):
        # A masked account number is always accepted outright, bypassing every check below
        # (including the "must contain a letter" gate, which a pure-asterisk mask like
        # "******4321" would otherwise fail) - see _looks_like_masked_account.
        if _looks_like_masked_account(v):
            return True
        # A real name contains at least one letter in ANY script (Unicode-aware, so
        # Hindi/Telugu/Tamil/Kannada/Malayalam names are accepted, not just Latin ones).
        # This also rejects "Paid ₹300"-style false matches where the generic "Paid"
        # trigger lands on an amount, not a name - and never a bank/merchant/app/UPI ID,
        # never another field's own label leaking in ("Order ID 123456"), never a
        # "<App> - handle@bank" linked-account display ("Google Pay - name@oksbi"), nor a
        # payment timestamp ("Paid at 08:12 AM, 02 May 2026") that a bare "Paid" trigger
        # could otherwise grab in place of the real name line. Part 3.1: and never a
        # branding/marketing fragment ("securely on") that fails to justify itself as
        # actual name content, regardless of which trigger (however new/unseen) found it.
        if len(v) < 2 or not re.search(r"[^\W\d_]", v, re.UNICODE):
            return False
        return not (
            _looks_like_id_not_name(v) or _looks_like_app_or_bank(v) or _looks_like_amount(v)
            or _looks_like_datetime(v) or _looks_like_other_field_label(v)
            or _looks_like_linked_account_display(v) or _looks_like_ui_chrome_label(v)
        ) and _looks_like_plausible_name(v)

    # Paytm's "For" merchant label is tried first (app-specific rule, per spec) - it's a
    # stronger, more precise signal than the generic triggers below when this app is known.
    if app_name == "Paytm":
        value, idx = _extract_paytm_for_receiver(ocr_lines, cleaner, validator)
        if value:
            return value, 0.75, set()

    if app_name == "Google Pay":
        value, idx, ambiguous = _extract_leading_to_from_receiver(ocr_lines, cleaner, validator)
        if value:
            return value, 0.75, ({"receiver_ambiguous"} if ambiguous else set())

    # Timestamp-ish lines are excluded up front from every remaining pass below, so a
    # "Paid at"/"Date"/"Time" line can never be scanned as a label match OR a next-line
    # value by any of the generic triggers (this is what stops the bare "paid" weak
    # trigger from ever matching a "Paid at 08:12 AM, 02 May 2026" line). Deliberately NOT
    # also bounded by the footer/promo-block position here - some real receipt layouts
    # (a real Paytm capture, see tests/fixtures/paytm_bill_payment_235.txt) legitimately
    # place the "From"/sender section AFTER a "View Details"/"View History" button, so a
    # blanket cutoff here would discard a genuine strong-tier match. The footer/promo
    # boundary IS applied, narrowly, inside the weak tier only (see
    # _extract_weak_trigger_receiver) - that tier's bare "to"/"paid" substring match is the
    # one confirmed (via baseline measurement) to land inside unrelated promo copy once
    # nothing better was found above the footer; the strong/standalone/leading-to-from
    # tiers tried first are already anchored to an explicit label and don't share that risk.
    candidate_lines = [l for l in ocr_lines if not RECEIVER_BLOCKED_LINE_RE.search(l.text)]

    # --- Strong tier (Part 3.3): explicit multi-word phrases, standalone labels, and a
    # leading "to"/"from" line - tried in that order, ANY one found is returned immediately
    # without ever falling to the weak/ambiguous tier below.
    value, conf, idx = extract_labeled_field(
        candidate_lines, PAYEE_STRONG_TRIGGERS, cleaner=cleaner, validator=validator,
        same_line_conf=0.8, next_line_conf=0.6,
    )
    if value:
        # A strong trigger resolved via the next-line fallback (conf == next_line_conf)
        # is reliable when the matched line is a CLEAN standalone label ("Received from"
        # on its own line, value on the next) - extremely common and not suspicious on its
        # own. It is NOT reliable when the trigger word instead landed somewhere INSIDE a
        # longer, unrelated line (e.g. "merchant" matching mid-sentence in "Pay to
        # BharatPe Merchant") - there the "next line" is whatever happens to follow, which
        # may be unrelated button/UI text ("Pay again") that still separately passes the
        # plausibility validator. Only the second case gets flagged - never naming the
        # specific trigger word or value involved, so this generalizes to any future
        # trigger/next-line combination that shares the same shape, not just this receipt.
        flags = set()
        if conf == 0.6 and 0 <= idx < len(candidate_lines) and not _is_clean_standalone_trigger_line(candidate_lines[idx].text, PAYEE_STRONG_TRIGGERS):
            flags.add("receiver_next_line_fallback")
        return value, conf, flags
    raw_val, _ = _extract_value_after_standalone_label(candidate_lines, PAYEE_STANDALONE_LABEL_TRIGGERS)
    if raw_val:
        cleaned = cleaner(raw_val)
        if cleaned and validator(cleaned):
            logger.debug(f"Receiver name resolved via standalone label fallback: '{cleaned}'")
            return cleaned, 0.7, set()
    value, idx, ambiguous = _extract_leading_to_from_receiver(candidate_lines, cleaner, validator)
    if value:
        logger.debug(f"Receiver name resolved via leading to/from tier: '{value}'" + (" (ambiguous)" if ambiguous else ""))
        return value, 0.7, ({"receiver_ambiguous"} if ambiguous else set())

    # --- Weak tier (Part 3.2/3.3): only reached when NO strong signal produced anything -
    # bare "paid"/"to"/"from" as a same-line substring, position-aware relative to the
    # status line, every candidate still required to pass the full plausibility validator.
    value, idx = _extract_weak_trigger_receiver(candidate_lines, cleaner, validator)
    if value:
        logger.debug(f"Receiver name resolved via weak trigger fallback: '{value}' (receiver_weak_trigger)")
        return value, 0.6, {"receiver_weak_trigger"}
    return None, 0.0, set()


def _is_valid_upi_id(v: str) -> bool:
    """Accepts only a plausible UPI VPA shape; explicitly rejects URLs, full email
    addresses (dotted domains like gmail.com/yahoo.com), and strings with whitespace."""
    if not v or " " in v:
        return False
    if re.search(r"https?://|www\.", v, re.IGNORECASE):
        return False
    if not UPI_HANDLE_RE.match(v):
        return False
    local, _, domain = v.partition("@")
    if "." in domain or len(local) < 2 or len(domain) < 2:
        return False
    return True


def extract_upi_id(ocr_lines: list) -> tuple:
    value, conf, _ = extract_labeled_field(
        ocr_lines, UPI_ID_LABEL_ALIASES, validator=_is_valid_upi_id,
        same_line_conf=0.9, next_line_conf=0.7,
    )
    if value:
        return value, conf
    # Fallback: an unlabeled but well-formed UPI handle is still solid (if lower-confidence)
    # evidence. Match the FULL "word@word.word..." run first (dots included) so a real
    # email like "john@gmail.com" is captured whole and then correctly rejected by
    # _is_valid_upi_id - matching only "[a-zA-Z]{2,}" up front would truncate at the first
    # dot and let "john@gmail" (a prefix of the email) slip through as if it were valid.
    for line in ocr_lines:
        m = re.search(r"[\w.\-]{2,}@[\w.\-]{2,}", line.text)
        if m and _is_valid_upi_id(m.group(0)):
            logger.debug(f"UPI ID resolved via unlabeled fallback: '{m.group(0)}'")
            return m.group(0), 0.5
    return None, 0.0


def extract_bank_name(ocr_lines: list, exclude_idx=None) -> tuple:
    value, conf, _ = extract_labeled_field(
        ocr_lines, BANK_NAME_LABEL_ALIASES, validator=lambda v: len(v) >= 2 and not _looks_like_masked_account(v) and v.strip().lower() != "bank name",
        same_line_conf=0.75, next_line_conf=0.55, exclude_idx=exclude_idx,
    )
    if value:
        return value, conf
    # Bank names are frequently a standalone line ending in "Bank" (e.g. "HDFC Bank",
    # "State Bank of India") rather than following an explicit "Bank Name:" label - a
    # label-then-value match would wrongly capture only the word(s) *after* "bank".
    # Treat such a whole line as the candidate instead.
    exclude_idx = exclude_idx or set()
    for idx, line in enumerate(ocr_lines):
        if idx in exclude_idx or is_probable_status_bar_line(line):
            continue
        text = line.text.strip()
        # Rejects lines with a masked-account-style digit run (5+ digits), or "@"/"₹"/":"
        # noise, but ALLOWS a short trailing account-suffix like "State Bank Of India -
        # 6263" or "Union Bank of India 1058" (last-4-digits display), which a stricter
        # 4-digit threshold used to wrongly discard.
        if 4 <= len(text) <= 40 and re.search(r"\bbank\b", text, re.IGNORECASE) and not re.search(r"[:@₹]|\d{5,}", text):
            logger.debug(f"Bank name resolved via whole-line 'ends in Bank' fallback: '{text}'")
            return text, 0.55
    return None, 0.0


def extract_sender_bank(ocr_lines: list, exclude_idx=None) -> tuple:
    # "Debited From" is frequently followed by a masked account number line
    # ("XXXXXXXXXXXX1058") rather than a bank name - unlike BankName, that IS accepted here:
    # a masked account number is a legitimate, valuable identifier of which of the payer's
    # accounts was used, and must be preserved exactly, never discarded (see Bug 1/6).
    value, conf, _ = extract_labeled_field(
        ocr_lines, SENDER_BANK_LABEL_ALIASES, validator=lambda v: len(v) >= 2 and v.strip().lower() != "bank name",
        same_line_conf=0.8, next_line_conf=0.6, exclude_idx=exclude_idx,
    )
    return value, conf


# Status detection (meaning-based, app-agnostic): a small vocabulary of unambiguous
# multi-word phrases plus common single words, tried strong-to-weak. Separate from
# STATUS_KEYWORDS above, which is load-bearing elsewhere (Amount/Direction/Receiver
# status-line proximity heuristics) and must not be touched for this.
STRONG_STATUS_PHRASES = {
    "Success": [
        "payment successful", "transaction successful", "payment completed",
        "transaction completed", "payment done", "sent successfully",
        "received successfully", "money sent successfully", "money received successfully",
        "transaction complete", "paid successfully", "money paid successfully",
    ],
    "Failed": [
        "transaction failed", "payment failed", "transaction declined", "payment declined",
        "transaction rejected", "payment rejected", "transaction cancelled", "payment cancelled",
    ],
    "Pending": [
        "transaction pending", "payment pending", "payment processing", "transaction processing",
    ],
}
WEAK_STATUS_WORDS = {
    "Success": ["successful", "success", "completed", "paid", "complete"],
    "Failed": ["failed", "failure", "declined", "rejected", "cancelled", "canceled"],
    "Pending": ["pending", "processing", "waiting"],
}
# Generic receipt-structure words that legitimately sit next to a bare status word on a real
# receipt ("Order Successful", "Money Transfer Successful") - a small, closed, extensible
# vocabulary (same pattern as other label/trigger lists in this file), NOT a business-name
# blacklist. A bare/weak status word is only trusted when everything ELSE left on its line
# reduces to nothing, a currency amount, a date/time fragment, or one of these words; any other
# leftover word more plausibly names a business/receiver ("Success Traders") than a payment
# status, so the match is rejected.
_STATUS_STRUCTURAL_CONTEXT_WORDS = {"order", "payment", "transaction", "money", "transfer", "request"}
_STATUS_AMOUNT_FRAGMENT_RE = re.compile(r"[₹$]?\s*\d[\d,]*(?:\.\d{1,2})?")
_STATUS_DATE_TIME_FRAGMENT_RE = re.compile(
    r"\d{1,2}[:.]\d{2}(?:\s*[ap]\.?m\.?)?|\d{1,2}\s+[a-z]{3,9},?\s*\d{0,4}", re.IGNORECASE
)
_STATUS_SEPARATOR_RE = re.compile(r"[·|:;,\-]")


def _levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def _fuzzy_matches_status_word(token: str, keyword: str) -> bool:
    """Tolerates common OCR misreads (Succesful, Successfull, Succes) without over-matching
    unrelated short words."""
    if len(token) < 4 or len(keyword) < 4:
        return False
    max_distance = 1 if len(keyword) <= 8 else 2
    return _levenshtein_distance(token, keyword) <= max_distance


def _status_context_is_safe(remainder: str) -> bool:
    """True when whatever is left on the line after removing the matched status word is
    nothing, an amount, a date/time fragment, or a known receipt-structure word."""
    cleaned = _STATUS_DATE_TIME_FRAGMENT_RE.sub(" ", remainder)
    cleaned = _STATUS_AMOUNT_FRAGMENT_RE.sub(" ", cleaned)
    cleaned = _STATUS_SEPARATOR_RE.sub(" ", cleaned)
    leftover_words = re.findall(r"[a-z]+", cleaned.lower())
    return all(w in _STATUS_STRUCTURAL_CONTEXT_WORDS for w in leftover_words)


def _match_status_strong_phrase(text: str, buckets):
    low = text.lower()
    for bucket in buckets:
        for phrase in STRONG_STATUS_PHRASES[bucket]:
            m = re.search(re.escape(phrase), low)
            if m:
                return bucket, text[m.start():m.end()], 0.95
    return None


def _match_status_weak_word(text: str, buckets, fuzzy: bool = False):
    low = text.lower()
    tokens = re.findall(r"[a-z]+", low)
    if not tokens or len(tokens) > 6:
        return None
    for bucket in buckets:
        for word in WEAK_STATUS_WORDS[bucket]:
            if fuzzy:
                candidates = [t for t in tokens if t != word and _fuzzy_matches_status_word(t, word)]
            else:
                candidates = [word] if word in tokens else []
            for candidate in candidates:
                m = re.search(r"\b" + re.escape(candidate) + r"\b", low)
                if m and _status_context_is_safe(low[:m.start()] + low[m.end():]):
                    return bucket, text[m.start():m.end()], (0.65 if fuzzy else 0.75)
    return None


# Terminal outcomes (Success/Failed) always outrank a Pending match: a resolved-transaction
# line ("Money paid successfully") is the true outcome even if an earlier in-flow progress
# line ("Payment processing with Trio") also appears above it on the same receipt.
_TERMINAL_STATUS_BUCKETS = ("Success", "Failed")
_ALL_STATUS_BUCKETS = ("Success", "Failed", "Pending")


def extract_status(ocr_lines: list) -> tuple:
    """Meaning-based status detection across the whole OCR text, for any UPI/banking app
    layout: tries unambiguous multi-word phrases first, then single ambiguous words guarded
    by line-context validation (rejects e.g. 'Success Traders' as a business name rather than
    a status), then OCR-error-tolerant fuzzy matches of those same words - in that
    strong-to-weak order, across all lines, so the most specific match anywhere wins
    regardless of which line it is on. Within each tier, a terminal Success/Failed match
    outranks a Pending match. Preserves the exact wording/casing found (e.g. 'Payment
    Successful' vs 'Successful') since Status must stay a verbatim substring of the OCR text
    (see _VERBATIM_FIELDS).
    """
    for matcher in (
        lambda t: _match_status_strong_phrase(t, _TERMINAL_STATUS_BUCKETS),
        lambda t: _match_status_weak_word(t, _TERMINAL_STATUS_BUCKETS, fuzzy=False),
        lambda t: _match_status_strong_phrase(t, ("Pending",)),
        lambda t: _match_status_weak_word(t, ("Pending",), fuzzy=False),
        lambda t: _match_status_weak_word(t, _TERMINAL_STATUS_BUCKETS, fuzzy=True),
        lambda t: _match_status_weak_word(t, ("Pending",), fuzzy=True),
    ):
        for line in ocr_lines:
            result = matcher(line.text)
            if result:
                bucket, matched_text, conf = result
                logger.info(f"Status detected: {matched_text} -> {bucket}")
                return matched_text, conf
    logger.info("No payment status detected. Status: Unknown")
    return None, 0.0


def extract_payment_method(ocr_lines: list) -> tuple:
    value, conf, _ = extract_labeled_field(
        ocr_lines, PAYMENT_METHOD_LABEL_ALIASES, validator=lambda v: len(v) >= 2,
        same_line_conf=0.8, next_line_conf=0.6,
    )
    if value:
        return value, conf
    for line in ocr_lines:
        low = line.text.lower()
        m = PAYMENT_METHOD_UPI_RE.search(low)
        if m:
            return line.text[m.start():m.end()], 0.5
        for kw in PAYMENT_METHOD_KEYWORDS:
            if kw in low:
                idx = low.index(kw)
                return line.text[idx:idx + len(kw)], 0.5
    return None, 0.0


def extract_remarks(ocr_lines: list) -> tuple:
    value, conf, _ = extract_labeled_field(
        ocr_lines, REMARKS_LABEL_ALIASES, validator=lambda v: len(v) >= 1,
        same_line_conf=0.75, next_line_conf=0.55,
    )
    return value, conf


def parse_date_to_iso(date_str: str) -> str:
    """Normalizes substring matching a date format into ISO YYYY-MM-DD."""
    for pattern, order in DATE_PATTERNS:
        match = re.search(pattern, date_str, re.IGNORECASE)
        if match:
            if order == "YMD":
                year, month, day = match.group(1), match.group(2), match.group(3)
            elif order == "DMY":
                day, month, year = match.group(1), match.group(2), match.group(3)
            elif order == "DMnameY":
                day, month_name, year = match.group(1), match.group(2), match.group(3)
                month_num = MONTH_MAP.get(month_name.lower()[:3])
                if not month_num:
                    continue
                month = str(month_num)
            elif order == "MnameDY":
                month_name, day, year = match.group(1), match.group(2), match.group(3)
                month_num = MONTH_MAP.get(month_name.lower()[:3])
                if not month_num:
                    continue
                month = str(month_num)
            else:
                continue

            try:
                d, m, y = int(day), int(month), int(year)
                if 1 <= d <= 31 and 1 <= m <= 12 and 1000 <= y <= 9999:
                    return f"{y:04d}-{m:02d}-{d:02d}"
            except ValueError:
                pass
    return None


def extract_date(ocr_lines: list) -> tuple:
    """Finds a date, prioritizing lines with a payment-timestamp label (see TIMESTAMP_PRIORITY_LABELS).
    Lines that look like chat/notification/gallery UI (see NEGATIVE_TIMESTAMP_CONTEXT) are
    never used, even as a last resort - those are never the receipt's own timestamp."""
    candidates = [l for l in ocr_lines if not any(kw in l.text.lower() for kw in NEGATIVE_TIMESTAMP_CONTEXT)]
    for tier in TIMESTAMP_PRIORITY_LABELS:
        for line in candidates:
            low = line.text.lower()
            if any(lbl in low for lbl in tier):
                res = parse_date_to_iso(line.text)
                if res:
                    return res, 0.85
    for line in candidates:
        res = parse_date_to_iso(line.text)
        if res:
            logger.debug(f"Date resolved via unlabeled fallback scan: '{res}'")
            return res, 0.55
    return None, 0.0


def _parse_time_match(match) -> str:
    hour, minute, ampm = int(match.group(1)), int(match.group(2)), match.group(3)
    if not (0 <= minute <= 59):
        return None
    if ampm:
        ampm = ampm.replace(".", "").lower()
        if not (1 <= hour <= 12):
            return None
        if ampm == "pm" and hour != 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
    elif not (0 <= hour <= 23):
        return None
    return f"{hour:02d}:{minute:02d}"


def extract_time(ocr_lines: list) -> tuple:
    """
    Finds the payment timestamp, never the device status-bar clock or a chat/notification/
    gallery timestamp (see NEGATIVE_TIMESTAMP_CONTEXT). Status-bar lines are already
    excluded from ocr_lines by filter_relevant_lines() before this is called.
    Priority: Payment Completed > Paid On > Transaction Time > Receipt (see spec).
    """
    candidates = [l for l in ocr_lines if not any(kw in l.text.lower() for kw in NEGATIVE_TIMESTAMP_CONTEXT)]

    for tier in TIMESTAMP_PRIORITY_LABELS:
        for idx, line in enumerate(candidates):
            low = line.text.lower()
            if not any(lbl in low for lbl in tier):
                continue
            m = TIME_RE.search(line.text)
            if m:
                val = _parse_time_match(m)
                if val:
                    return val, 0.9
            if idx + 1 < len(candidates):
                m2 = TIME_RE.search(candidates[idx + 1].text)
                if m2:
                    val = _parse_time_match(m2)
                    if val:
                        return val, 0.75

    for line in candidates:
        m = TIME_RE.search(line.text)
        if m:
            val = _parse_time_match(m)
            if val:
                logger.debug(f"Time resolved via unlabeled fallback scan: '{val}'")
                return val, 0.4
    return None, 0.0


# An app's own "<X> Transaction ID" label is unambiguous identity evidence - it can only
# ever appear on that app's own receipt. Checked BEFORE the generic brand-keyword scan in
# extract_app, since a bare brand name/logo elsewhere on the page can legitimately just be
# naming a *counterparty's* linked app (e.g. a Google Pay receipt's own transaction-detail
# screen shows both "To: ... PhonePe - name@ibl" AND "From: ... Google Pay - name@oksbi" -
# only the latter identifies whose receipt this actually is).
_APP_STRONG_ID_LABEL_TO_APP = {
    "phonepe transaction id": "PhonePe",
    "google transaction id": "Google Pay",
}


def extract_app(ocr_lines: list) -> tuple:
    """Identifies the UPI app brand. An app-specific Transaction ID label wins first (see
    _APP_STRONG_ID_LABEL_TO_APP); falling back to a generic brand-keyword scan otherwise.
    Never fabricated - Unknown if no known brand keyword is present, so new/unlisted apps
    just need a keyword (and, ideally, a Transaction ID label mapping) added above."""
    for line in ocr_lines:
        low = line.text.lower()
        for label, app_name in _APP_STRONG_ID_LABEL_TO_APP.items():
            if label in low:
                return app_name, 0.9
    for line in ocr_lines:
        line_lower = line.text.lower()
        for app_name, keywords in APP_BRANDS.items():
            if any(kw in line_lower for kw in keywords):
                return app_name, 0.8
    return None, 0.0


def parse_sender_from_filename(filename: str) -> str:
    """Extracts the telegram sender name out of the standard filename format."""
    base = os.path.basename(filename)
    name_without_ext, _ = os.path.splitext(base)
    parts = name_without_ext.split("_")
    if len(parts) >= 5:
        return "_".join(parts[4:])
    return "unknown"


def _finalize(label: str, value, confidence: float, filename: str) -> str:
    """Applies the confidence gate: below MIN_CONFIDENCE (or no value at all) -> Unknown,
    with a warning logged so low-confidence extractions are auditable, never silently guessed."""
    if value is None or confidence < MIN_CONFIDENCE:
        if value is not None:
            logger.warning(
                f"'{filename}': low-confidence {label} ('{value}', conf={confidence:.2f}) discarded -> {UNKNOWN}"
            )
        else:
            logger.debug(f"'{filename}': {label} not found in OCR text -> {UNKNOWN}")
        return UNKNOWN
    return value


def detect_multiple_receipts(ocr_lines: list) -> bool:
    """
    Heuristic-only detection (no image segmentation - that would need an architecture
    change) for a screenshot that appears to contain more than one payment receipt
    stacked together (e.g. a gallery collage or two screenshots merged). A genuine single
    receipt shows a status phrase or an ID label exactly once; seeing either twice is a
    strong signal of two receipts. Per spec, when this fires we do NOT attempt to merge
    or split fields between receipts (too error-prone without real segmentation) - the
    row is simply flagged (see "multiple_receipts_detected" in process_image) so an
    accountant reviews it rather than trusting a possibly cross-wired single row.
    """
    status_hits = sum(1 for line in ocr_lines if MULTI_RECEIPT_STATUS_RE.search(line.text))
    txnid_hits = sum(1 for line in ocr_lines if MULTI_RECEIPT_TXNID_LABEL_RE.search(line.text))
    utr_hits = sum(1 for line in ocr_lines if MULTI_RECEIPT_UTR_LABEL_RE.search(line.text))
    return status_hits >= 2 or txnid_hits >= 2 or utr_hits >= 2


# Fields that are always a direct (whitespace/punctuation-trimmed) substring of the OCR
# text with no semantic transformation - safe to verify literally. Date/Time/App/Currency
# are intentionally normalized (ISO date, 24h time, canonical brand/symbol) so they are
# NOT literal substrings of the OCR text by design and are excluded from this check.
# UTR is excluded too since it may have gone through the narrow, already-logged digit
# correction in extract_reference_ids.
_VERBATIM_FIELDS = ("Name", "UPIID", "BankName", "SenderBank", "Status", "PaymentMethod", "Remarks", "TxnID", "ReferenceNumber")
# UTR is checked separately (see _verify_traceable) - it may have gone through the narrow,
# already-logged OCR digit-confusion correction in extract_reference_ids (O/o->0, I->1,
# l->1, S->5, B->8, G->6), so its raw value can legitimately differ from the literal OCR
# text by exactly those substitutions; nothing else may differ.
_DIGIT_CORRECTED_FIELDS = ("UTR",)


def _is_text_traceable(val: str, ocr_lines: list, allow_digit_correction: bool = False) -> bool:
    """
    Shared literal-substring traceability primitive underlying _verify_traceable (rules'
    final safety net) and the LLM fallback's field-level guard (see watch_ocr.py's Ollama
    integration / llm_extract.py) - the same value can never be "safe" in one path and
    "unsafe" in the other, since both call exactly this.

    Two blob representations are checked: lines joined by "\\n", and lines joined by a
    single space (so a value legitimately reconstructed across two OCR lines - a
    word-wrapped merchant heading like "Hyderabad Metro QR" + "Tickets", see
    _extract_paytm_for_receiver - still verifies correctly; it was built by joining
    consecutive OCR lines with spaces in the first place). A truly hallucinated value
    would still be absent from both, so this doesn't weaken the guard.

    `allow_digit_correction=True` (UTR only) additionally checks both blobs with
    OCR_DIGIT_CONFUSION_MAP applied - the identical narrow substitution
    _try_ocr_digit_correction already performed and logged - so a legitimately-corrected
    UTR ("302012345678" from raw OCR "3O2Ol2345678") still verifies, without weakening the
    guard for any other field (none of which are ever digit-corrected).
    """
    if not val or val == UNKNOWN:
        return False
    val_low = val.lower()
    blob_lines = "\n".join(l.text.lower() for l in ocr_lines)
    blob_flat = re.sub(r"\s+", " ", " ".join(l.text.lower() for l in ocr_lines))
    if val_low in blob_lines or val_low in blob_flat:
        return True
    if allow_digit_correction:
        blob_lines_corrected = "\n".join(l.text for l in ocr_lines).translate(OCR_DIGIT_CONFUSION_MAP).lower()
        blob_flat_corrected = re.sub(r"\s+", " ", " ".join(l.text for l in ocr_lines)).translate(OCR_DIGIT_CONFUSION_MAP).lower()
        if val_low in blob_lines_corrected or val_low in blob_flat_corrected:
            return True
    return False


def _verify_traceable(fields: dict, ocr_lines: list, filename: str, source: str = "rules") -> dict:
    """
    Final safety net: every finalized field must be traceable to literal OCR text (see
    _is_text_traceable). Any field that fails is discarded to Unknown.

    `source` is "rules" (default) or "llm" - purely for the log message. A rules-pipeline
    extractor failing this check should never normally happen (every extractor already
    only slices real OCR substrings); an LLM candidate failing it is the routine, expected
    case this whole guard exists for (see llm_extract.py) - both call this SAME function so
    the two paths can never diverge on what counts as "traceable", only on how the failure
    is described in the log.
    """
    for key in _VERBATIM_FIELDS + _DIGIT_CORRECTED_FIELDS:
        val = fields.get(key)
        if not val or val == UNKNOWN:
            continue
        if not _is_text_traceable(val, ocr_lines, allow_digit_correction=key in _DIGIT_CORRECTED_FIELDS):
            if source == "llm":
                logger.warning(
                    f"'{filename}': LLM-sourced field {key} value '{val}' could not be verified "
                    f"against raw OCR text - discarding to {UNKNOWN}."
                )
            else:
                logger.error(
                    f"'{filename}': field {key} value '{val}' could not be verified against raw OCR text "
                    f"- discarding to {UNKNOWN} as a safety measure (this should not normally happen)."
                )
            fields[key] = UNKNOWN
    return fields


# =====================================================================
# LOCAL LLM FALLBACK (Ollama) - see llm_extract.py for the client/schema/prompt.
# Rules always run first and always win; this is an additive, opt-in fallback for the
# fields rules left Unknown, never a replacement for the rules pipeline. See README's
# Ollama section for setup/toggle instructions.
# =====================================================================

# A row carrying any of these means a value WAS found but only via a shakier heuristic
# tier (or was found and then rejected) - worth a second, independent read even when every
# CSV field technically has a non-Unknown value already.
LLM_TRIGGER_SUSPICION_FLAGS = {
    "amount_untraceable", "receiver_weak_trigger", "receiver_ambiguous", "promo_filter_bypassed",
    "receiver_next_line_fallback",
}

# Process-lifetime "log once" bookkeeping for persistent environment problems (Ollama not
# installed/not running/model not pulled) - these would otherwise repeat on every single
# image for as long as the condition lasts. Timeouts and schema-invalid responses are
# genuinely per-image and are logged every time they occur (see _run_llm_fallback).
_LLM_UNREACHABLE_WARNED = set()
_LLM_STATS = {"images_seen": 0, "images_triggered": 0}
_LLM_FIELD_STATS = {"candidates": 0, "rejected": 0}


@atexit.register
def _log_llm_stats_on_exit():
    if _LLM_STATS["images_seen"] == 0:
        return
    trigger_rate = _LLM_STATS["images_triggered"] / _LLM_STATS["images_seen"]
    rejection_rate = (
        _LLM_FIELD_STATS["rejected"] / _LLM_FIELD_STATS["candidates"] if _LLM_FIELD_STATS["candidates"] else 0.0
    )
    logger.info(
        f"Ollama LLM fallback summary: triggered on {_LLM_STATS['images_triggered']}/{_LLM_STATS['images_seen']} "
        f"image(s) ({trigger_rate:.0%}), field-candidate rejection rate {rejection_rate:.0%} "
        f"({_LLM_FIELD_STATS['rejected']}/{_LLM_FIELD_STATS['candidates']})."
    )


def _should_try_llm_fallback(fields: dict, amount_val, suspicion_flags: set) -> bool:
    """
    Trigger condition (Part 5.2): a required field is still Unknown after the rules
    pipeline (including the upscale retry) has run, OR the row carries a suspicion flag
    naming a shakier-than-usual heuristic tier. Deliberately narrow - the LLM path costs
    real seconds on a modest office PC (see Part 6) and must never run on every image.
    """
    required_unknown = (
        amount_val is None
        or fields.get("Name") == UNKNOWN
        or fields.get("Date") == UNKNOWN
        or (fields.get("TxnID") == UNKNOWN and fields.get("UTR") == UNKNOWN and fields.get("ReferenceNumber") == UNKNOWN)
    )
    return required_unknown or bool(LLM_TRIGGER_SUSPICION_FLAGS & suspicion_flags)


# Per-field shape validators applied to an LLM candidate on top of traceability - the same
# bar the matching rules extractor already holds its own candidates to (see extract_upi_id/
# extract_receiver_name/_is_plausible_reference_id/extract_bank_name). Traceability alone
# only proves a value's TEXT came from this receipt, not that it's the RIGHT KIND of value
# for the field it's being placed in (e.g. a garbled OCR fragment can be a verbatim
# substring and still be nonsense as a UPI ID).
_LLM_FIELD_SHAPE_VALIDATORS = {
    "Name": lambda v: not (
        _looks_like_id_not_name(v) or _looks_like_app_or_bank(v) or _looks_like_amount(v)
        or _looks_like_datetime(v) or _looks_like_other_field_label(v) or _looks_like_ui_chrome_label(v)
    ),
    "UPIID": _is_valid_upi_id,
    "TxnID": _is_plausible_reference_id,
    "UTR": _is_plausible_reference_id,
    "BankName": lambda v: len(v) >= 2 and not _looks_like_masked_account(v) and v.strip().lower() != "bank name",
    "Status": lambda v: len(v) >= 2,
}

# A field can be eligible for LLM override even when non-Unknown, if the rules pipeline
# itself already flagged that SPECIFIC field's value as resolved via a shakier heuristic
# tier (Part 5.4's "or invalid", not just "Unknown"). Deliberately per-field, not a blanket
# "any suspicion flag reopens every field" rule - a shaky Name shouldn't make an
# already-solid Amount eligible for replacement. Amount/UTR's own suspicion flags
# (amount_untraceable, promo_filter_bypassed) already imply amount_val is None by the time
# they reach here (see parse_transaction_fields' _amount_flags gating), so they need no
# entry here - Amount's existing "amount_val is None" check already covers them.
_FIELD_SUSPICION_FLAGS = {
    "Name": {"receiver_weak_trigger", "receiver_ambiguous", "receiver_next_line_fallback"},
}


def _field_eligible_for_llm_override(key: str, fields: dict, suspicion_flags: set) -> bool:
    if fields.get(key) == UNKNOWN:
        return True
    return bool(_FIELD_SUSPICION_FLAGS.get(key, set()) & suspicion_flags)


def _merge_llm_fields(fields: dict, amount_val, ocr_lines: list, llm_fields: dict, filename: str, suspicion_flags: set = frozenset()) -> tuple:
    """
    Fills CSV fields the rules pipeline left Unknown (Amount: None) - or flagged as
    resolved via a shakier heuristic tier for that SPECIFIC field, see
    _field_eligible_for_llm_override - with LLM-extracted values (Part 5.4: "fill only
    fields the rules left Unknown or invalid"). A field the rules resolved confidently is
    never replaced. Every candidate must pass BOTH the rules-side shape validator for that
    field AND the exact same traceability guard (_verify_traceable/_is_amount_traceable)
    the rules pipeline itself is held to - no separate, weaker bar for LLM output (Part 4.5).

    Returns (fields, amount_val, resolved_keys, rejected) - rejected maps each
    considered-but-discarded field name to the raw candidate that failed, for the audit
    trail and the rejection-rate metric (Part 4.6).
    """
    resolved = set()
    rejected = {}

    direction = (llm_fields.get("direction") or "").strip().lower()
    if direction == "incoming":
        counterparty_name = llm_fields.get("payer_name")
        counterparty_upi = llm_fields.get("payer_upi_id")
    else:
        # Outgoing, or direction genuinely unclear - CSV Name/UPIID's existing rules-side
        # semantics (extract_receiver_name/extract_upi_id) are payee-first by default too.
        counterparty_name = llm_fields.get("payee_name")
        counterparty_upi = llm_fields.get("payee_upi_id")

    field_candidates = {
        "Name": counterparty_name,
        "UPIID": counterparty_upi,
        "TxnID": llm_fields.get("transaction_id"),
        "UTR": llm_fields.get("utr"),
        "BankName": llm_fields.get("bank_name"),
        "Status": llm_fields.get("status"),
    }
    verify_input = {}
    for key, val in field_candidates.items():
        if not val or not _field_eligible_for_llm_override(key, fields, suspicion_flags):
            continue
        val = val.strip()
        if not val:
            continue
        if not _LLM_FIELD_SHAPE_VALIDATORS[key](val):
            rejected[key] = val
            continue
        verify_input[key] = val
    if verify_input:
        checked = _verify_traceable(dict(verify_input), ocr_lines, filename, source="llm")
        for key, original_val in verify_input.items():
            if checked[key] != UNKNOWN:
                fields[key] = checked[key]
                resolved.add(key)
            else:
                rejected[key] = original_val

    # Date/Time: the rules pipeline stores these NORMALIZED (ISO date, 24h time - see
    # _VERBATIM_FIELDS' docstring on why they're excluded from the check above), but the
    # LLM was instructed to copy them verbatim (Part 3.2 of the prompt) - verify the RAW
    # copied string against the OCR text first with the exact same literal-substring check,
    # THEN normalize with the same parsing the rules extractors use (parse_date_to_iso/
    # TIME_RE+_parse_time_match), so a value that only "passes" by accident of normalization
    # can never sneak through.
    if fields.get("Date") == UNKNOWN and llm_fields.get("date"):
        raw_date = llm_fields["date"].strip()
        if raw_date and _is_text_traceable(raw_date, ocr_lines):
            iso_date = parse_date_to_iso(raw_date)
            if iso_date:
                fields["Date"] = iso_date
                resolved.add("Date")
            else:
                rejected["Date"] = raw_date
        elif raw_date:
            rejected["Date"] = raw_date

    if fields.get("Time") == UNKNOWN and llm_fields.get("time"):
        raw_time = llm_fields["time"].strip()
        if raw_time and _is_text_traceable(raw_time, ocr_lines):
            m = TIME_RE.search(raw_time)
            parsed_time = _parse_time_match(m) if m else None
            if parsed_time:
                fields["Time"] = parsed_time
                resolved.add("Time")
            else:
                rejected["Time"] = raw_time
        elif raw_time:
            rejected["Time"] = raw_time

    # Amount: numeric, so the narrower/stricter whole-token guard applies (_is_amount_traceable
    # - see its docstring on why "matches a real, complete token" is a stricter bar than the
    # generic text substring check above; a wrong NUMBER is the single most dangerous failure
    # mode in an accounting system).
    if amount_val is None and llm_fields.get("amount"):
        raw_amount = llm_fields["amount"].strip()
        cleaned = re.sub(r"[^\d.]", "", raw_amount)
        candidate_amount = None
        if cleaned:
            try:
                candidate_amount = float(cleaned)
            except ValueError:
                candidate_amount = None
        if candidate_amount is not None and _is_amount_traceable(candidate_amount, ocr_lines):
            amount_val = candidate_amount
            resolved.add("Amount")
            if fields.get("Currency") == UNKNOWN and llm_fields.get("currency"):
                fields["Currency"] = llm_fields["currency"].strip()
        elif raw_amount:
            rejected["Amount"] = raw_amount

    return fields, amount_val, resolved, rejected


def _save_llm_audit(stem: str, audit: dict):
    """Writes the raw LLM response + merge/rejection outcome to llm_output/<stem>.json for
    auditing (Part 5.7), alongside ocr_text/ - regardless of whether anything was usable."""
    path = os.path.join(LLM_OUTPUT_DIR, f"{stem}.json")
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(audit, f, indent=2, ensure_ascii=False, default=str)
    except Exception as e:
        logger.warning(f"Could not write LLM audit file '{path}': {e}")


def _run_llm_fallback(ocr_lines: list, fields: dict, amount_val, settings, filename: str, stem: str, suspicion_flags: set = frozenset()) -> tuple:
    """
    Calls the local Ollama model (llm_extract.py), applies the traceability guard and
    per-field shape validators to every candidate, merges only into fields the rules left
    Unknown, and writes an audit record regardless of outcome. Never raises - any failure
    (unreachable, timeout, schema-invalid, model missing) degrades to the rules result
    unchanged (Part 5's "must never break the pipeline").

    Returns (fields, amount_val, resolved_keys, extra_flags).
    """
    ocr_text = "\n".join(l.text for l in ocr_lines)
    result = llm_extract.extract_fields_via_llm(ocr_text, settings)
    extra_flags = set()

    audit = {
        "source_file": filename, "model": settings.model, "error": result.error,
        "latency_seconds": round(result.latency_seconds, 3), "raw_response": result.raw_response,
        "parsed_fields": result.fields, "merged_fields": {}, "rejected_fields": {},
    }
    logger.debug(f"'{filename}': Ollama LLM fallback latency={result.latency_seconds:.2f}s error={result.error}")

    if result.error is not None:
        if result.error in ("unreachable", "library_missing", "model_not_found"):
            if result.error not in _LLM_UNREACHABLE_WARNED:
                _LLM_UNREACHABLE_WARNED.add(result.error)
                logger.warning(
                    f"Ollama LLM fallback unavailable ({result.error}) - continuing rules-only for this "
                    f"and subsequent images until it recovers (this is logged once per run, not per image)."
                )
        elif result.error == "timeout":
            logger.warning(f"'{filename}': Ollama LLM fallback timed out after {settings.timeout_seconds}s - keeping rules result.")
            extra_flags.add("llm_timeout")
        elif result.error == "invalid_schema":
            logger.warning(f"'{filename}': Ollama LLM fallback returned schema-invalid output after retry - keeping rules result.")
            extra_flags.add("llm_invalid_response")
        else:
            logger.warning(f"'{filename}': Ollama LLM fallback failed ({result.error}) - keeping rules result.")
        _save_llm_audit(stem, audit)
        return fields, amount_val, set(), extra_flags

    fields, amount_val, resolved, rejected = _merge_llm_fields(fields, amount_val, ocr_lines, result.fields, filename, suspicion_flags)
    audit["merged_fields"] = {k: (amount_val if k == "Amount" else fields.get(k)) for k in resolved}
    audit["rejected_fields"] = rejected
    _save_llm_audit(stem, audit)

    _LLM_FIELD_STATS["candidates"] += len(resolved) + len(rejected)
    _LLM_FIELD_STATS["rejected"] += len(rejected)

    for key in resolved:
        extra_flags.add(f"{key.lower()}_resolved_by_llm")
    return fields, amount_val, resolved, extra_flags


def parse_transaction_fields(ocr_lines: list, filename: str) -> dict:
    """
    Runs every field extractor over the OCR text (already produced by a single OCR pass)
    and returns a dict of finalized values - real values where confidently found, "Unknown"
    everywhere else. This is the single place field-level confidence gating happens.
    """
    relevant = filter_relevant_lines(ocr_lines)

    # App is detected first (over the full unfiltered lines - brand keywords may appear in
    # header/logo text) so app-specific label rules can be tried before generic fallback
    # rules everywhere that ordering matters (currently Transaction ID - see
    # APP_TRANSACTION_ID_ALIASES / extract_reference_ids).
    app_val, app_conf = extract_app(ocr_lines)
    app_name_for_rules = app_val if app_val and app_conf >= MIN_CONFIDENCE else None

    ids, id_consumed_idx, maximal_token_flags = extract_reference_ids(relevant, filename, app_name=app_name_for_rules)
    # Reference-ID lines are excluded from amount scanning so a long Transaction ID/UTR/
    # Reference Number digit run can never be misread as the payment amount.
    amount_val, amount_conf, currency_raw, amount_flags = extract_amount(relevant, exclude_idx=id_consumed_idx, all_ocr_lines=ocr_lines)
    logger.debug(f"'{filename}': extract_amount() returned amount_val={amount_val} conf={amount_conf:.2f} currency={currency_raw} flags={amount_flags}")
    if amount_val is not None and amount_conf < MIN_CONFIDENCE:
        # Report currency and value as two distinct facts, not one blended "Unknown
        # Unknown" - it's always the AMOUNT that's being discarded here (the currency
        # symbol, if any was even seen, is meaningless without a value to attach it to).
        logger.warning(f"'{filename}': low-confidence Amount value ({amount_val}, conf={amount_conf:.2f}) discarded -> {UNKNOWN}")
        amount_val, currency_raw = None, None
    logger.debug(f"'{filename}': final amount_val after confidence gate = {amount_val}")
    receiver_val, receiver_conf, receiver_flags = extract_receiver_name(relevant, app_name=app_name_for_rules)
    if receiver_val:
        # Part 4 maximal-token guard, applied here too (not just reference IDs) - a
        # truncated name is a less common failure mode today, but this is the same
        # generalisable "extend then re-validate" defense-in-depth the brief asks for,
        # reusing extract_receiver_name's own plausibility bar (_LLM_FIELD_SHAPE_VALIDATORS'
        # "Name" entry, shared with the LLM fallback's candidate check for the same field).
        receiver_val = _apply_maximal_token_guard(
            receiver_val, relevant, "name", _LLM_FIELD_SHAPE_VALIDATORS["Name"], maximal_token_flags
        )
        if receiver_val is None:
            receiver_conf = 0.0
    upi_id_val, upi_conf = extract_upi_id(relevant)
    if upi_id_val:
        upi_id_val = _apply_maximal_token_guard(
            upi_id_val, relevant, "upi_id", _LLM_FIELD_SHAPE_VALIDATORS["UPIID"], maximal_token_flags
        )
        if upi_id_val is None:
            upi_conf = 0.0
    # Exclude lines already claimed by UTR/TxnID/Reference Number so a line like
    # "Bank Reference Number 987654321098" can't be misread as a bank *name*.
    bank_val, bank_conf = extract_bank_name(relevant, exclude_idx=id_consumed_idx)
    if bank_val:
        bank_val = _apply_maximal_token_guard(
            bank_val, relevant, "name", _LLM_FIELD_SHAPE_VALIDATORS["BankName"], maximal_token_flags
        )
        if bank_val is None:
            bank_conf = 0.0
    sender_bank_val, sender_bank_conf = extract_sender_bank(relevant, exclude_idx=id_consumed_idx)
    date_val, date_conf = extract_date(relevant)
    time_val, time_conf = extract_time(relevant)
    status_val, status_conf = extract_status(relevant)
    method_val, method_conf = extract_payment_method(relevant)
    remarks_val, remarks_conf = extract_remarks(relevant)
    # Direction-Aware Sender/Receiver Resolution task, Part 1: determined from the
    # receipt's own label vocabulary alone (never from App - see detect_direction), and
    # consulted by resolve_transaction_parties() below (Part 2) to assign Sender/Receiver
    # from the direction-appropriate anchor instead of a fixed trigger order.
    direction_val, direction_flags = detect_direction(relevant, amount_val)

    fields = {
        "Date": _finalize("Date", date_val, date_conf, filename),
        "Time": _finalize("Time", time_val, time_conf, filename),
        "App": _finalize("App", app_val, app_conf, filename),
        "Name": _finalize("Receiver Name", receiver_val, receiver_conf, filename),
        "UPIID": _finalize("UPI ID", upi_id_val, upi_conf, filename),
        "Currency": currency_raw if amount_val is not None else UNKNOWN,
        "TxnID": _finalize("Transaction ID", *ids["transaction_id"], filename),
        "UTR": _finalize("UTR", *ids["utr"], filename),
        "ReferenceNumber": _finalize("Reference Number", *ids["reference_number"], filename),
        "BankName": _finalize("Bank Name", bank_val, bank_conf, filename),
        "SenderBank": _finalize("Sender Bank", sender_bank_val, sender_bank_conf, filename),
        "Status": _finalize("Status", status_val, status_conf, filename),
        "PaymentMethod": _finalize("Payment Method", method_val, method_conf, filename),
        "Remarks": _finalize("Remarks", remarks_val, remarks_conf, filename),
        "Direction": direction_val,
    }

    # TxnIDType stays for backward compatibility with the old single-reference column,
    # now reporting which of the (strictly independent) reference fields was found.
    if fields["TxnID"] != UNKNOWN:
        fields["TxnIDType"] = "TransactionID"
    elif fields["UTR"] != UNKNOWN:
        fields["TxnIDType"] = "UTR"
    elif fields["ReferenceNumber"] != UNKNOWN:
        fields["TxnIDType"] = "ReferenceNumber"
    else:
        fields["TxnIDType"] = UNKNOWN

    # Cross-validation validation to prevent Amount and Reference ID swapping
    if amount_val is not None:
        amt_str = str(amount_val)
        # 1. Never place Transaction ID / UTR / ReferenceNumber into Amount
        if (fields["TxnID"] != UNKNOWN and amt_str == fields["TxnID"]) or \
           (fields["UTR"] != UNKNOWN and amt_str == fields["UTR"]) or \
           (fields["ReferenceNumber"] != UNKNOWN and amt_str == fields["ReferenceNumber"]):
            logger.warning(f"'{filename}': Cross-validation failed - Amount '{amount_val}' matches a reference ID. Discarding Amount.")
            amount_val = None
            fields["Currency"] = UNKNOWN
        # Also, check if amount looks like a long ID (>= 8 digits)
        elif len(amt_str.split('.')[0]) >= 8:
            logger.warning(f"'{filename}': Parsed amount '{amount_val}' is too long and looks like a reference ID. Discarding Amount.")
            amount_val = None
            fields["Currency"] = UNKNOWN

    # 2. Never place Amount into Transaction ID or UTR
    for ref_key in ["TxnID", "UTR", "ReferenceNumber"]:
        val = fields[ref_key]
        if val != UNKNOWN:
            if amount_val is not None and (val == str(amount_val) or val == f"{amount_val:.2f}" or val.replace(".00", "") == str(int(amount_val) if amount_val.is_integer() else amount_val)):
                logger.warning(f"'{filename}': Cross-validation failed - {ref_key} '{val}' matches Amount. Discarding {ref_key}.")
                fields[ref_key] = UNKNOWN
            # If a reference ID is a short simple number (<= 4 digits), it looks like a simple amount.
            elif val.isdigit() and len(val) < 6:
                logger.warning(f"'{filename}': Cross-validation failed - {ref_key} '{val}' is too short/simple and looks like an amount. Discarding {ref_key}.")
                fields[ref_key] = UNKNOWN

    fields = _verify_traceable(fields, ocr_lines, filename)

    fields["_amount_val"] = amount_val  # kept out of the public dict's finalized fields (numeric, not text)
    # Flags describing a heuristic that produced a value which was then discarded would
    # normally be misleading - EXCEPT "amount_untraceable", which specifically means "we
    # found and rejected a candidate", and must survive precisely when amount_val is None
    # so the CSV Flags column can show why Amount came back Unknown.
    fields["_amount_flags"] = amount_flags if (amount_val is not None or "amount_untraceable" in amount_flags) else set()
    # Same reasoning as amount_flags: a flag describing how the receiver was chosen is only
    # meaningful when the value it describes actually survived (including _verify_traceable
    # above, which runs before this point).
    fields["_receiver_flags"] = receiver_flags if fields["Name"] != UNKNOWN else set()
    # Part 4 (Reference ID Truncation task): "value_extended_to_full_token"/
    # "value_truncated_rejected" from the maximal-token guard, covering every field it was
    # applied to (TxnID/UTR/ReferenceNumber/UPIID/Name/BankName) - always kept, unlike the
    # amount/receiver flags above, since this flag documents an event ("a truncation was
    # detected and handled") that's meaningful regardless of which specific field it
    # happened to, not a description of how one particular surviving value was chosen.
    fields["_maximal_token_flags"] = maximal_token_flags
    # Direction-Aware Sender/Receiver Resolution task: "direction_ambiguous" when both an
    # incoming and outgoing marker were found on the same receipt (see detect_direction).
    fields["_direction_flags"] = direction_flags
    # Part 4: the accepted amount's own OCR recognition score (not this parser's heuristic
    # confidence) - used only to decide whether the escalation retry is worth attempting
    # for a value that WAS found but read with low confidence by PaddleOCR itself.
    fields["_amount_source_score"] = _amount_source_line_score(amount_val, ocr_lines)
    return fields


# Confidence-based fallback signals for is_payment() - phrases that, taken two-or-more
# together, are strong enough evidence of a genuine payment receipt even when the primary
# amount+reference rule doesn't fire (e.g. an app-specific ID label OCR didn't recognize).
# This must never require every field to be present - see Bug 2/3/4/9: only reject as
# NOT_PAYMENT when there's genuinely little/no evidence at all, not because one field (an
# app-specific ID label, a particular status phrase, ...) happened to be missing.
STRONG_PAYMENT_SIGNAL_KEYWORDS = [
    "payment successful", "transaction successful", "payment completed", "transaction completed",
    "completed", "paid via", "paid securely on", "paid to", "sent to", "received from",
    "debited from", "credited to", "upi transaction id", "phonepe transaction id",
    "google transaction id", "upi txn id", "upi ref no", "transaction id", "order id",
]


def is_payment(fields: dict, amount_val, ocr_lines: list = None) -> bool:
    """
    Final payment/not-payment classification for a screenshot.

    Primary rule: a verified amount AND at least one verifiable payment reference
    (Transaction ID, UTR, or Reference Number - any single one, since which of the three is
    present is entirely app-dependent). This is the highest-confidence path and is tried
    first.

    Fallback rule (only reached if the primary rule doesn't fire, and only when `ocr_lines`
    is supplied): count up amount / reference / status / STRONG_PAYMENT_SIGNAL_KEYWORDS
    matches as independent signals: at least TWO strong indicators together are still
    accepted as a payment. This is deliberately more lenient than the primary rule since
    real receipts (Navi, Google Pay, PhonePe incoming, ...) vary in exactly which single
    field they show - a screenshot must never be rejected just because one particular field
    (e.g. one specific ID label) wasn't recognized, only when there's genuinely little
    evidence of a payment at all.
    """
    has_reference = fields["TxnID"] != UNKNOWN or fields["UTR"] != UNKNOWN or fields["ReferenceNumber"] != UNKNOWN
    if amount_val is not None and has_reference:
        return True
    if not ocr_lines:
        return False

    signal_count = int(amount_val is not None) + int(has_reference) + int(fields.get("Status") != UNKNOWN)
    blob = " ".join(l.text.lower() for l in ocr_lines)
    signal_count += sum(1 for kw in STRONG_PAYMENT_SIGNAL_KEYWORDS if kw in blob)
    return signal_count >= 2

# ---------------------------------------------------------------------
# STATE AND RUNTIME DEDUPLICATION
# ---------------------------------------------------------------------

def load_processed_images() -> set:
    """Loads processed image files record to prevent reprocessing."""
    if os.path.exists(PROCESSED_JSON):
        try:
            with open(PROCESSED_JSON, "r", encoding="utf-8") as f:
                return set(json.load(f))
        except Exception as e:
            logger.error(f"'{PROCESSED_JSON}' is unreadable ({e}). Backing it up and starting a fresh one.")
            try:
                backup_path = PROCESSED_JSON + ".corrupt.bak"
                if os.path.exists(backup_path):
                    os.remove(backup_path)
                shutil.move(PROCESSED_JSON, backup_path)
            except Exception as move_err:
                logger.error(f"Could not back up corrupt '{PROCESSED_JSON}': {move_err}")
    return set()


def save_processed_image(filename: str):
    """Saves processed image filename to processed.json."""
    processed = load_processed_images()
    processed.add(filename)
    try:
        with open(PROCESSED_JSON, "w", encoding="utf-8") as f:
            json.dump(list(processed), f, indent=4)
    except Exception as e:
        logger.error(f"Error saving processed.json: {e}")


def compute_image_hash(filepath: str) -> str:
    """
    Level 1 duplicate detection: SHA-256 hex digest of the raw image file bytes, computed
    BEFORE OCR/parsing/the LLM fallback ever run - a byte-identical re-upload or copy is
    caught here regardless of what filename it arrives under. Read in chunks so this stays
    cheap on memory even for a large image.
    """
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_processed_hashes() -> set:
    """Loads the set of already-processed image SHA-256 hashes - survives a restart (Level
    1 duplicate detection persistence requirement). Mirrors load_processed_images()'s exact
    pattern/error handling."""
    if os.path.exists(PROCESSED_HASHES_JSON):
        try:
            with open(PROCESSED_HASHES_JSON, "r", encoding="utf-8") as f:
                return set(json.load(f))
        except Exception as e:
            logger.error(f"'{PROCESSED_HASHES_JSON}' is unreadable ({e}). Backing it up and starting a fresh one.")
            try:
                backup_path = PROCESSED_HASHES_JSON + ".corrupt.bak"
                if os.path.exists(backup_path):
                    os.remove(backup_path)
                shutil.move(PROCESSED_HASHES_JSON, backup_path)
            except Exception as move_err:
                logger.error(f"Could not back up corrupt '{PROCESSED_HASHES_JSON}': {move_err}")
    return set()


def save_processed_hash(image_hash: str):
    """Persists one more processed image hash to processed_hashes.json. Mirrors
    save_processed_image()'s exact pattern."""
    hashes = load_processed_hashes()
    hashes.add(image_hash)
    try:
        with open(PROCESSED_HASHES_JSON, "w", encoding="utf-8") as f:
            json.dump(list(hashes), f, indent=4)
    except Exception as e:
        logger.error(f"Error saving {PROCESSED_HASHES_JSON}: {e}")


# Bumped from the implicit "1" (Direction/SenderUPIID/CountsAsPayment/SchemaVersion added -
# Direction-Aware Sender/Receiver Resolution task, Part 5). Written into every row so a
# ledger that mixes rows from before and after this change stays unambiguous - see
# regenerate_from_done.py for backfilling SchemaVersion 1 rows to 2 on request.
CSV_SCHEMA_VERSION = 2

CSV_FIELDNAMES = ["S.No", "Date", "Time", "Receiver", "Sender", "Amount", "Transaction ID"]


def _find_duplicate_transaction(row_dict: dict) -> str:
    csv_path_abs = os.path.abspath(CSV_FILE)
    if not os.path.exists(CSV_FILE):
        logger.info(f"Duplicate check: CSV file '{csv_path_abs}' does not exist yet. Bypassing check.")
        return None

    try:
        target_date = str(row_dict.get("Date") or "").strip()
        target_time = str(row_dict.get("Time") or "").strip()
        
        if "Receiver" in row_dict and "Sender" in row_dict:
            target_sender = str(row_dict.get("Sender") or "").strip()
            target_receiver = str(row_dict.get("Receiver") or "").strip()
        else:
            target_sender, target_receiver = resolve_parties_from_row(row_dict)
            
        target_sender = target_sender if target_sender != UNKNOWN else ""
        target_receiver = target_receiver if target_receiver != UNKNOWN else ""
        
        amt_val = row_dict.get("Amount")
        try:
            target_amount = float(str(amt_val).replace(",", "").strip()) if amt_val and amt_val != UNKNOWN else 0.0
        except Exception:
            target_amount = 0.0
            
        if "Transaction ID" in row_dict:
            target_txnid = str(row_dict.get("Transaction ID") or "").strip()
        else:
            target_txnid = resolve_txnid_from_row(row_dict)
            
        target_txnid = target_txnid if target_txnid != UNKNOWN else ""
        
        with open(CSV_FILE, "r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for idx, r in enumerate(reader):
                r_date = str(r.get("Date") or "").strip()
                r_time = str(r.get("Time") or "").strip()
                r_sender = r.get("Sender")
                if r_sender is None:
                    # In legacy, Sender was the uploader, but let's fall back to resolved if needed
                    r_sender = r.get("Sender")
                r_sender = str(r_sender or "").strip()

                r_receiver = r.get("Receiver")
                if r_receiver is None:
                    # Legacy fallback to Name
                    r_receiver = r.get("Name")
                r_receiver = str(r_receiver or "").strip()
                
                r_amt = r.get("Amount") or "0"
                try:
                    r_amount = float(str(r_amt).replace(",", "").strip())
                except ValueError:
                    r_amount = 0.0
                    
                r_txnid = r.get("Transaction ID")
                if r_txnid is None:
                    # Legacy fallback
                    r_txnid = resolve_txnid_from_row(r)
                r_txnid = str(r_txnid or "").strip()
                
                if (target_date == r_date and 
                    target_time == r_time and 
                    target_sender == r_sender and 
                    target_receiver == r_receiver and 
                    abs(target_amount - r_amount) < 0.01 and 
                    target_txnid == r_txnid):
                    reason = f"Duplicate transaction (Date+Time+Sender+Receiver+Amount+TransactionID match row {idx+1})"
                    logger.info(f"Duplicate check result: DUPLICATE - {reason}")
                    return reason
    except Exception as e:
        logger.error(f"Could not check '{csv_path_abs}' for duplicate transactions: {e}", exc_info=True)
    
    logger.info("Duplicate check result: UNIQUE - No duplicates found in CSV.")
    return None


def resolve_parties_from_row(row):
    sender_col = row.get("Sender") or UNKNOWN
    receiver_col = row.get("Receiver") or UNKNOWN
    
    if sender_col != UNKNOWN and receiver_col != UNKNOWN:
        return sender_col, receiver_col
        
    direction = row.get("Direction")
    name = row.get("Name")
    uploader = row.get("Sender") or UNKNOWN
    
    name_clean = name if name and name != UNKNOWN else UNKNOWN
    
    if direction == "In":
        sender_val = name_clean
        receiver_val = uploader
    else:
        sender_val = uploader
        receiver_val = name_clean
        
    return sender_val, receiver_val


def is_row_valid(row_dict: dict) -> bool:
    if "Receiver" in row_dict and "Sender" in row_dict:
        sender_val = row_dict.get("Sender")
        receiver_val = row_dict.get("Receiver")
    else:
        sender_val, receiver_val = resolve_parties_from_row(row_dict)
        
    # 1. Sender correctly identified
    if not sender_val or sender_val == UNKNOWN or sender_val.lower() in ("yes", "no", "true", "false"):
        return False
        
    # 2. Receiver correctly identified
    if not receiver_val or receiver_val == UNKNOWN or receiver_val.lower() in ("yes", "no", "true", "false"):
        return False
        
    # 3. Amount is not empty and is numeric
    amt_str = row_dict.get("Amount")
    if not amt_str or amt_str == UNKNOWN:
        return False
    try:
        float(amt_str)
    except ValueError:
        return False
        
    # 4. Transaction ID is valid and not a boolean value
    if "Transaction ID" in row_dict:
        txn_id = row_dict.get("Transaction ID")
    else:
        txn_id = resolve_txnid_from_row(row_dict)
        
    if not txn_id or txn_id == UNKNOWN or txn_id.lower() in ("yes", "no", "true", "false"):
        return False
    if not _is_plausible_reference_id(txn_id):
        return False
        
    return True


def resolve_txnid_from_row(row):
    app = row.get("App")
    txnid = row.get("TxnID") or UNKNOWN
    utr = row.get("UTR") or UNKNOWN
    ref = row.get("ReferenceNumber") or UNKNOWN
    
    if app == "PhonePe":
        if txnid != UNKNOWN and txnid.upper().startswith("T"):
            return txnid
        return UNKNOWN
    elif app == "Google Pay":
        return txnid if txnid != UNKNOWN else UNKNOWN
    elif app == "Paytm":
        return txnid if txnid != UNKNOWN else UNKNOWN
    else:
        if txnid != UNKNOWN:
            return txnid
        if utr != UNKNOWN:
            return utr
        return ref


def update_excel_file():
    """
    Reads transactions.csv, processes columns to keep only:
    S.No, Date, Time, Sender, Receiver, Amount, Transaction ID.
    Writes/overwrites transactions.xlsx.
    """
    csv_path = CSV_FILE
    excel_path = "transactions.xlsx"
    
    if not os.path.exists(csv_path):
        logger.info(f"update_excel_file: CSV file '{csv_path}' does not exist. Skipping Excel update.")
        return
        
    try:
        rows = []
        with open(csv_path, "r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            valid_idx = 1
            for row in reader:
                if not is_row_valid(row):
                    continue
                
                amt_str = row.get("Amount") or ""
                try:
                    amount_val = int(round(float(amt_str))) if amt_str and amt_str != UNKNOWN else ""
                except ValueError:
                    amount_val = ""
                
                rows.append({
                    "S.No": valid_idx,
                    "Date": row.get("Date") or "",
                    "Time": row.get("Time") or "",
                    "Receiver": row.get("Receiver") or "",
                    "Sender": row.get("Sender") or "",
                    "Amount": amount_val,
                    "Transaction ID": row.get("Transaction ID") or ""
                })
                valid_idx += 1
                
        # Write to Excel using openpyxl
        import openpyxl
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "transactions"
        
        headers = ["S.No", "Date", "Time", "Receiver", "Sender", "Amount", "Transaction ID"]
        ws.append(headers)
        
        for row_data in rows:
            ws.append([
                row_data["S.No"],
                row_data["Date"],
                row_data["Time"],
                row_data["Receiver"],
                row_data["Sender"],
                row_data["Amount"],
                row_data["Transaction ID"]
            ])
            
        wb.save(excel_path)
        logger.info(f"Excel update status: '{excel_path}' successfully updated with {len(rows)} rows.")
        logger.info("Excel file updated. Ready for Power Query refresh.")
        
    except Exception as e:
        logger.error(f"Failed to update Excel file '{excel_path}': {e}", exc_info=True)


def _try_write_row_once(row_dict: dict) -> str:
    """
    Attempts a single write to transactions.csv.
    Returns "written", "duplicate" (see _find_duplicate_transaction), or "locked" (file busy,
    e.g. open in Excel).
    """
    csv_abs_path = os.path.abspath(CSV_FILE)
    logger.info(f"Attempting to write row to CSV. Path: '{csv_abs_path}'")
    logger.info(f"Row data: {json.dumps(row_dict)}")

    try:
        file_exists = os.path.exists(CSV_FILE)

        # Normalize/map fields for 7-column CSV
        if "Receiver" not in row_dict or "Sender" not in row_dict:
            sender_val, receiver_val = resolve_parties_from_row(row_dict)
            row_dict["Sender"] = sender_val if sender_val != UNKNOWN else ""
            row_dict["Receiver"] = receiver_val if receiver_val != UNKNOWN else ""
            
        if "Transaction ID" not in row_dict:
            txn_id = resolve_txnid_from_row(row_dict)
            row_dict["Transaction ID"] = txn_id if txn_id != UNKNOWN else ""
            
        if "S.No" not in row_dict:
            s_no = 1
            if file_exists:
                try:
                    with open(CSV_FILE, "r", encoding="utf-8-sig") as f_in:
                        reader = csv.reader(f_in)
                        s_no = len(list(reader))
                except Exception:
                    pass
            row_dict["S.No"] = s_no

        amt_str = row_dict.get("Amount")
        try:
            row_dict["Amount"] = int(round(float(amt_str))) if amt_str and amt_str != UNKNOWN else ""
        except ValueError:
            pass

        duplicate_reason = _find_duplicate_transaction(row_dict)
        if duplicate_reason:
            logger.info(f"Duplicate check result: DUPLICATE. {duplicate_reason}. Skipped writing duplicate row for '{row_dict.get('SourceFile')}' to '{csv_abs_path}'.")
            return "duplicate"

        # Write to CSV with utf-8-sig (Excel-ready BOM) and ignore extra columns
        with open(CSV_FILE, "a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES, extrasaction='ignore')
            if not file_exists or os.path.getsize(CSV_FILE) == 0:
                logger.info(f"CSV file is empty or does not exist. Writing header to '{csv_abs_path}'...")
                writer.writeheader()
            
            logger.info(f"Writing row to CSV file '{csv_abs_path}' for source file: '{row_dict.get('SourceFile')}'")
            writer.writerow(row_dict)
            f.flush()
            os.fsync(f.fileno())

        logger.info(f"Successfully wrote row for '{row_dict.get('SourceFile')}' to CSV. Success/failure: SUCCESS")
        update_excel_file()
        return "written"

    except PermissionError as pe:
        logger.warning(f"Failed to write row for '{row_dict.get('SourceFile')}' to CSV. Success/failure: LOCKED (PermissionError: {pe})")
        return "locked"
    except Exception as e:
        logger.error(f"Failed to write row for '{row_dict.get('SourceFile')}' to CSV. Success/failure: FAILURE ({type(e).__name__}: {e})", exc_info=True)
        raise


def write_row_to_csv(row_dict: dict) -> str:
    """
    Appends a transaction row to transactions.csv safely.
    Retries briefly in case the lock is momentary; if the file stays locked
    (e.g. someone has it open in Excel), returns "locked" so the caller can
    queue the row instead of losing it or crashing.
    """
    max_retries = 3
    retry_delay = 1.5
    csv_abs_path = os.path.abspath(CSV_FILE)

    logger.info(f"Starting write_row_to_csv for '{row_dict.get('SourceFile')}'. CSV path: '{csv_abs_path}'")
    for attempt in range(max_retries):
        try:
            result = _try_write_row_once(row_dict)
        except Exception as e:
            logger.error(f"Exception during write attempt {attempt+1}/{max_retries} for '{row_dict.get('SourceFile')}': {e}", exc_info=True)
            result = "locked"  # Treat arbitrary exceptions as locked to enable retry and queueing

        if result != "locked":
            logger.info(f"write_row_to_csv attempt {attempt+1}/{max_retries} resolved with: '{result}'")
            return result
        
        logger.warning(f"CSV file '{csv_abs_path}' is locked (open in Excel?). Retry {attempt+1}/{max_retries} in {retry_delay}s...")
        time.sleep(retry_delay)

    logger.warning(f"All {max_retries} write attempts failed due to locking/errors for '{row_dict.get('SourceFile')}'. Returning 'locked' to queue.")
    return "locked"


# ---------------------------------------------------------------------
# PENDING WRITES QUEUE (so a locked CSV never loses or crashes a row)
# ---------------------------------------------------------------------

def load_pending_writes() -> list:
    """Loads rows that couldn't be written yet because the CSV was locked."""
    pending_abs_path = os.path.abspath(PENDING_WRITES_FILE)
    if os.path.exists(PENDING_WRITES_FILE):
        try:
            with open(PENDING_WRITES_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                logger.info(f"Loaded pending writes from '{pending_abs_path}'. Queue status: {len(data)} items pending.")
                return data
        except Exception as e:
            logger.error(f"'{PENDING_WRITES_FILE}' is unreadable ({e}). Backing it up and starting fresh.")
            try:
                backup_path = PENDING_WRITES_FILE + ".corrupt.bak"
                if os.path.exists(backup_path):
                    os.remove(backup_path)
                shutil.move(PENDING_WRITES_FILE, backup_path)
            except Exception as move_err:
                logger.error(f"Could not back up corrupt '{PENDING_WRITES_FILE}': {move_err}")
    return []


def save_pending_writes(rows: list):
    pending_abs_path = os.path.abspath(PENDING_WRITES_FILE)
    try:
        with open(PENDING_WRITES_FILE, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
        logger.info(f"Saved pending writes to '{pending_abs_path}'. Queue status: {len(rows)} items pending.")
    except Exception as e:
        logger.error(f"Error saving '{PENDING_WRITES_FILE}' to '{pending_abs_path}': {e}", exc_info=True)


def queue_pending_write(row_dict: dict):
    """Called when the CSV is locked. Keeps the row safe until it can be written."""
    pending = load_pending_writes()
    pending.append(row_dict)
    save_pending_writes(pending)
    logger.warning(
        f"transactions.csv is busy (likely open in Excel) - queued row for '{row_dict.get('SourceFile')}'. "
        f"It will be written automatically once the file is free, no data lost. Queue status: {len(pending)} items pending."
    )


def flush_pending_writes():
    """Called every poll tick. Tries to drain any queued rows into the CSV."""
    pending = load_pending_writes()
    if not pending:
        return

    logger.info(f"Starting to flush pending writes. Queue status: {len(pending)} items pending.")
    still_pending = []
    for idx, row in enumerate(pending):
        logger.info(f"Processing queued row {idx+1}/{len(pending)} for '{row.get('SourceFile')}'...")
        try:
            result = _try_write_row_once(row)
        except Exception as e:
            logger.error(f"Error flushing queued row '{row.get('SourceFile')}': {e}. Leaving it in queue.", exc_info=True)
            result = "locked"  # Treat as locked to retry next time

        if result == "locked":
            still_pending.extend(pending[idx:])
            logger.warning(f"CSV file is locked during flush at item {idx+1}/{len(pending)}. Stopping flush. Queue status: {len(still_pending)} items remaining.")
            break
        else:
            logger.info(f"Flushed queued row for '{row.get('SourceFile')}' ({result}).")
            if result == "written":
                notify_telegram_success(row)

    if len(still_pending) != len(pending):
        save_pending_writes(still_pending)
    logger.info(f"Finished flushing pending writes. Queue status: {len(still_pending)} items remaining in queue.")


# ---------------------------------------------------------------------
# TELEGRAM CONFIRMATION MESSAGE
# ---------------------------------------------------------------------

# Telegram settings loading + the actual "send a message" transport now live in
# telegram_notify.py, shared with telegram_bot.py's inbox notification (see its
# module docstring) - kept out of this file so there's exactly one implementation.


def _looks_like_valid_party_identity(v: str) -> bool:
    """
    Minimum content bar for a Sender/Receiver value in resolve_transaction_parties(): a
    masked account number, a bare UPI handle ('srinithyanyapathi12@oksbi' - accepted here
    as the last-resort identity when a receipt names no resolvable human name for a
    counterparty, e.g. after _strip_app_brand_prefix strips a brand down to just the
    handle), OR at least two alphabetic 'words'. Rejects a single stray OCR fragment - e.g.
    an avatar-circle initial letter ("S") that PaddleOCR sometimes detects as its own tiny
    box between a "Debited from"/"From" label and its real value - which must never be
    accepted as if it were a real sender/receiver identity.
    """
    stripped = v.strip()
    if _looks_like_masked_account(stripped):
        return True
    if UPI_HANDLE_RE.match(stripped):
        return True
    words = [w for w in re.split(r"\s+", stripped) if re.search(r"[^\W\d_]", w, re.UNICODE)]
    return len(words) >= 2


def _party_validator(v: str) -> bool:
    """Shared acceptance check for resolve_transaction_parties() candidates: non-empty, not
    actually another field's own label ('Order ID 123456') or a payment amount/timestamp
    fragment that a bare 'from'/'to' scan could otherwise pick up by mistake, never a bare
    app brand name ("G Pay" - see _looks_like_app_or_bank), never a UI-chrome/button/
    branding label (Part 3 - "View History", "Pay again", "Contact PhonePe Support", ... -
    see _looks_like_ui_chrome_label), and meets the minimum-content bar in
    _looks_like_valid_party_identity (never a single-letter/fragment)."""
    return (
        bool(v)
        and not (
            _looks_like_other_field_label(v) or _looks_like_amount(v) or _looks_like_datetime(v)
            or _looks_like_app_or_bank(v) or _looks_like_ui_chrome_label(v)
        )
        and _looks_like_valid_party_identity(v)
    )


def _find_direction_marker_hits(ocr_lines: list, markers: list) -> list:
    """Returns [(line_index, marker), ...] for every marker found, case-insensitive,
    tolerating a trailing colon on the line - the longest marker wins per line (same
    longest-alias-first convention as extract_labeled_field)."""
    sorted_markers = sorted(markers, key=len, reverse=True)
    hits = []
    for idx, line in enumerate(ocr_lines):
        low = re.sub(r":\s*$", "", line.text.strip().lower())
        for marker in sorted_markers:
            if re.search(r"\b" + re.escape(marker) + r"\b", low):
                hits.append((idx, marker))
                break
    return hits


def _line_index_of_amount(ocr_lines: list, amount_val) -> int:
    """Best-effort line index containing amount_val as a whole numeric token (same
    matching approach as _is_amount_traceable) - used only to break a direction tie
    (Part 1.3), never to select the amount itself."""
    if amount_val is None:
        return None
    targets = _amount_string_variants(amount_val)
    for idx, line in enumerate(ocr_lines):
        for m in _AMOUNT_TOKEN_RE.finditer(line.text):
            if m.group(0).replace(",", "") in targets:
                return idx
    return None


def _line_index_of_status(ocr_lines: list) -> int:
    """Best-effort line index of the first STATUS_KEYWORDS match - the other Part 1.3
    tie-break anchor, used when no amount line is available either."""
    for idx, line in enumerate(ocr_lines):
        for kw in STATUS_KEYWORDS:
            if re.search(re.escape(kw), line.text, re.IGNORECASE):
                return idx
    return None


def detect_direction(ocr_lines: list, amount_val=None) -> tuple:
    """
    Part 1 (Direction-Aware Sender/Receiver Resolution): determines whether a receipt is
    an INCOMING or OUTGOING payment from its own label vocabulary alone (see
    INCOMING_DIRECTION_MARKERS/OUTGOING_DIRECTION_MARKERS) - never from which app produced
    it, so PhonePe/Google Pay/Paytm/.../FamApp and any future app share this one code path
    (Part 4). Matching is case-insensitive and tolerates a trailing colon on the label line.

    Returns (direction, flags) where direction is "In", "Out", or UNKNOWN. flags carries
    "direction_ambiguous" when both incoming and outgoing markers are present (Part 1.3 -
    the marker nearest the amount/status line wins; ambiguity is still flagged so the row
    is auditable), or "direction_unknown" when no marker at all was found (Part 1.4 - never
    assumed outgoing; flagged so it's visible that direction genuinely couldn't be told).
    """
    incoming_hits = _find_direction_marker_hits(ocr_lines, INCOMING_DIRECTION_MARKERS)
    outgoing_hits = _find_direction_marker_hits(ocr_lines, OUTGOING_DIRECTION_MARKERS)
    flags = set()

    if not incoming_hits and not outgoing_hits:
        flags.add("direction_unknown")
        return UNKNOWN, flags
    if incoming_hits and not outgoing_hits:
        return "In", flags
    if outgoing_hits and not incoming_hits:
        return "Out", flags

    # Both present - nearest to the amount (preferred) or status line wins; if neither
    # anchor is available, the first-occurring marker wins rather than guessing.
    flags.add("direction_ambiguous")
    anchor_idx = _line_index_of_amount(ocr_lines, amount_val)
    if anchor_idx is None:
        anchor_idx = _line_index_of_status(ocr_lines)
    if anchor_idx is None:
        anchor_idx = 0

    nearest_in = min(abs(idx - anchor_idx) for idx, _ in incoming_hits)
    nearest_out = min(abs(idx - anchor_idx) for idx, _ in outgoing_hits)
    return ("In" if nearest_in <= nearest_out else "Out"), flags


def resolve_transaction_parties(ocr_lines: list, fields: dict) -> tuple:
    """
    Determines the Sender/Receiver strings for the Telegram confirmation message ONLY - this
    never feeds the CSV row (which keeps its single, unchanged "Name" counterparty column)
    and never touches extract_receiver_name()/extract_reference_ids()/any other CSV-facing
    extractor. It is a separate, additive scan over the same already-produced OCR line text,
    reusing the generic extract_labeled_field() primitive, purely to distinguish which side
    of the transaction is the payer vs. the payee for display purposes.

    Direction-Aware Sender/Receiver Resolution task, Part 2: direction (fields["Direction"],
    set by detect_direction() earlier in parse_transaction_fields) is consulted FIRST, and
    party assignment then uses the anchors that are actually correct for that direction:

      - Direction "In": Sender = INCOMING_SENDER_TRIGGERS value ("Received from"/"Collected
        from"/"Money received from"); Receiver = INCOMING_RECEIVER_TRIGGERS value ("Credited
        to"/"Deposited to"/"Received in") or fields["Name"] as a fallback. "Credited to" can
        never become the sender - it is never in a sender trigger list (Part 2 invariant 1).
      - Direction "Out": Receiver = OUTGOING_RECEIVER_TRIGGERS value ("Paid to"/"Sent to"/
        "Transferred to"/"Payment to") or fields["Name"]; Sender = OUTGOING_SENDER_TRIGGERS
        value ("Debited from"/"Paid from"/"From Account"). "Debited from" can never become
        the receiver - it is never in a receiver trigger list (Part 2 invariant 2).
      - Direction Unknown, or the direction-appropriate anchor didn't survive OCR: falls
        back to the original generic "From X"/"to Y" scan (unchanged from before this task)
        - never assumes outgoing just because a specific label wasn't found (Part 1.4).

    A masked account number is never expanded, replaced, or discarded here - see
    _looks_like_masked_account elsewhere in this file, preserved verbatim wherever it's
    the value found. The uploader's identity (parse_sender_from_filename) is NEVER used as
    a fallback for either value - if nothing is extractable, the result is Unknown, exactly
    as if the receipt itself had shown nothing.

    Invariant: Sender and Receiver are never reported as the identical identity - see
    _apply_party_collision_guard. Sender is always resolved from its own dedicated,
    direction-appropriate label first (a strong, independent anchor, distinct from
    Receiver's anchor - Part 2.3); Receiver's value is only ever at risk of collision when
    it falls back to fields["Name"] (or a raw "to" scan), which can - on a heavily garbled
    receipt where almost nothing else survived OCR - have reused that exact same anchor.
    When that happens the collision guard downgrades the (fallback, weaker-anchored)
    Receiver to Unknown rather than ever echoing the payer's own identity back as if it
    were the payee too.

    Configured operator identity substitution (Part 0.2/README's [identity] section) is
    applied by the caller AFTER this function returns (see apply_identity_config()) - kept
    out of this function entirely, so its own tests never need a config.ini fixture.

    Returns (sender_display, receiver_display, party_collision) - sender_display/
    receiver_display are always non-empty strings (UNKNOWN if nothing could be resolved);
    party_collision is True when a collision was detected and resolved (callers should add
    a "party_collision" flag to the audit Flags column when this is True).
    """
    relevant = filter_relevant_lines(ocr_lines)

    def value_after(aliases, lines=None):
        lines = lines if lines is not None else relevant
        val, _, idx = extract_labeled_field(
            lines, aliases, cleaner=_strip_app_brand_prefix, validator=_party_validator
        )
        if val:
            return val
        # The label's immediate next line(s) can be OCR noise that correctly fails
        # _party_validator on its own before reaching the real value: a stray single-fragment
        # detection (see _looks_like_valid_party_identity - e.g. an avatar-initial "S"), a bare
        # app-brand-name line the receipt prints before the actual identity (see APP_BRANDS/
        # _strip_app_brand_prefix - "Credited to" / "G Pay" / "srinithyanyapathi12@oksbi", an
        # amount line interleaved in between), or both stacked together. Re-scan accepting ANY
        # next-line value just to locate the label's own position, then look a bounded number
        # of lines further - stripping any brand prefix from each candidate - before giving up.
        raw_idx = extract_labeled_field(lines, aliases, validator=lambda v: True)[2]
        if raw_idx < 0:
            return None
        for offset in (1, 2, 3):
            i = raw_idx + offset
            if i >= len(lines):
                break
            candidate = _strip_app_brand_prefix(lines[i].text.strip())
            if candidate and _party_validator(candidate):
                return candidate
        return None

    # Used ONLY for the bare "to" fallback below - the weakest, last-resort receiver
    # signal, and the one confirmed (via baseline measurement) to match "to" inside
    # unrelated promo copy (e.g. "...insights to pick stocks") once nothing better was
    # found above the footer. NOT applied to "from"/direction-specific anchors above: a
    # real Paytm receipt (tests/fixtures/paytm_bill_payment_235.txt) legitimately places
    # its "From"/sender section after a "View Details"/"View History" button, so bounding
    # every lookup here would discard a genuine match - exactly why this is scoped to the
    # one bare "to" call, not the whole function (see _extract_weak_trigger_receiver for
    # the identical, identically-scoped fix on the CSV Name side).
    footer_boundary = _footer_position_boundary(relevant)
    relevant_before_footer = relevant[:footer_boundary] if footer_boundary is not None else relevant

    name = fields.get("Name")
    name = name if name and name != UNKNOWN else None
    sender_bank = fields.get("SenderBank")
    sender_bank = sender_bank if sender_bank and sender_bank != UNKNOWN else None
    direction = fields.get("Direction")
    app_name = fields.get("App")

    # Custom extraction rules for PhonePe, GPay, and Paytm
    if app_name == "PhonePe":
        rx_from = value_after(["received from"])
        if rx_from:
            return _apply_party_collision_guard(rx_from, "Current User")
        pd_to = value_after(["paid to", "payment to"])
        if pd_to:
            return _apply_party_collision_guard("Current User", pd_to)
        # Check for Credited To masked account
        credited_to_idx = -1
        for i, line in enumerate(relevant):
            if "credited to" in line.text.lower():
                credited_to_idx = i
                break
        if credited_to_idx >= 0:
            for offset in (1, 2, 3, 4):
                idx = credited_to_idx + offset
                if idx < len(relevant):
                    text = relevant[idx].text.strip()
                    if _looks_like_masked_account(text) or re.search(r"^[xX*]+\d+$", text):
                        sender_cand = value_after(["received from"]) or UNKNOWN
                        return _apply_party_collision_guard(sender_cand, text)

    elif app_name == "Google Pay":
        to_val = value_after(["to"])
        from_val = value_after(["from"])
        if from_val:
            from_val = re.sub(r"\(.*?\)", "", from_val).strip()
        rec_val = to_val or name or UNKNOWN
        send_val = from_val or UNKNOWN
        return _apply_party_collision_guard(send_val, rec_val)

    elif app_name == "Paytm":
        if direction == "Out":
            to_val = value_after(["paid to", "to"])
            rec_val = to_val or name or UNKNOWN
            return _apply_party_collision_guard("Current User", rec_val)
        elif direction == "In":
            from_val = value_after(["received from", "from"])
            send_val = from_val or UNKNOWN
            rec_val = name or "Current User"
            return _apply_party_collision_guard(send_val, rec_val)

    if direction == "In":
        sender = value_after(INCOMING_SENDER_TRIGGERS)
        receiver = value_after(INCOMING_RECEIVER_TRIGGERS) or name or UNKNOWN
        if sender:
            return _apply_party_collision_guard(sender, receiver)
        # Direction says incoming but none of the specific sender phrasings survived OCR -
        # last resort: a bare "From X" line (Navi/Google-Pay-style), receiver unchanged.
        frm = value_after(["from"])
        if frm:
            return _apply_party_collision_guard(frm, receiver)
        return _apply_party_collision_guard(sender_bank or UNKNOWN, receiver)

    if direction == "Out":
        receiver = value_after(OUTGOING_RECEIVER_TRIGGERS) or name or UNKNOWN
        sender = value_after(OUTGOING_SENDER_TRIGGERS)
        if sender:
            return _apply_party_collision_guard(sender, receiver)
        frm = value_after(["from"])
        if frm:
            return _apply_party_collision_guard(frm, receiver)
        return _apply_party_collision_guard(sender_bank or UNKNOWN, receiver)

    # Direction Unknown - the original, pre-direction-aware fallback, unchanged: a receipt
    # this feature can't confidently classify keeps behaving exactly as it always did.
    received_from = value_after(["received from"])
    if received_from:
        receiver = value_after(["credited to"]) or name or UNKNOWN
        return _apply_party_collision_guard(received_from, receiver)

    # A bare "From X" line names the payer (Navi/Google Pay-style incoming, or PhonePe's
    # "Debited From <masked account>" on an outgoing receipt). The receiver always prefers
    # the already-vetted fields["Name"] (validated by the full extract_receiver_name()
    # pipeline) over a raw "to" scan here, which only exists as a last-resort fallback.
    frm = value_after(["from"])
    receiver = name or value_after(["to"], lines=relevant_before_footer) or UNKNOWN
    if frm:
        return _apply_party_collision_guard(frm, receiver)

    return _apply_party_collision_guard(sender_bank or UNKNOWN, receiver)


def load_identity_config(config_file: str = CONFIG_FILE) -> dict:
    """
    Part 0.2: reads config.ini's [identity] section - "<upi-handle> = <Display Name>"
    entries naming handles that belong to the firm/device owner (see README). Keys are
    matched case-insensitively (configparser already lowercases option names by default).
    Returns {} when the section is missing/unreadable/empty - never raises, and an
    unconfigured handle is simply left as-is by apply_identity_config, never guessed at.
    Read fresh on every call (not cached at import time), matching load_ollama_settings/
    telegram_notify.load_telegram_settings - a config.ini edit takes effect on the next
    image, no restart needed.
    """
    if not os.path.exists(config_file):
        return {}
    cfg = configparser.ConfigParser()
    try:
        cfg.read(config_file)
        if not cfg.has_section("identity"):
            return {}
        return {k.strip(): v.strip() for k, v in cfg.items("identity") if v and v.strip()}
    except Exception as e:
        logger.error(f"Could not read identity config from '{config_file}': {e}")
        return {}


def resolve_sender_upi_id(ocr_lines: list, direction: str) -> str:
    """
    Part 2 ("preserve both name and handle"): a UPI-handle-shaped token found near the
    SENDER's own direction-appropriate anchor - distinct from fields["UPIID"], which names
    the COUNTERPARTY's handle (see extract_upi_id / Part 0.1's table), so a party's display
    name is never discarded just because a handle also appears nearby, and vice versa.
    Unknown when no handle appears near that specific anchor, or direction couldn't be
    determined - never guessed from the sender's name.
    """
    if direction not in ("In", "Out"):
        return UNKNOWN
    relevant = filter_relevant_lines(ocr_lines)
    sender_triggers = INCOMING_SENDER_TRIGGERS if direction == "In" else OUTGOING_SENDER_TRIGGERS
    raw_idx = extract_labeled_field(relevant, sender_triggers, validator=lambda v: True)[2]
    if raw_idx < 0:
        return UNKNOWN
    for offset in (0, 1, 2, 3):
        i = raw_idx + offset
        if i >= len(relevant):
            break
        m = re.search(r"[\w.\-]{2,}@[\w.\-]{2,}", relevant[i].text)
        if m and _is_valid_upi_id(m.group(0)):
            return m.group(0)
    return UNKNOWN


def apply_identity_config(sender: str, receiver: str, identity_map: dict) -> tuple:
    """
    Part 0.2: substitutes a configured operator/firm display name for a Sender/Receiver
    value that IS a UPI handle matching a configured entry (config.ini's [identity]
    section - see load_identity_config()). This is the ONE place a value the parser itself
    never produced is allowed into the display - the operator supplied it, not the parser,
    so it is deliberately exempt from the traceability guard, but it is ALWAYS flagged
    (identity_from_config) so it stays auditable. An unconfigured handle is left exactly as
    resolved - verbatim, never a name guessed from its characters.

    Returns (sender, receiver, flags).
    """
    flags = set()
    if not identity_map:
        return sender, receiver, flags

    def substitute(value):
        if not value or value == UNKNOWN:
            return value
        display_name = identity_map.get(value.strip().lower())
        if display_name:
            flags.add("identity_from_config")
            return display_name
        return value

    return substitute(sender), substitute(receiver), flags


def _apply_party_collision_guard(sender: str, receiver: str) -> tuple:
    """
    Enforces the Sender != Receiver invariant (see resolve_transaction_parties). If both
    resolved to the exact same non-Unknown value, that is a bug signal - two independent
    anchors should never legitimately name the identical identity for both sides of a
    transaction - not a valid result. The weaker (fallback-resolved) side, Receiver, is
    downgraded to Unknown; Sender (always resolved from its own dedicated label first in
    every calling branch) is kept. Returns (sender, receiver, party_collision: bool).
    """
    if sender != UNKNOWN and receiver != UNKNOWN and sender == receiver:
        logger.debug(
            f"resolve_transaction_parties: party collision detected - Sender and Receiver "
            f"both resolved to '{sender}'; downgrading Receiver to {UNKNOWN}"
        )
        return sender, UNKNOWN, True
    return sender, receiver, False


def build_telegram_success_message(row_dict: dict, sender_display: str = None, receiver_display: str = None) -> str:
    """
    Builds the confirmation text for a recorded row - split out from notify_telegram_success()
    purely so this message-construction logic can be unit tested without ever touching the
    network (this bot has a real, live-configured token).

    Sender/Receiver describe the TRANSACTION itself (from OCR-extracted receipt data - see
    resolve_transaction_parties), never the Telegram uploader's identity. The uploader's name
    (parse_sender_from_filename, still used for the CSV's "Sender" column and logging/
    "Uploaded by" purposes only) must never appear here as if it were the payer or payee.

    sender_display/receiver_display are normally supplied by the caller (process_image,
    right after OCR); when omitted (the pending-writes queue flush path, where the original
    OCR lines are no longer available) they fall back to whatever the CSV row itself already
    carries - SenderBank for sender, Name for receiver - which still never touches the
    uploader's name.
    """
    if sender_display is None:
        sb = row_dict.get("SenderBank")
        sender_display = sb if sb and sb != UNKNOWN else UNKNOWN
    if receiver_display is None:
        nm = row_dict.get("Name")
        receiver_display = nm if nm and nm != UNKNOWN else UNKNOWN

    ref = row_dict.get("TxnID") if row_dict.get("TxnID") not in (None, "", UNKNOWN) else row_dict.get("UTR")
    return (
        "Payment recorded\n"
        f"Sender: {sender_display}\n"
        f"Receiver: {receiver_display}\n"
        f"Amount: {row_dict.get('Currency') or 'Rs'} {row_dict.get('Amount') or '-'}\n"
        f"Date: {row_dict.get('Date') or '-'} {row_dict.get('Time') or ''}\n"
        f"Txn ID: {ref or '-'}"
    )


def notify_telegram_success(row_dict: dict, sender_display: str = None, receiver_display: str = None):
    """Sends a short confirmation back to the Telegram group once a row is actually recorded.
    See build_telegram_success_message() for how Sender/Receiver are determined."""
    text = build_telegram_success_message(row_dict, sender_display, receiver_display)
    telegram_notify.send_telegram_message(text)

# ---------------------------------------------------------------------
# MAIN PIPELINE WORKER
# ---------------------------------------------------------------------

def process_image(filepath: str, ocr_engine, image_hash: str = None) -> bool:
    """
    Processes a single screenshot image:
    1. Conditionally preprocesses the image (deskew/contrast/denoise) if it will help.
    2. Runs PaddleOCR once.
    3. Writes raw text output to ocr_text/, then deduplicates overlapping detections.
    4. Evaluates if the screenshot is a payment transaction.
    5. Extracts transaction attributes via app-independent semantic field matching.
    6. Appends record to CSV ledger.
    7. Moves source file to done/ or not_payment/.

    `image_hash` (Level 1 duplicate detection - Duplicate Detection & File Processing task):
    the SHA-256 of this file's bytes, computed once by the caller (main()'s watch loop,
    which already checked it against processed_hashes.json BEFORE calling this function at
    all - see compute_image_hash/load_processed_hashes). Persisted here (see
    save_processed_hash calls below) at exactly the same points filename-based
    save_processed_image() already is, so a future byte-identical re-upload is caught at
    the loop's Level 1 check without ever reaching OCR - optional/None so this function
    stays callable exactly as before for any caller that doesn't have a hash on hand.
    """
    filename = os.path.basename(filepath)
    stem, _ = os.path.splitext(filename)

    logger.info(f"Processing image: {filename}")

    # 1. Conditional preprocessing (deskew/CLAHE/denoise/sharpen - only when it helps)
    ocr_input_path, img_meta = preprocess_image(filepath)
    ocr_input_path = os.path.abspath(ocr_input_path)  # PaddleOCR 3.x rejects relative paths

    try:
        # 2. Single OCR pass. text_rec_score_thresh drops very-low-confidence recognitions
        # (faint watermarks, QR-code misreads) at the source - cheaper and more reliable
        # than trying to filter them out later, and it also means less text to dedupe/parse.
        result = ocr_engine.predict(input=ocr_input_path, text_rec_score_thresh=0.5)
        raw_lines = build_ocr_lines(result, img_meta.get("height"))
        logger.info(f"PaddleOCR completed for '{filename}'. Detected {len(raw_lines)} raw line(s):")
        for i, line in enumerate(raw_lines):
            score_str = f"{line.score:.4f}" if getattr(line, 'score', None) is not None else "None"
            norm_top_str = f"{line.norm_top:.4f}" if getattr(line, 'norm_top', None) is not None else "None"
            logger.info(f"  Line {i+1}: text='{line.text}' score={score_str} top={getattr(line, 'top', None)} norm_top={norm_top_str} in_status_bar={getattr(line, 'in_status_bar_zone', None)}")
    finally:
        # Clean up the transient preprocessed copy, if one was created
        if ocr_input_path != os.path.abspath(filepath) and os.path.exists(ocr_input_path):
            try:
                os.remove(ocr_input_path)
            except Exception as cleanup_err:
                logger.warning(f"Could not remove temp preprocessed file '{ocr_input_path}': {cleanup_err}")

    # 3. Always write raw OCR text to debugging file (unfiltered - full transparency)
    ocr_text_filename = f"{stem}.txt"
    ocr_text_path = os.path.join(OCR_TEXT_DIR, ocr_text_filename)
    with open(ocr_text_path, "w", encoding="utf-8") as f:
        for line in raw_lines:
            f.write(f"{line.text}\n")
    logger.info(f"Saved raw OCR text to {ocr_text_path}")

    if len(raw_lines) <= 3:
        logger.warning(f"'{filename}': only {len(raw_lines)} OCR line(s) detected - possibly a cropped/partial screenshot or a very low-quality image.")

    # Collapse duplicate OCR detections (see deduplicate_ocr_lines) before parsing, so the
    # same label/value can never be matched twice from two overlapping detection boxes.
    ocr_lines = deduplicate_ocr_lines(raw_lines)
    if len(ocr_lines) != len(raw_lines):
        logger.debug(f"'{filename}': deduplicated {len(raw_lines) - len(ocr_lines)} overlapping OCR detection(s).")

    multiple_receipts = detect_multiple_receipts(ocr_lines)
    if multiple_receipts:
        logger.warning(
            f"'{filename}': signals of multiple payment receipts in one screenshot detected "
            f"(repeated status/ID labels) - extracted fields could belong to different receipts; flagging for manual review."
        )

    # 4. Extract every field in one intelligent parsing pass over the single OCR result
    fields = parse_transaction_fields(ocr_lines, filename)
    amount_val = fields.pop("_amount_val")
    amount_flags = fields.pop("_amount_flags")
    receiver_flags = fields.pop("_receiver_flags")
    maximal_token_flags = fields.pop("_maximal_token_flags")
    direction_flags = fields.pop("_direction_flags")
    amount_source_score = fields.pop("_amount_source_score")
    logger.debug(
        f"'{filename}': amount_val entering payment classification = {amount_val} "
        f"(amount_flags={amount_flags}, receiver_flags={receiver_flags}, amount_source_score={amount_source_score})"
    )

    # 4b. Bounded, ONE-TIME amount-recovery retry: if the amount is still genuinely
    # missing (including having been rejected by the traceability guard - both resolve to
    # amount_val=None), OR was found but read with low OCR confidence, upscale the image
    # 2x and re-run OCR exactly once - re-running OCR on an unchanged image is pointless
    # (PaddleOCR is deterministic), so only a changed input can help. Never a loop; if the
    # retry doesn't find a (traceable) amount either, the original result stands.
    if should_retry_with_upscale(amount_val, amount_source_score):
        logger.info(f"'{filename}': Amount needs escalation (missing or low OCR confidence) - retrying once with a 2x-upscaled image.")
        upscale_path = upscale_image_2x(filepath)
        if upscale_path:
            try:
                retry_result = ocr_engine.predict(input=os.path.abspath(upscale_path), text_rec_score_thresh=0.5)
                retry_raw_lines = build_ocr_lines(retry_result, None)
                logger.info(f"PaddleOCR upscale retry completed for '{filename}'. Detected {len(retry_raw_lines)} raw line(s):")
                for i, line in enumerate(retry_raw_lines):
                    score_str = f"{line.score:.4f}" if getattr(line, 'score', None) is not None else "None"
                    norm_top_str = f"{line.norm_top:.4f}" if getattr(line, 'norm_top', None) is not None else "None"
                    logger.info(f"  Line {i+1}: text='{line.text}' score={score_str} top={getattr(line, 'top', None)} norm_top={norm_top_str} in_status_bar={getattr(line, 'in_status_bar_zone', None)}")
                # Saved alongside the original pass's ocr_text/<stem>.txt for debugging,
                # regardless of whether the retry actually recovers anything.
                pass2_path = os.path.join(OCR_TEXT_DIR, f"{stem}_pass2.txt")
                with open(pass2_path, "w", encoding="utf-8") as f:
                    for line in retry_raw_lines:
                        f.write(f"{line.text}\n")
                logger.info(f"'{filename}': Saved pass-2 OCR text to {pass2_path}")

                retry_ocr_lines = deduplicate_ocr_lines(retry_raw_lines)
                retry_fields = parse_transaction_fields(retry_ocr_lines, filename)
                retry_amount_val = retry_fields.pop("_amount_val")
                retry_amount_flags = retry_fields.pop("_amount_flags")
                retry_receiver_flags = retry_fields.pop("_receiver_flags")
                retry_maximal_token_flags = retry_fields.pop("_maximal_token_flags")
                retry_direction_flags = retry_fields.pop("_direction_flags")
                retry_fields.pop("_amount_source_score")
                # retry_amount_val has already passed the Part 2 traceability guard inside
                # extract_amount (called by parse_transaction_fields above) - nothing
                # further to check here before accepting it.
                if retry_amount_val is not None:
                    logger.info(f"'{filename}': Amount recovered via 2x upscale retry: {retry_amount_val}")
                    fields = retry_fields
                    amount_val = retry_amount_val
                    amount_flags = retry_amount_flags | {"amount_recovered_by_upscale"}
                    receiver_flags = retry_receiver_flags
                    maximal_token_flags = retry_maximal_token_flags
                    direction_flags = retry_direction_flags
                    ocr_lines = retry_ocr_lines
                else:
                    logger.info(f"'{filename}': 2x upscale retry did not recover a traceable amount either - keeping original result.")
            except Exception as e:
                logger.warning(f"'{filename}': 2x upscale OCR retry raised an error, keeping original result: {e}")
            finally:
                try:
                    os.remove(upscale_path)
                except Exception as cleanup_err:
                    logger.warning(f"Could not remove temp upscaled file '{upscale_path}': {cleanup_err}")

    # 4c. Local LLM fallback (Ollama, see llm_extract.py) - only when the rules pipeline
    # (including the upscale retry above) left a required field Unknown or flagged a
    # shakier heuristic tier (see _should_try_llm_fallback). Merge-only: every field the
    # rules already validated is kept exactly as-is. A screenshot's amount recovered here
    # also feeds is_payment() below, same as an amount recovered by the upscale retry does.
    llm_resolved_fields = set()
    llm_flags = set()
    extraction_method = "rules"
    pre_llm_suspicion_flags = set(amount_flags) | set(receiver_flags)
    ollama_settings = llm_extract.load_ollama_settings()
    _LLM_STATS["images_seen"] += 1
    if ollama_settings.enabled and _should_try_llm_fallback(fields, amount_val, pre_llm_suspicion_flags):
        _LLM_STATS["images_triggered"] += 1
        rules_amount_was_none = amount_val is None
        fields, amount_val, llm_resolved_fields, llm_flags = _run_llm_fallback(
            ocr_lines, fields, amount_val, ollama_settings, filename, stem, pre_llm_suspicion_flags
        )
        if llm_resolved_fields:
            # "llm": the row's headline financial figure specifically required the
            # fallback (rules found no amount at all). "hybrid": rules already had the
            # amount right and the fallback only supplemented secondary fields.
            extraction_method = "llm" if ("Amount" in llm_resolved_fields and rules_amount_was_none) else "hybrid"

    # A screenshot qualifies as a payment record either via the strict amount+reference
    # rule, or via is_payment()'s weaker multi-signal fallback (see its docstring) - the
    # latter can legitimately fire even when amount_val is still None (e.g. a receipt with
    # a clear status phrase and reference ID but no recognizable amount), so nothing below
    # this point may assume amount_val is non-None just because is_payment() was True.
    if not is_payment(fields, amount_val, ocr_lines):
        has_reference = fields["TxnID"] != UNKNOWN or fields["UTR"] != UNKNOWN or fields["ReferenceNumber"] != UNKNOWN
        logger.info(f"Image '{filename}' judged not to be a payment transaction (Amount={amount_val}, Reference found={has_reference}).")
        shutil.move(filepath, os.path.join(NOT_PAYMENT_DIR, filename))
        save_processed_image(filename)
        if image_hash:
            save_processed_hash(image_hash)
        # Telegram notification (never blocks/affects the pipeline - see
        # telegram_notify.send_telegram_message). Reasons reflect is_payment()'s own,
        # already-computed primary-rule inputs (see its docstring) - never a generic
        # "rejected" message, and never a category the pipeline can't actually detect.
        not_payment_reasons = []
        if amount_val is None:
            not_payment_reasons.append("No amount detected")
        if not has_reference:
            not_payment_reasons.append("No payment reference (Transaction ID/UTR/Reference Number) found")
        not_payment_reasons.append("Fewer than 2 strong payment-indicator signals found (amount/reference/status/payment keywords)")
        telegram_notify.send_telegram_message(
            telegram_notify.build_not_payment_notification(filename, not_payment_reasons)
        )
        return True

    logger.debug(f"'{filename}': App detected = {fields['App']}")
    if fields["App"] not in {"Google Pay", "PhonePe", "Paytm"}:
        logger.warning(f"'{filename}': App '{fields['App']}' is not allowed (only Google Pay, PhonePe, and Paytm are accepted). Moving to not_payment.")
        shutil.move(filepath, os.path.join(NOT_PAYMENT_DIR, filename))
        save_processed_image(filename)
        if image_hash:
            save_processed_hash(image_hash)
        return True

    # Resolved once here (not just at Telegram-notify time) so a detected Sender/Receiver
    # collision (see resolve_transaction_parties) can be surfaced in the Flags column too.
    sender_display, receiver_display, party_collision = resolve_transaction_parties(ocr_lines, fields)
    if party_collision:
        logger.warning(f"'{filename}': Sender and Receiver both resolved to the same identity - Receiver downgraded to {UNKNOWN}, flagging for manual review.")

    # Part 0.2: operator-configured identity substitution (config.ini's [identity]
    # section) - applied AFTER party resolution/collision handling, exempt from the
    # traceability guard by design (the operator supplied it, not the parser), always
    # flagged so it stays auditable.
    identity_map = load_identity_config()
    sender_display, receiver_display, identity_flags = apply_identity_config(sender_display, receiver_display, identity_map)
    
    sender_upi_id = resolve_sender_upi_id(ocr_lines, fields.get("Direction"))

    # Construct audit check flags
    flags = []
    if fields["Date"] == UNKNOWN:
        flags.append("missing_date")
    if fields["Name"] == UNKNOWN:
        flags.append("missing_name")
    if fields["App"] == UNKNOWN:
        flags.append("missing_app")
    if fields["UPIID"] == UNKNOWN:
        flags.append("missing_upi_id")
    if amount_val is None:
        # Genuinely no extractable amount (see is_payment()'s fallback above) - flagged for
        # manual review rather than guessed at; high-value detection is skipped safely since
        # there is no numeric value to compare, and this must never crash the pipeline.
        flags.append("missing_amount")
    logger.debug(f"'{filename}': amount_val = {amount_val} immediately before HIGH_VALUE_THRESHOLD comparison")
    if amount_val is not None and amount_val > HIGH_VALUE_THRESHOLD:
        flags.append("high_value")
    if fields["Status"] != UNKNOWN and re.search(r"fail|pending", fields["Status"], re.IGNORECASE):
        flags.append("payment_not_successful")
    if multiple_receipts:
        flags.append("multiple_receipts_detected")
    if party_collision:
        flags.append("party_collision")
    # Every amount heuristic that changed the outcome (see extract_amount's four stages)
    # is named here - so a wrong number found months from now can always be traced back
    # to the specific rule that produced it, not just "the amount logic did something".
    flags.extend(sorted(amount_flags))
    # Same principle for the receiver: "receiver_weak_trigger"/"receiver_ambiguous" name
    # exactly which tier/decision produced the Name value (see extract_receiver_name).
    flags.extend(sorted(receiver_flags))
    # Part 4 maximal-token guard (Reference ID Truncation task): "value_extended_to_full_token"
    # / "value_truncated_rejected", covering every field the guard was applied to.
    flags.extend(sorted(maximal_token_flags))
    # Direction-Aware Sender/Receiver Resolution task: "direction_ambiguous"/"direction_unknown"
    # (see detect_direction) and "identity_from_config" (see apply_identity_config).
    flags.extend(sorted(direction_flags))
    flags.extend(sorted(identity_flags))
    status_bar_excluded_count = sum(1 for l in ocr_lines if l.in_status_bar_zone or is_probable_status_bar_line(l))
    if status_bar_excluded_count:
        flags.append(f"status_bar_lines_excluded:{status_bar_excluded_count}")
    # Every LLM-sourced field is individually named here (Part 5.5 - "<field>_resolved_by_llm"),
    # plus llm_timeout/llm_invalid_response when the fallback ran but produced nothing usable.
    flags.extend(sorted(llm_flags))

    row_dict = {
        "Date": fields["Date"],
        "Time": fields["Time"],
        "App": fields["App"],
        "Name": fields["Name"],
        "UPIID": fields["UPIID"],
        "SenderUPIID": sender_upi_id,
        "Direction": fields["Direction"],
        # Part 5, per firm-confirmation-pending policy: incoming transactions are still
        # recorded (never silently dropped) but excluded from outgoing payment totals -
        # Power BI/Excel sums should filter/branch on this column, not on Direction alone,
        # so the policy lives in exactly one place.
        "CountsAsPayment": "No" if fields["Direction"] == "In" else "Yes",
        "Amount": f"{amount_val:.2f}" if amount_val is not None else UNKNOWN,
        "Currency": fields["Currency"],
        "TxnID": fields["TxnID"],
        "TxnIDType": fields["TxnIDType"],
        "UTR": fields["UTR"],
        "ReferenceNumber": fields["ReferenceNumber"],
        "BankName": fields["BankName"],
        "SenderBank": fields["SenderBank"],
        "Status": fields["Status"],
        "PaymentMethod": fields["PaymentMethod"],
        "Remarks": fields["Remarks"],
        "SourceFile": filename,
        "OCRFile": ocr_text_filename,
        "Sender": sender_display,
        "Receiver": receiver_display,
        "ProcessedAt": datetime.now().isoformat(),
        "Verified": "No",
        "ExtractionMethod": extraction_method,
        "SchemaVersion": CSV_SCHEMA_VERSION,
        "Flags": ";".join(flags)
    }
    logger.info(f"Constructed parsed row_dict for '{filename}':")
    logger.info(json.dumps(row_dict, indent=2))

    # 5. Safely write transaction entry to CSV (retries briefly, then queues if still locked)
    if not is_row_valid(row_dict):
        logger.warning(f"Image '{filename}' parsed successfully but failed final validation checks. Moving to not_payment.")
        shutil.move(filepath, os.path.join(NOT_PAYMENT_DIR, filename))
        save_processed_image(filename)
        if image_hash:
            save_processed_hash(image_hash)
        return True

    write_result = write_row_to_csv(row_dict)

    if write_result == "locked":
        queue_pending_write(row_dict)
    elif write_result == "written":
        notify_telegram_success(row_dict, sender_display, receiver_display)
        logger.info(f"Successfully processed and archived: {filename}")
    else:  # "duplicate"
        logger.info(f"Skipped writing duplicate row for image '{filename}'.")

    # 6. Move image to done/ - OCR succeeded, so the expensive work is done either way,
    # even if the CSV write itself is still queued.
    shutil.move(filepath, os.path.join(DONE_DIR, filename))
    save_processed_image(filename)
    if image_hash:
        save_processed_hash(image_hash)

    # Telegram notification (never blocks/affects the pipeline). OCR Confidence is the
    # accepted amount's own PaddleOCR recognition score (_amount_source_line_score,
    # already computed above for the upscale-retry decision - not a new heuristic, just
    # surfaced here) - "N/A" when no score was available rather than a fabricated number.
    done_txn_ref = row_dict["TxnID"] if row_dict["TxnID"] != UNKNOWN else row_dict["UTR"]
    ocr_confidence_pct = amount_source_score * 100 if amount_source_score is not None else None
    telegram_notify.send_telegram_message(
        telegram_notify.build_done_notification(
            filename,
            amount=row_dict["Amount"],
            receiver=receiver_display,
            bank=row_dict["BankName"],
            transaction_id=done_txn_ref,
            date=row_dict["Date"],
            time_=row_dict["Time"],
            ocr_confidence=ocr_confidence_pct,
            status=row_dict["Status"],
        )
    )

    return True

# ---------------------------------------------------------------------
# SINGLE-INSTANCE LOCK (stops two copies of this program running at once)
# ---------------------------------------------------------------------

def _pid_is_running(pid: int) -> bool:
    try:
        out = subprocess.check_output(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return str(pid) in out
    except Exception:
        return False


def _release_lock():
    try:
        if os.path.exists(LOCK_FILE):
            os.remove(LOCK_FILE)
    except Exception:
        pass


def acquire_lock():
    """Refuses to start a second copy of watch_ocr.py. Cleans up stale locks left by a crash."""
    if os.path.exists(LOCK_FILE):
        try:
            with open(LOCK_FILE, "r", encoding="utf-8") as f:
                old_pid = int(f.read().strip())
        except Exception:
            old_pid = None

        if old_pid and _pid_is_running(old_pid):
            logger.critical(
                f"watch_ocr.py is already running (PID {old_pid}). "
                f"Close that window first before starting a new one."
            )
            sys.exit(1)
        else:
            logger.warning(f"Found a leftover lock file from a previous run that isn't running anymore. Removing it.")
            _release_lock()

    with open(LOCK_FILE, "w", encoding="utf-8") as f:
        f.write(str(os.getpid()))
    atexit.register(_release_lock)

# ---------------------------------------------------------------------
# CORE WATCHDOG LOOP
# ---------------------------------------------------------------------

def main():
    acquire_lock()

    logger.info("Initializing PaddleOCR engine (once at startup)...")
    try:
        import paddle
        import paddleocr
        logger.info(f"PaddlePaddle version: {paddle.__version__}")
        logger.info(f"PaddleOCR version: {paddleocr.__version__}")
    except Exception as e:
        logger.warning(f"Could not print engine versions: {e}")

    logger.info(f"OCR recognition language: '{OCR_LANG}' (set [ocr] lang in config.ini to change - see README).")

    # use_doc_orientation_classify / use_textline_orientation: PaddleOCR's own built-in
    # rotation detection, enabled so 90/180/270-rotated screenshots are auto-corrected
    # within the same single predict() call (no second OCR pass). use_doc_unwarping stays
    # off - it's meant for photographed paper documents, not flat phone-UI screenshots,
    # and would add latency/distortion with no benefit here.
    ocr_engine = PaddleOCR(
        lang=OCR_LANG,
        use_doc_orientation_classify=True,
        use_doc_unwarping=False,
        use_textline_orientation=True,
    )
    logger.info("PaddleOCR engine loaded and ready.")

    # Re-sync / regenerate Excel from CSV on startup
    update_excel_file()

    # Store file sizes between ticks to confirm size-stability
    file_sizes = {}

    logger.info(f"Monitoring '{INBOX_DIR}' for incoming images every {POLL_INTERVAL} seconds. Press Ctrl+C to stop.")

    try:
        while True:
            flush_pending_writes()

            processed_set = load_processed_images()
            processed_hashes = load_processed_hashes()

            files = []
            try:
                files = os.listdir(INBOX_DIR)
            except Exception as e:
                logger.error(f"Error listing directory '{INBOX_DIR}': {e}")

            valid_exts = (".jpg", ".jpeg", ".png", ".webp")
            current_eligible_files = []

            for file in files:
                file_lower = file.lower()
                if file_lower.endswith(".part"):
                    continue
                if file_lower.endswith(valid_exts):
                    current_eligible_files.append(file)

            for tracked_file in list(file_sizes.keys()):
                if tracked_file not in current_eligible_files:
                    del file_sizes[tracked_file]

            for file in current_eligible_files:
                filepath = os.path.join(INBOX_DIR, file)

                if file in processed_set:
                    logger.info(f"File '{file}' already in processed.json. Moving from inbox to done...")
                    try:
                        shutil.move(filepath, os.path.join(DONE_DIR, file))
                    except Exception as e:
                        logger.error(f"Error moving already processed file '{file}': {e}")
                    continue

                try:
                    current_size = os.path.getsize(filepath)
                except Exception as e:
                    logger.warning(f"Could not get size for '{file}': {e}")
                    continue

                if file not in file_sizes:
                    file_sizes[file] = current_size
                    logger.info(f"New file detected: '{file}' (Size: {current_size} bytes). Verifying stability...")
                    continue
                else:
                    last_size = file_sizes[file]
                    if current_size != last_size:
                        file_sizes[file] = current_size
                        logger.info(f"File '{file}' size changed from {last_size} to {current_size}. Waiting...")
                        continue
                    else:
                        del file_sizes[file]

                # Level 1 duplicate detection (Duplicate Detection & File Processing task):
                # SHA-256 the now-stable, fully-written file and check it against every
                # image hash ever processed - BEFORE OCR, the parser, or the LLM fallback
                # ever run. Catches a byte-identical re-upload/copy under a different
                # filename, which the filename-based processed_set check above can never
                # see. Never skips this to save time - hashing is cheap relative to OCR.
                try:
                    image_hash = compute_image_hash(filepath)
                except Exception as e:
                    logger.warning(f"Could not hash '{file}' for duplicate detection: {e}")
                    image_hash = None

                if image_hash and image_hash in processed_hashes:
                    logger.info(f"Duplicate image detected (SHA-256). Skipped. ('{file}', hash already processed)")
                    try:
                        shutil.move(filepath, os.path.join(DONE_DIR, file))
                    except Exception as e:
                        logger.error(f"Error moving SHA-256-duplicate file '{file}': {e}")
                    continue

                try:
                    process_image(filepath, ocr_engine, image_hash=image_hash)
                except Exception as pe:
                    logger.exception(f"Unhandled crash processing file '{file}': {pe}")
                    try:
                        failed_filepath = os.path.join(FAILED_DIR, file)
                        shutil.move(filepath, failed_filepath)

                        stem, _ = os.path.splitext(file)
                        err_log_filename = f"{stem}_error.txt"
                        with open(os.path.join(FAILED_DIR, err_log_filename), "w", encoding="utf-8") as f:
                            f.write(traceback.format_exc())
                        logger.error(f"Archived crashed file to {failed_filepath} and logged traceback.")
                        telegram_notify.send_telegram_message(
                            telegram_notify.build_failed_notification(file, [f"Unexpected exception: {pe}"])
                        )
                    except Exception as archive_err:
                        logger.error(f"Failed to archive crashed file '{file}': {archive_err}")

            time.sleep(POLL_INTERVAL)

    except KeyboardInterrupt:
        logger.info("Watch loop stopped cleanly by User.")
    except Exception as ge:
        logger.critical(f"Watch loop exited due to a critical error: {ge}")
        sys.exit(1)

if __name__ == "__main__":
    main()
