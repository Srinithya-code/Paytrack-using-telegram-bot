import os
import sys
import re
import csv
import json
import time
import shutil
import logging
import traceback
import atexit
import subprocess
import configparser
import urllib.request
import urllib.parse
from datetime import datetime
from logging.handlers import RotatingFileHandler
from paddleocr import PaddleOCR

# =====================================================================
# CONFIGURATION BLOCK - REGEX PATTERNS, TRIGGERS, AND SETTINGS
# =====================================================================

# Polling interval and folder paths
POLL_INTERVAL = 5  # seconds
INBOX_DIR = "inbox"
OCR_TEXT_DIR = "ocr_text"
DONE_DIR = "done"
NOT_PAYMENT_DIR = "not_payment"
FAILED_DIR = "failed"
CSV_FILE = "transactions.csv"
PROCESSED_JSON = "processed.json"
PENDING_WRITES_FILE = "pending_writes.json"  # rows waiting because the CSV was locked (e.g. open in Excel)
LOCK_FILE = "watch_ocr.lock"  # prevents two copies of this program running at once
CONFIG_FILE = "config.ini"
LOG_FILE = "ocr_log.txt"

# Payee Name triggers (must match trigger + value)
# The name follows these trigger words either on the same line or the next line.
PAYEE_TRIGGERS = [
    "Paid to",
    "Sent to",
    "To",
    "Payment to",
    "Transferred to",
    "Paid",
]

# Brand Names and associated OCR keywords for App classification
APP_BRANDS = {
    "PhonePe": ["phonepe", "ybl", "axl", "ibe"],
    "Google Pay": ["google pay", "gpay", "tez", "okaxis", "okhdfcbank", "oksbi", "okicici"],
    "Paytm": ["paytm"],
    "BHIM": ["bhim", "upi"],
    "Amazon Pay": ["amazon pay", "amazonpay"],
    "PayPal": ["paypal"]
}

# Date format patterns (Day-first, Indian standard preference)
# Configured as tuples: (regex_pattern, type_key)
# Type keys:
#   "YMD": Year-Month-Day
#   "DMY": Day-Month-Year
#   "DMnameY": Day MonthName Year (e.g. 07 Oct 2020)
#   "MnameDY": MonthName Day Year (e.g. Oct 7 2020)
DATE_PATTERNS = [
    (r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", "YMD"),
    (r"\b(\d{1,2})[-/](\d{1,2})[-/](\d{4})\b", "DMY"),
    (r"\b(\d{1,2})\s+([a-zA-Z]{3,})\s+(\d{4})\b", "DMnameY"),
    (r"\b([a-zA-Z]{3,})\s+(\d{1,2}),?\s+(\d{4})\b", "MnameDY"),
]

# Month name mapping for date normalization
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

# Time pattern - matches clock times like "07:32 PM" or "19:32:05"
TIME_PATTERN = r"\b(\d{1,2}):(\d{2})(?::\d{2})?\s*([AaPp][Mm])?\b"

# Key symbols used to identify currency amounts
RUPEE_MARKERS = ["₹", "rs", "inr", "r5", "ks", "1nr", "rs.", "ks."]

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

# Setup folder directories
for folder in [INBOX_DIR, OCR_TEXT_DIR, DONE_DIR, NOT_PAYMENT_DIR, FAILED_DIR]:
    os.makedirs(folder, exist_ok=True)

# ---------------------------------------------------------------------
# PARSING UTILITY FUNCTIONS
# ---------------------------------------------------------------------

def extract_amount(lines: list) -> float | None:
    """
    Scans the OCR lines for currency values. 
    Heuristically scores numbers based on proximity to rupee markers.
    """
    candidates = []
    
    for idx, line in enumerate(lines):
        line_lower = line.lower()
        
        # 1. Match rupee-like symbols directly followed/preceded by numbers
        # Handles digits with optional commas and decimals
        pattern = r"(?:[₹\u20B9]|rs\.?|inr|r5|ks|1nr)\s*([\d,]+(?:\.\d{2})?)"
        for m in re.finditer(pattern, line_lower):
            val_str = m.group(1).replace(",", "")
            try:
                val = float(val_str)
                # Ignore very long numeric values that are likely transaction/account IDs
                if val_str.isdigit() and len(val_str) >= 8:
                    continue
                if val > 0:
                    candidates.append({"val": val, "score": 100, "line_idx": idx})
            except ValueError:
                pass
                
        # 2. Extract general numbers and check for proximity to rupee markers
        num_pattern = r"\b\d{1,3}(?:,\d+)*(?:\.\d{2})?\b"
        has_rupee_on_line = any(marker in line_lower for marker in RUPEE_MARKERS)
        
        for m in re.finditer(num_pattern, line_lower):
            val_str = m.group(0).replace(",", "")
            try:
                val = float(val_str)
                if val_str.isdigit() and len(val_str) >= 8:
                    continue
                if val <= 0:
                    continue
                    
                # Skip duplicate entries from the previous direct match
                if any(abs(c["val"] - val) < 0.001 and c["line_idx"] == idx for c in candidates):
                    continue
                
                score = 0
                if has_rupee_on_line:
                    score = 50
                else:
                    # Check preceding and succeeding lines for rupee markers
                    prev_line = lines[idx-1].lower() if idx > 0 else ""
                    next_line = lines[idx+1].lower() if idx < len(lines)-1 else ""
                    if any(marker in prev_line for marker in RUPEE_MARKERS) or any(marker in next_line for marker in RUPEE_MARKERS):
                        score = 20
                    else:
                        # Fallback for plain decimals
                        if "." in m.group(0):
                            score = 5
                
                if score > 0:
                    candidates.append({"val": val, "score": score, "line_idx": idx})
            except ValueError:
                pass

    if not candidates:
        return None

    # Sort candidates by:
    # 1. Best heuristic score (descending)
    # 2. Value as a tie-breaker (descending - prefer largest value if scores are equal)
    candidates.sort(key=lambda x: (x["score"], x["val"]), reverse=True)
    return candidates[0]["val"]


def extract_txn_id(lines: list) -> tuple[str | None, str | None]:
    """
    Extracts transaction reference or UTR.
    UTR-labeled IDs take preference. Records type: "UTR" or "TransactionID".
    Handles cases where OCR splits the label and ID into separate lines.
    """
    cleaned_lines = [l.strip() for l in lines]
    
    # Define regexes for same-line matches (matching label + separators + alphanumeric ID)
    utr_pattern_same = r"\b(?:utr|ref|reference)(?:\s*(?:no\.?|num\.?|number))?[:\.\-\s]+([a-zA-Z0-9]{6,})\b"
    txid_pattern_same = r"\b(?:transaction|txn|order|payment)(?:\s*(?:id|no\.?|num\.?|number))?[:\.\-\s]+([a-zA-Z0-9]{6,})\b"
    
    # Define regexes for checking label-only lines (for split-line ID detection)
    utr_label_only = r"\b(?:utr|ref|reference)(?:\s*(?:no\.?|num\.?|number))?[:\.\-\s]*$"
    txid_label_only = r"\b(?:transaction|txn|order|payment)(?:\s*(?:id|no\.?|num\.?|number))?[:\.\-\s]*$"

    # 1. Check for UTR preference (highest priority)
    for idx, line in enumerate(cleaned_lines):
        line_lower = line.lower()
        
        # Same line match
        match = re.search(utr_pattern_same, line_lower)
        if match:
            # Extract from original line to preserve case
            val = line[match.start(1):match.end(1)].strip()
            return val, "UTR"
            
        # Split-line match (label on current line, ID on next line)
        if re.search(utr_label_only, line_lower):
            if idx + 1 < len(cleaned_lines):
                next_line = cleaned_lines[idx+1]
                if re.match(r"^[a-zA-Z0-9]{6,}$", next_line):
                    return next_line, "UTR"

    # 2. Fallback to TransactionID
    for idx, line in enumerate(cleaned_lines):
        line_lower = line.lower()
        
        # Same line match
        match = re.search(txid_pattern_same, line_lower)
        if match:
            val = line[match.start(1):match.end(1)].strip()
            return val, "TransactionID"
            
        # Split-line match
        if re.search(txid_label_only, line_lower):
            if idx + 1 < len(cleaned_lines):
                next_line = cleaned_lines[idx+1]
                if re.match(r"^[a-zA-Z0-9]{6,}$", next_line):
                    return next_line, "TransactionID"

    return None, None


def extract_payee_name(lines: list) -> str | None:
    """
    Extracts name matching payee triggers. Strips UPI handles and accounts.
    Allows OCR name splits to the next line.
    """
    cleaned_lines = [l.strip() for l in lines]
    
    for idx, line in enumerate(cleaned_lines):
        line_lower = line.lower()
        for trigger in PAYEE_TRIGGERS:
            pattern = rf"\b{re.escape(trigger.lower())}\b[:\.\-\s]*(.*)"
            match = re.search(pattern, line_lower)
            if match:
                name_part = line[match.start(1):match.end(1)].strip()
                
                # If name is split to the next line
                if not name_part or len(name_part) < 2:
                    if idx + 1 < len(cleaned_lines):
                        name_part = cleaned_lines[idx+1]
                
                if name_part and len(name_part) >= 2:
                    # Strip UPI handle strings
                    name_part = re.sub(r'@[a-zA-Z0-9]+', '', name_part)
                    
                    # Strip Account numbers and fragments
                    name_part = re.sub(r'(?i)\b(?:a/c|acc|account|ac)\s*(?:no\.?)?\s*[\*xX\d]+', '', name_part)
                    name_part = re.sub(r'(?i)\bxx+\d+\b', '', name_part)
                    name_part = re.sub(r'(?i)\b\*\*+\d+\b', '', name_part)
                    
                    # Clean trailing formatting marks
                    name_part = re.sub(r'\s+', ' ', name_part).strip(" -:.,")
                    
                    if len(name_part) >= 2:
                        return name_part
                        
    return None


def parse_date_to_iso(date_str: str) -> str | None:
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
                d = int(day)
                m = int(month)
                y = int(year)
                # Quick bounds validation
                if 1 <= d <= 31 and 1 <= m <= 12 and 1000 <= y <= 9999:
                    return f"{y:04d}-{m:02d}-{d:02d}"
            except ValueError:
                pass
    return None


def extract_date(lines: list) -> str | None:
    """Finds date and formats as ISO YYYY-MM-DD."""
    for line in lines:
        # Handles timestamps containing "on"
        if " on " in line.lower():
            parts = line.lower().split(" on ")
            res = parse_date_to_iso(parts[1])
            if res:
                return res
        res = parse_date_to_iso(line)
        if res:
            return res
    return None


def extract_time(lines: list) -> str | None:
    """Finds a clock time on the screenshot and formats it as 24-hour HH:MM. Best-effort only."""
    for line in lines:
        match = re.search(TIME_PATTERN, line)
        if match:
            hour = int(match.group(1))
            minute = int(match.group(2))
            ampm = match.group(3)
            if not (0 <= minute <= 59):
                continue
            if ampm:
                if not (1 <= hour <= 12):
                    continue
                ampm = ampm.lower()
                if ampm == "pm" and hour != 12:
                    hour += 12
                elif ampm == "am" and hour == 12:
                    hour = 0
            elif not (0 <= hour <= 23):
                continue
            return f"{hour:02d}:{minute:02d}"
    return None


def extract_app(lines: list) -> str | None:
    """Identifies the UPI app brand name."""
    for line in lines:
        line_lower = line.lower()
        for app_name, keywords in APP_BRANDS.items():
            for kw in keywords:
                if kw in line_lower:
                    return app_name
    return None


def parse_sender_from_filename(filename: str) -> str:
    """Extracts the telegram sender name out of the standard filename format."""
    base = os.path.basename(filename)
    name_without_ext, _ = os.path.splitext(base)
    parts = name_without_ext.split("_")
    if len(parts) >= 5:
        # Sender username starts at 5th element
        return "_".join(parts[4:])
    return "unknown"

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
            # File is corrupt or in the wrong encoding (e.g. hand-edited in Notepad).
            # Move it aside instead of erroring on every poll forever.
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


CSV_FIELDNAMES = [
    "Date", "Time", "App", "Name", "Amount", "TxnID", "TxnIDType",
    "SourceFile", "OCRFile", "Sender", "ProcessedAt", "Verified", "Flags"
]


def _try_write_row_once(row_dict: dict) -> str:
    """
    Attempts a single write to transactions.csv.
    Returns "written", "duplicate" (TxnID already present), or "locked" (file busy, e.g. open in Excel).
    """
    try:
        file_exists = os.path.exists(CSV_FILE)

        # Check for duplicate TxnID in the existing sheet (never check empty TxnID)
        if file_exists and row_dict["TxnID"]:
            with open(CSV_FILE, "r", newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames and "TxnID" in reader.fieldnames:
                    for row in reader:
                        if row.get("TxnID") == row_dict["TxnID"]:
                            logger.info(f"Duplicate transaction reference '{row_dict['TxnID']}' found in CSV. Skipping row addition.")
                            return "duplicate"

        # Write to CSV with utf-8-sig (Excel-ready BOM)
        with open(CSV_FILE, "a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
            if not file_exists or os.path.getsize(CSV_FILE) == 0:
                writer.writeheader()
            writer.writerow(row_dict)
        return "written"

    except PermissionError:
        return "locked"


def write_row_to_csv(row_dict: dict) -> str:
    """
    Appends a transaction row to transactions.csv safely.
    Retries briefly in case the lock is momentary; if the file stays locked
    (e.g. someone has it open in Excel), returns "locked" so the caller can
    queue the row instead of losing it or crashing.
    """
    max_retries = 3
    retry_delay = 1.5

    for attempt in range(max_retries):
        result = _try_write_row_once(row_dict)
        if result != "locked":
            return result
        logger.warning(f"CSV file '{CSV_FILE}' is locked (open in Excel?). Retry {attempt+1}/{max_retries} in {retry_delay}s...")
        time.sleep(retry_delay)

    return "locked"


# ---------------------------------------------------------------------
# PENDING WRITES QUEUE (so a locked CSV never loses or crashes a row)
# ---------------------------------------------------------------------

def load_pending_writes() -> list:
    """Loads rows that couldn't be written yet because the CSV was locked."""
    if os.path.exists(PENDING_WRITES_FILE):
        try:
            with open(PENDING_WRITES_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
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
    try:
        with open(PENDING_WRITES_FILE, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
    except Exception as e:
        logger.error(f"Error saving '{PENDING_WRITES_FILE}': {e}")


def queue_pending_write(row_dict: dict):
    """Called when the CSV is locked. Keeps the row safe until it can be written."""
    pending = load_pending_writes()
    pending.append(row_dict)
    save_pending_writes(pending)
    logger.warning(
        f"transactions.csv is busy (likely open in Excel) - queued row for '{row_dict.get('SourceFile')}'. "
        f"It will be written automatically once the file is free, no data lost."
    )


def flush_pending_writes():
    """Called every poll tick. Tries to drain any queued rows into the CSV."""
    pending = load_pending_writes()
    if not pending:
        return

    still_pending = []
    for idx, row in enumerate(pending):
        result = _try_write_row_once(row)
        if result == "locked":
            # CSV is still locked - no point hammering it again this tick.
            still_pending.extend(pending[idx:])
            break
        else:
            logger.info(f"Flushed queued row for '{row.get('SourceFile')}' ({result}).")
            if result == "written":
                notify_telegram_success(row)

    if len(still_pending) != len(pending):
        save_pending_writes(still_pending)
    if still_pending:
        logger.info(f"{len(still_pending)} row(s) still waiting for transactions.csv to be free.")


# ---------------------------------------------------------------------
# TELEGRAM CONFIRMATION MESSAGE
# ---------------------------------------------------------------------

def load_telegram_settings():
    """Reads the bot token and reply chat id from config.ini. Returns (token, chat_id) or (None, None)."""
    if not os.path.exists(CONFIG_FILE):
        return None, None
    cfg = configparser.ConfigParser()
    try:
        cfg.read(CONFIG_FILE)
        token = cfg.get("telegram", "token", fallback="").strip()
        allowed = cfg.get("telegram", "allowed_chats", fallback="").strip()
        chat_id = allowed.split(",")[0].strip() if allowed else ""
        if token and chat_id:
            return token, chat_id
    except Exception as e:
        logger.error(f"Could not read Telegram settings from '{CONFIG_FILE}': {e}")
    return None, None


TELEGRAM_TOKEN, TELEGRAM_CHAT_ID = load_telegram_settings()


def notify_telegram_success(row_dict: dict):
    """Sends a short confirmation back to the Telegram group once a row is actually recorded."""
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return

    text = (
        "Payment recorded\n"
        f"Sender: {row_dict.get('Sender') or '-'}\n"
        f"Paid to: {row_dict.get('Name') or '-'}\n"
        f"Amount: Rs {row_dict.get('Amount') or '-'}\n"
        f"Date: {row_dict.get('Date') or '-'} {row_dict.get('Time') or ''}\n"
        f"Txn ID: {row_dict.get('TxnID') or '-'}"
    )
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        data = urllib.parse.urlencode({"chat_id": TELEGRAM_CHAT_ID, "text": text}).encode("utf-8")
        req = urllib.request.Request(url, data=data, method="POST")
        with urllib.request.urlopen(req, timeout=10) as resp:
            resp.read()
    except Exception as e:
        # Never let a Telegram hiccup break OCR processing - the row is already safely on disk.
        logger.warning(f"Could not send Telegram confirmation message: {e}")

# ---------------------------------------------------------------------
# MAIN PIPELINE WORKER
# ---------------------------------------------------------------------

def process_image(filepath: str, ocr_engine) -> bool:
    """
    Processes a single screenshot image:
    1. Runs PaddleOCR.
    2. Writes raw text output to ocr_text/.
    3. Evaluates if the screenshot is a payment transaction.
    4. Extracts transaction attributes.
    5. Appends record to CSV ledger.
    6. Moves source file to done/ or not_payment/.
    """
    filename = os.path.basename(filepath)
    stem, _ = os.path.splitext(filename)
    
    logger.info(f"Processing image: {filename}")
    
    # 1. Run PaddleOCR — must use absolute path; PaddleOCR 3.x rejects relative paths
    abs_filepath = os.path.abspath(filepath)
    result = ocr_engine.predict(input=abs_filepath)
    ocr_lines = []
    for page in result:
        if "rec_texts" in page:
            ocr_lines.extend([text for text in page["rec_texts"]])
            
    # 2. Always write raw OCR text to debugging file
    ocr_text_filename = f"{stem}.txt"
    ocr_text_path = os.path.join(OCR_TEXT_DIR, ocr_text_filename)
    with open(ocr_text_path, "w", encoding="utf-8") as f:
        for line in ocr_lines:
            f.write(f"{line}\n")
    logger.info(f"Saved raw OCR text to {ocr_text_path}")

    # 3. Extract transaction details
    amount_val = extract_amount(ocr_lines)
    txnid_val, txnid_type = extract_txn_id(ocr_lines)
    
    # Check: require BOTH amount AND transaction reference to qualify as a payment
    if amount_val is None or txnid_val is None:
        logger.info(f"Image '{filename}' judged not to be a payment transaction (Amount={amount_val}, TxnID={txnid_val}).")
        # Move image to not_payment folder
        shutil.move(filepath, os.path.join(NOT_PAYMENT_DIR, filename))
        save_processed_image(filename)
        return True
        
    # Extract remaining details
    payee_val = extract_payee_name(ocr_lines)
    date_val = extract_date(ocr_lines)
    time_val = extract_time(ocr_lines)
    app_val = extract_app(ocr_lines)

    # Construct audit check flags
    flags = []
    if not date_val:
        flags.append("missing_date")
    if not payee_val:
        flags.append("missing_name")
    if not app_val:
        flags.append("missing_app")
    if amount_val > HIGH_VALUE_THRESHOLD:
        flags.append("high_value")

    row_dict = {
        "Date": date_val or "",
        "Time": time_val or "",
        "App": app_val or "",
        "Name": payee_val or "",
        "Amount": f"{amount_val:.2f}",
        "TxnID": txnid_val,
        "TxnIDType": txnid_type or "",
        "SourceFile": filename,
        "OCRFile": ocr_text_filename,
        "Sender": parse_sender_from_filename(filename),
        "ProcessedAt": datetime.now().isoformat(),
        "Verified": "No",
        "Flags": ";".join(flags)
    }

    # 4. Safely write transaction entry to CSV (retries briefly, then queues if still locked)
    write_result = write_row_to_csv(row_dict)

    if write_result == "locked":
        queue_pending_write(row_dict)
    elif write_result == "written":
        notify_telegram_success(row_dict)
        logger.info(f"Successfully processed and archived: {filename}")
    else:  # "duplicate"
        logger.info(f"Skipped writing duplicate row for image '{filename}'.")

    # 5. Move image to done/ - OCR succeeded, so the expensive work is done either way,
    # even if the CSV write itself is still queued.
    shutil.move(filepath, os.path.join(DONE_DIR, filename))
    save_processed_image(filename)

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
    # Resolve paddle version for logs
    try:
        import paddle
        import paddleocr
        logger.info(f"PaddlePaddle version: {paddle.__version__}")
        logger.info(f"PaddleOCR version: {paddleocr.__version__}")
    except Exception as e:
        logger.warning(f"Could not print engine versions: {e}")
        
    # Instantiate OCR Engine once
    ocr_engine = PaddleOCR(
        lang="en",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )
    logger.info("PaddleOCR engine loaded and ready.")
    
    # Store file sizes between ticks to confirm size-stability
    # maps: filename -> last_seen_size
    file_sizes = {}
    
    logger.info(f"Monitoring '{INBOX_DIR}' for incoming images every {POLL_INTERVAL} seconds. Press Ctrl+C to stop.")
    
    try:
        while True:
            # Retry any rows that couldn't be written earlier because the CSV was locked
            flush_pending_writes()

            processed_set = load_processed_images()

            # Scan files inside inbox directory
            files = []
            try:
                files = os.listdir(INBOX_DIR)
            except Exception as e:
                logger.error(f"Error listing directory '{INBOX_DIR}': {e}")
                
            # Filter eligible formats
            valid_exts = (".jpg", ".jpeg", ".png", ".webp")
            current_eligible_files = []
            
            for file in files:
                file_lower = file.lower()
                # Skip active downloads
                if file_lower.endswith(".part"):
                    continue
                if file_lower.endswith(valid_exts):
                    current_eligible_files.append(file)
                    
            # Prune tracking dict of files no longer in inbox
            for tracked_file in list(file_sizes.keys()):
                if tracked_file not in current_eligible_files:
                    del file_sizes[tracked_file]
                    
            # Process stable files
            for file in current_eligible_files:
                filepath = os.path.join(INBOX_DIR, file)
                
                # Check for skipped duplicates from previous cycles
                if file in processed_set:
                    logger.info(f"File '{file}' already in processed.json. Moving from inbox to done...")
                    try:
                        shutil.move(filepath, os.path.join(DONE_DIR, file))
                    except Exception as e:
                        logger.error(f"Error moving already processed file '{file}': {e}")
                    continue
                
                # Verify size stability over two checks
                try:
                    current_size = os.path.getsize(filepath)
                except Exception as e:
                    logger.warning(f"Could not get size for '{file}': {e}")
                    continue
                    
                if file not in file_sizes:
                    # First check seen
                    file_sizes[file] = current_size
                    logger.info(f"New file detected: '{file}' (Size: {current_size} bytes). Verifying stability...")
                    continue
                else:
                    # Compare with size from last check
                    last_size = file_sizes[file]
                    if current_size != last_size:
                        # Size is still changing (actively downloading/writing)
                        file_sizes[file] = current_size
                        logger.info(f"File '{file}' size changed from {last_size} to {current_size}. Waiting...")
                        continue
                    else:
                        # Size is stable. Clean tracking and execute
                        del file_sizes[file]
                        
                # Proceed to process image
                try:
                    process_image(filepath, ocr_engine)
                except Exception as pe:
                    logger.exception(f"Unhandled crash processing file '{file}': {pe}")
                    # Move to failed directory on error
                    try:
                        failed_filepath = os.path.join(FAILED_DIR, file)
                        shutil.move(filepath, failed_filepath)
                        
                        # Save traceback logs
                        stem, _ = os.path.splitext(file)
                        err_log_filename = f"{stem}_error.txt"
                        with open(os.path.join(FAILED_DIR, err_log_filename), "w", encoding="utf-8") as f:
                            f.write(traceback.format_exc())
                        logger.error(f"Archived crashed file to {failed_filepath} and logged traceback.")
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
