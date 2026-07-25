"""
Shared Telegram notification helpers for the PayTrack pipeline.

Used by both watch_ocr.py (done/failed/not_payment status notifications, plus the
existing payment-recorded confirmation) and telegram_bot.py (the inbox-received
notification), so the actual "send a message" mechanics and the message templates for
every outcome exist in exactly one place, sent through exactly one function.

Deliberately lightweight (no PaddleOCR or other heavy imports) so telegram_bot.py can
import it without paying the OCR engine's startup cost.

A Telegram outage must never stop either process - send_telegram_message() never raises;
every failure is logged and swallowed, and callers get a bool back purely for their own
logging, never something they need to act on.
"""
import configparser
import logging
import os
import urllib.request
import urllib.parse
from datetime import datetime

logger = logging.getLogger("telegram_notify")

CONFIG_FILE = "config.ini"


def load_telegram_settings():
    """
    Reads the bot token and reply chat id from config.ini. Returns (token, chat_id) or
    (None, None) if either is missing/unreadable. Read fresh on every call (not cached at
    import time) so a token/chat-id change in config.ini takes effect on the next
    notification without restarting either process.
    """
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


def send_telegram_message(message: str) -> bool:
    """
    Reusable, low-level Telegram sender - every notification in this pipeline (the
    inbox/done/failed/not_payment status cards, and the existing payment-recorded
    confirmation) goes through this one function, wrapped in try/except so a Telegram
    outage or missing configuration never stops the caller. Returns True/False purely for
    logging; the return value is never something a caller needs to branch on.
    """
    token, chat_id = load_telegram_settings()
    if not token or not chat_id:
        logger.debug("Telegram not configured (missing token/chat id) - skipping notification.")
        return False
    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        data = urllib.parse.urlencode({"chat_id": chat_id, "text": message}).encode("utf-8")
        req = urllib.request.Request(url, data=data, method="POST")
        with urllib.request.urlopen(req, timeout=10) as resp:
            resp.read()
        return True
    except Exception as e:
        logger.warning(f"Could not send Telegram notification: {e}")
        return False


def _format_reasons(reasons: list) -> str:
    """Singular "Reason:" for one item, a bulleted "Reasons:" list when there's more than
    one - callers are never required to collapse multiple causes into one vague line."""
    reasons = [r for r in reasons if r]
    if not reasons:
        return "⚠ Reason: Unknown"
    if len(reasons) == 1:
        return f"⚠ Reason: {reasons[0]}"
    return "⚠ Reasons:\n" + "\n".join(f"  • {r}" for r in reasons)


def build_inbox_notification(filename: str, received_at: str = None) -> str:
    """received_at defaults to now (formatted) - overridable so callers/tests can pass a
    fixed timestamp instead of depending on wall-clock time."""
    received_at = received_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return (
        "📥 New Image Received\n\n"
        f"📄 Filename: {filename}\n"
        f"📂 Saved in: inbox\n"
        f"🕒 Time: {received_at}"
    )


def build_done_notification(
    filename: str, amount, receiver, bank, transaction_id, date, time_, ocr_confidence, status
) -> str:
    """
    ocr_confidence is a 0-100 number (or None when no per-line OCR score was available for
    the accepted amount - see watch_ocr.py's _amount_source_line_score) - displayed as
    "N/A" rather than a fabricated percentage. Every other value is displayed exactly as
    already recorded in the CSV row - this function only formats, it never computes or
    re-derives a field.
    """
    confidence_str = f"{ocr_confidence:.0f}%" if ocr_confidence is not None else "N/A"
    return (
        "✅ Payment Processed Successfully\n\n"
        f"📄 Filename: {filename}\n"
        f"📂 Saved in: done\n"
        f"💰 Amount: ₹{amount}\n"
        f"👤 Receiver: {receiver}\n"
        f"🏦 Bank: {bank}\n"
        f"🆔 Transaction ID: {transaction_id}\n"
        f"📅 Date: {date}\n"
        f"🕒 Time: {time_}\n"
        f"📊 OCR Confidence: {confidence_str}\n"
        f"✔ Status: {status}"
    )


def build_failed_notification(filename: str, reasons: list) -> str:
    return (
        "❌ Processing Failed\n\n"
        f"📄 Filename: {filename}\n"
        f"📂 Saved in: failed\n"
        f"{_format_reasons(reasons)}"
    )


def build_not_payment_notification(filename: str, reasons: list) -> str:
    return (
        "🚫 Not a Payment Screenshot\n\n"
        f"📄 Filename: {filename}\n"
        f"📂 Saved in: not_payment\n"
        f"{_format_reasons(reasons)}"
    )
