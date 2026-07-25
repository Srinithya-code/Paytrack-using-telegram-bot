import os
import sys
import re
import atexit
import subprocess
import logging
from logging.handlers import RotatingFileHandler
import configparser
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes

import telegram_notify

LOCK_FILE = "telegram_bot.lock"  # prevents two copies of this program running at once

# 1. Fail fast on bad setup (config.ini missing or token empty)
CONFIG_FILE = "config.ini"
if not os.path.exists(CONFIG_FILE):
    print(f"Error: Configuration file '{CONFIG_FILE}' is missing.", file=sys.stderr)
    sys.exit(1)

config = configparser.ConfigParser()
try:
    config.read(CONFIG_FILE)
except Exception as e:
    print(f"Error reading '{CONFIG_FILE}': {e}", file=sys.stderr)
    sys.exit(1)

if not config.has_section("telegram"):
    print("Error: [telegram] section missing in config.ini", file=sys.stderr)
    sys.exit(1)

BOT_TOKEN = config.get("telegram", "token", fallback="").strip()
if not BOT_TOKEN:
    print("Error: token is empty or missing in config.ini", file=sys.stderr)
    sys.exit(1)

# Parse allowed chat IDs
ALLOWED_CHATS = []
allowed_chats_str = config.get("telegram", "allowed_chats", fallback="").strip()
if allowed_chats_str:
    for x in allowed_chats_str.split(","):
        x = x.strip()
        if x:
            try:
                ALLOWED_CHATS.append(int(x))
            except ValueError:
                print(f"Warning: '{x}' is not a valid integer chat ID and was skipped.", file=sys.stderr)

# 2. Configure logging to both console and telegram_log.txt
# Set up a rolling log with Max 5MB size, keeping 3 backups.
log_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

file_handler = RotatingFileHandler("telegram_log.txt", maxBytes=5*1024*1024, backupCount=3, encoding="utf-8")
file_handler.setFormatter(log_formatter)

console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(log_formatter)

logging.basicConfig(
    level=logging.INFO,
    handlers=[file_handler, console_handler]
)

# Quieten noisy third-party loggers
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("telegram").setLevel(logging.WARNING)

logger = logging.getLogger("telegram_bot")
logger.info("Initializing Telegram bot...")

# Ensure inbox directory exists
INBOX_DIR = "inbox"
os.makedirs(INBOX_DIR, exist_ok=True)

# 3. Welcome and ID command handlers
WELCOME_MESSAGE = (
    "👋 Welcome to Payment Tracker.\n\n"
    "Upload only transaction screenshots from:\n\n"
    "• PhonePe\n"
    "• Google Pay\n"
    "• Paytm\n\n"
    "Supported:\n"
    "• Paid\n"
    "• Received\n"
    "• Credited\n"
    "• Money Sent\n"
    "• Money Received\n\n"
    "Unsupported:\n"
    "• Home Screen\n"
    "• QR Scanner\n"
    "• Payment History\n"
    "• Advertisements\n"
    "• Bank Statements\n\n"
    "After uploading, your transaction will automatically be extracted and saved."
)

SENT_WELCOME_CHATS = set()

async def start_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Sends the welcome message once per session when starting the bot."""
    if not update.message:
        return
    chat_id = update.effective_chat.id
    if chat_id not in ALLOWED_CHATS:
        logger.warning(f"Discarding /start command from unauthorized chat_id={chat_id}")
        return
    if chat_id not in SENT_WELCOME_CHATS:
        await update.message.reply_text(WELCOME_MESSAGE)
        SENT_WELCOME_CHATS.add(chat_id)
        logger.info(f"Sent welcome message to chat_id={chat_id}")

async def id_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Replies with the current chat ID so it can be discovered during setup."""
    if not update.message:
        return
    chat_id = update.effective_chat.id
    logger.info(f"Received /id command from chat_id={chat_id}")
    await update.message.reply_text(f"This chat ID is: {chat_id}")


# 4. Message handler for photos and documents
async def message_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Processes incoming messages. Filters by allowed chats, downloads files atomically."""
    if not update.message:
        return

    chat_id = update.effective_chat.id

    # Restrict to approved chats
    if chat_id not in ALLOWED_CHATS:
        logger.warning(f"Discarding message from unauthorized chat_id={chat_id}")
        return

    message = update.message

    # Identify if photo or valid document
    original_ext = ".jpg"

    try:
        if message.photo:
            original_ext = ".jpg"
        elif message.document:
            doc = message.document
            # Accept documents that are uncompressed screenshots
            if doc.mime_type in ["image/jpeg", "image/png", "image/webp"]:
                # Keep original file extension if available, otherwise fallback based on mime_type
                orig_name = doc.file_name or ""
                _, ext = os.path.splitext(orig_name)
                if ext:
                    original_ext = ext.lower()
                else:
                    mime_map = {
                        "image/jpeg": ".jpg",
                        "image/png": ".png",
                        "image/webp": ".webp"
                    }
                    original_ext = mime_map.get(doc.mime_type, ".jpg")
            else:
                # Ignore other document mime types silently
                return
        else:
            # Ignore everything else silently (text, stickers, pdf, etc.)
            return

        # Filename format: TG_YYYYMMDD_HHMMSS_<message_id>_<sender>.<ext>
        # Convert UTC message date to local timezone
        local_date = message.date.astimezone()
        timestamp_str = local_date.strftime("%Y%m%d_%H%M%S")

        # Extract and clean sender name: username -> first_name -> unknown
        sender_raw = "unknown"
        if message.from_user:
            if message.from_user.username:
                sender_raw = message.from_user.username
            elif message.from_user.first_name:
                sender_raw = message.from_user.first_name

        # Strip sender name to alphanumerics only, max 20 chars
        sender_clean = re.sub(r'[^a-zA-Z0-9]', '', sender_raw)
        if not sender_clean:
            sender_clean = "unknown"
        sender_clean = sender_clean[:20]

        filename = f"TG_{timestamp_str}_{message.message_id}_{sender_clean}{original_ext}"
        final_path = os.path.join(INBOX_DIR, filename)

        # Skip duplicates (do not overwrite) - check BEFORE downloading or querying Telegram API
        if os.path.exists(final_path):
            logger.info(f"Skipping duplicate file: {filename} already exists.")
            return

        # Get file details now that we know we need to download it
        if message.photo:
            # message.photo is a list of PhotoSize objects.
            # We always take index -1 to get the largest size for best OCR quality.
            photo_size = message.photo[-1]
            file_to_download = await context.bot.get_file(photo_size.file_id)
        else:
            file_to_download = await context.bot.get_file(message.document.file_id)

        # Atomic write: Download to .part file, then rename to final path when complete.
        part_filename = f"{filename}.part"
        part_path = os.path.join(INBOX_DIR, part_filename)

        logger.info(f"Downloading file as {part_filename}...")
        await file_to_download.download_to_drive(part_path)

        logger.info(f"Renaming {part_filename} to {filename}...")
        os.replace(part_path, final_path)

        logger.info(f"Successfully saved: {filename}")
        try:
            telegram_notify.send_telegram_message(telegram_notify.build_inbox_notification(filename))
        except Exception as notify_err:
            # A notification failure must never affect ingestion - the file is already
            # safely saved in inbox/ regardless (see telegram_notify.send_telegram_message,
            # which already never raises on its own - this is an extra safety net).
            logger.error(f"Failed to send inbox notification for '{filename}': {notify_err}")

    except Exception as e:
        logger.exception(f"Failed to process message {message.message_id}: {e}")
        try:
            await message.reply_text("Download failed. Please resend.")
        except Exception as reply_err:
            logger.error(f"Failed to send failure reply: {reply_err}")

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
    """Refuses to start a second copy of telegram_bot.py. Cleans up stale locks left by a crash."""
    if os.path.exists(LOCK_FILE):
        try:
            with open(LOCK_FILE, "r", encoding="utf-8") as f:
                old_pid = int(f.read().strip())
        except Exception:
            old_pid = None

        if old_pid and _pid_is_running(old_pid):
            logger.critical(
                f"telegram_bot.py is already running (PID {old_pid}). "
                f"Close that window first before starting a new one."
            )
            sys.exit(1)
        else:
            logger.warning("Found a leftover lock file from a previous run that isn't running anymore. Removing it.")
            _release_lock()

    with open(LOCK_FILE, "w", encoding="utf-8") as f:
        f.write(str(os.getpid()))
    atexit.register(_release_lock)


def main() -> None:
    acquire_lock()

    # Build application
    application = ApplicationBuilder().token(BOT_TOKEN).build()

    # Register handlers
    # CommandHandler for '/id' must run before generic message handlers
    application.add_handler(CommandHandler("id", id_handler))
    application.add_handler(CommandHandler("start", start_handler))
    
    # MessageHandler for Photo and Document
    # We filter by photo or document to process them, ignoring others silently
    application.add_handler(MessageHandler(filters.PHOTO | filters.Document.ALL, message_handler))

    logger.info("Bot starting. Press Ctrl+C to stop.")
    # drop_pending_updates=False ensures we process photos sent when the bot was offline.
    application.run_polling(drop_pending_updates=False)

if __name__ == "__main__":
    main()
