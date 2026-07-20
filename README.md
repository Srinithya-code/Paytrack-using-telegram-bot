# PayTrack — Telegram Ingestion & OCR Ledger Pipeline

This system automates the ingestion and parsing of payment screenshots (PhonePe, GPay, Paytm, BHIM, etc.) for chartered accountancy firms, transforming images into a verified spreadsheet ledger (`transactions.csv`).

The system consists of two independent programs running as background tasks on Windows:
1. **Telegram Ingestion Bot (`telegram_bot.py`)**: Polls Telegram and downloads incoming screenshots into `inbox/`.
2. **OCR Parsing Pipeline (`watch_ocr.py`)**: Watches `inbox/`, reads screenshots using PaddleOCR, extracts transaction details, and appends them to `transactions.csv`.

---

## Directory Structure

```
C:\Users\hp\Documents\Projects\PayTrack\
  venv/                  <- Virtual environment with python-telegram-bot & PaddleOCR
  inbox/                 <- Folder where screenshots arrive (bot writes, OCR watchdog reads)
  ocr_text/              <- Raw text output from PaddleOCR (.txt files) for debugging
  done/                  <- Successfully processed screenshots
  not_payment/           <- Screenshots that did not contain amount/TxnID pairs (filtered out)
  failed/                <- Images that crashed during processing, plus `<stem>_error.txt` trace logs
  transactions.csv       <- Unified Excel-ready ledger (UTF-8 with BOM format)
  processed.json         <- Set of already processed filenames to prevent duplication
  pending_writes.json    <- Rows waiting because transactions.csv was locked (open in Excel) - auto-flushed
  telegram_bot.lock      <- Exists only while telegram_bot.py is running (blocks a second copy)
  watch_ocr.lock         <- Exists only while watch_ocr.py is running (blocks a second copy)
  telegram_log.txt       <- Rolling log file for the Telegram bot
  ocr_log.txt            <- Rolling log file for the OCR watchdog
  config.ini             <- Config file containing Bot Token and whitelisted chat IDs
  telegram_bot.py        <- Telegram bot script
  watch_ocr.py           <- OCR watchdog pipeline script
  test_one.py            <- Debug utility to run parsing rules on a single image file
  start_bot.bat          <- Launcher script for the Telegram bot
  start_ocr.bat          <- Launcher script for the OCR watchdog
```

---

## 1. Telegram Ingestion Bot Setup & Configuration

### A. Telegram Bot Setup
1. Search for `@BotFather` on Telegram and start a chat.
2. Send `/newbot` and follow instructions to name the bot and choose a username (e.g. `@ppkg_paytrack_bot`).
3. Copy the API Token provided.
4. **Disable Privacy Mode** (so the bot can read all group images):
   - Send `/setprivacy` to `@BotFather`.
   - Select your bot.
   - Choose **Disable**.
5. Add the bot to your private group (e.g. **PPKG Payments**):
   - Construct this link in your browser: `https://t.me/<your_bot_username>?startgroup=true`
   - Open it, choose your group, and confirm. Make sure the bot has reading/sending permissions.

### B. Discovering the Chat ID & Whitelisting
1. Edit `config.ini` and set `token` under `[telegram]`. Leave `allowed_chats` blank or set to a dummy value:
   ```ini
   [telegram]
   token = YOUR_API_TOKEN_HERE
   allowed_chats = 
   ```
2. Start the bot manually by double-clicking `start_bot.bat`.
3. In your Telegram group, send the command `/id`.
4. The bot will respond with the group's numeric ID (e.g., `7303804225` or `-1002345678901`).
5. Paste this ID into `config.ini`:
   ```ini
   allowed_chats = 7303804225
   ```
6. Restart the bot.

---

## 2. OCR Watch Pipeline Setup

### A. Installation & Initial Model Download
The OCR pipeline utilizes PaddlePaddle (CPU build) and PaddleOCR.
1. Make sure Python 3.11 is active in `venv`.
2. Install the libraries (already installed on this workspace):
   ```cmd
   .\venv\Scripts\python.exe -m pip install paddlepaddle paddleocr
   ```
3. **Important (First Run Check)**: On the very first run, PaddleOCR downloads its lightweight inference model files (approx. 20–30 MB) to `C:\Users\<Username>\.paddlex\`. This requires internet access *once*. Once downloaded, the script runs entirely offline.

### B. Launching the Watchdog
Double-click `start_ocr.bat` or run it from a Command Prompt:
```cmd
C:\Users\hp\Documents\Projects\PayTrack\start_ocr.bat
```
The script polls `inbox/` every 5 seconds. It checks for file size stability to ensure files are fully written before reading them.

### C. Telegram Confirmation Messages
Once a screenshot is successfully read and its row is written to `transactions.csv`, the bot automatically sends a short confirmation back into the Telegram group:

```
Payment recorded
Sender: karnam
Paid to: John Doe
Amount: Rs 500.00
Date: 2026-07-20 19:32
Txn ID: 402912345678
```

This uses plain templated text — no AI/LLM is involved anywhere in this pipeline. PaddleOCR only converts pixels to text (it doesn't "decide" anything); every field (amount, name, date, time, app, transaction ID) is pulled out using the fixed regex rules in the configuration block at the top of `watch_ocr.py`. The confirmation message is only sent for a genuinely new row — not for rejected non-payment images, and not for duplicate transactions.

If the message doesn't arrive, the row is still safely recorded in the CSV — the confirmation is a courtesy, never a requirement for the ledger to be correct.

---

## How to Customize Parsing Patterns

If a mobile app (PhonePe, GPay, Paytm, BHIM) updates its payment receipt screen, you can update the matching rules. **All rules are in a clearly labeled configuration block at the top of `watch_ocr.py`**.

### 1. Adding a New Payee Trigger Phrase
If a new phrasing is introduced for the recipient's name, add it to `PAYEE_TRIGGERS` at the top of `watch_ocr.py`:
```python
PAYEE_TRIGGERS = [
    "Paid to",
    "Sent to",
    "To",
    "Payment to",
    "Transferred to",
    "Paid",
    "New Payment Trigger Words", # Add here!
]
```

### 2. Adding a New Date Pattern
Dates are standardized to `YYYY-MM-DD`. If a new app format appears, define a regex and its matching type in `DATE_PATTERNS`.
- The regex must return group variables.
- Type keys indicate order: `"YMD"`, `"DMY"`, `"DMnameY"`, or `"MnameDY"`.

Example: To match `20-Oct-2026`:
1. Add to `DATE_PATTERNS`:
   ```python
   DATE_PATTERNS = [
       # ...
       (r"\b(\d{1,2})-([a-zA-Z]{3,})-(\d{4})\b", "DMnameY"),
   ]
   ```

---

## Debugging Parser Rules with `test_one.py`

When a screenshot fails to parse or extracts incorrect fields, you can debug it instantly:

1. Copy the problematic screenshot to your computer (e.g. `C:\PayTrack\debug_test.jpg`).
2. Run the `test_one.py` script:
   ```cmd
   .\venv\Scripts\python.exe test_one.py debug_test.jpg
   ```
3. The script will output:
   * **RAW OCR LINES**: Every line of text the computer extracted.
   * **PARSED FIELDS**: The exact values for Date, App, Payee, Amount, and UTR/Transaction ID.
   * **IS PAYMENT?**: Whether it qualifies as a payment transaction (requires both amount and transaction ID).

Use the raw lines output to fine-tune your regexes in `watch_ocr.py` without restarting the full watchdog.

---

## Running, Stopping, and Restarting (Full Control)

Both programs are independent. You always start/stop them separately.

**To start:** Double-click `start_bot.bat` and `start_ocr.bat`. Two console windows open — leave them running in the background.

**To stop:** Click into the console window and press `Ctrl+C`. Both scripts shut down cleanly and finish whatever they were doing first — it is always safe to stop, nothing is left half-written.

**To restart:** Just double-click the `.bat` file again after stopping. It will pick up exactly where it left off — it remembers which images were already processed (`processed.json`) and never re-runs OCR on them.

**If you accidentally double-click a `.bat` file a second time while it's already running:** the new copy will refuse to start and print `already running (PID ...)`, then close itself. This is intentional — it stops the exact "two engines running at once" problem this project had before. If a program crashed hard and left a stale lock file behind, the next start automatically detects the old process is gone and clears it for you — you don't need to do anything.

**If `transactions.csv` is open in Excel when a new screenshot arrives:** the OCR still runs and the image still gets filed into `done/`. Only the write to the CSV is delayed — it's saved to `pending_writes.json` and gets written automatically (with your Telegram confirmation message) the moment you close Excel. Nothing is lost, nothing crashes.

---

## 3. Windows Task Scheduler Setup (Autostart on Logon)

To ensure both the bot and the OCR pipeline run continuously and auto-restart on computer boot/crash:

1. Open **Task Scheduler** on Windows.
2. Click **Create Basic Task** in the Actions panel.
3. Name it (e.g., `PayTrack Bot Launcher`), trigger it **When I log on**, and select action **Start a program**.
4. Set **Program/script** to `C:\Users\hp\Documents\Projects\PayTrack\start_bot.bat` and **Start in** to `C:\Users\hp\Documents\Projects\PayTrack`. Click Finish.
5. Create a second task named `PayTrack OCR Launcher` referencing `C:\Users\hp\Documents\Projects\PayTrack\start_ocr.bat`.

   **Important:** get the "Start in" field right — the `.bat` files now hard-code the project path internally too, so a wrong "Start in" folder is no longer able to silently launch the wrong Python interpreter (this was the exact cause of a past bug where two duplicate copies of each program ended up running at once). But it's still good practice to set it correctly.
6. Open the properties of each task to configure restart-on-failure:
   - On the **Settings** tab:
     * Check **If the task fails, restart every:** and set to `1 minute`.
     * Set **Attempt to restart up to:** to `999` times.
     * Uncheck **Stop the task if it runs longer than**.
   - On the **Conditions** tab, uncheck **Start the task only if the computer is on AC power**.
