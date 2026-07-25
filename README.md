# PayTrack — Telegram Ingestion & OCR Ledger Pipeline

This system automates the ingestion and parsing of UPI payment screenshots for chartered accountancy firms, transforming images into a verified spreadsheet ledger (`transactions.csv`). The parser is app-independent: it works across PhonePe, Google Pay, Paytm, BHIM, Amazon Pay, CRED UPI, SuperMoney, Navi, WhatsApp Pay, and any future UPI app, by matching *semantic labels* (e.g. "Paid to", "UTR", "Transaction ID") rather than any single app's fixed screen layout.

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
  llm_output/            <- Raw Ollama LLM responses + merge/rejection audit trail, one <stem>.json per image the fallback was consulted for
  done/                  <- Successfully processed screenshots
  not_payment/           <- Screenshots with no amount + reference (TxnID/UTR/Ref#) pair (filtered out)
  failed/                <- Images that crashed during processing, plus `<stem>_error.txt` trace logs
  _preprocess_tmp/        <- Transient enhanced-image copies used only during OCR; auto-cleaned per image
  transactions.csv       <- Unified Excel-ready ledger (UTF-8 with BOM format)
  processed.json         <- Set of already processed filenames to prevent duplication
  pending_writes.json    <- Rows waiting because transactions.csv was locked (open in Excel) - auto-flushed
  telegram_bot.lock      <- Exists only while telegram_bot.py is running (blocks a second copy)
  watch_ocr.lock         <- Exists only while watch_ocr.py is running (blocks a second copy)
  telegram_log.txt       <- Rolling log file for the Telegram bot
  ocr_log.txt            <- Rolling log file for the OCR watchdog
  config.ini             <- Config file containing Bot Token, whitelisted chat IDs, and the Ollama toggle
  telegram_bot.py        <- Telegram bot script
  watch_ocr.py           <- OCR watchdog pipeline script (rules parser + Ollama LLM fallback integration)
  llm_extract.py          <- Self-contained Ollama client/schema/prompt module for the LLM fallback (see section 4)
  evaluate_llm.py         <- Rules-only vs LLM-only vs hybrid accuracy comparison over tests/fixtures/ (see section 4)
  test_one.py            <- Debug utility to run parsing rules on a single image file
  test_watch_ocr.py      <- Unit tests for the parsing engine (python -m unittest test_watch_ocr.py -v)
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
3. **Important (First Run Check)**: On the very first run, PaddleOCR downloads its lightweight inference model files to `C:\Users\<Username>\.paddlex\`. This now also includes small document-orientation and text-line-orientation classifier models (used to auto-correct rotated screenshots), so the first-run download is slightly larger than before (still well under 100 MB). This requires internet access *once*. Once downloaded, the script runs entirely offline.
4. **Image preprocessing**: before OCR, each screenshot is conditionally deskewed, contrast-normalized (CLAHE - helps both dark-mode and light-mode receipts), denoised, and sharpened - but only when the image's own metrics (blur, brightness, contrast) indicate it will actually help. A crisp, well-lit screenshot is passed straight to OCR unchanged, so this adds negligible latency in the common case. This uses OpenCV (`opencv-python`, `numpy`), already installed on this workspace.
5. **OCR language**: defaults to English (`lang = en`), which is what virtually all UPI apps use for on-screen field *labels* ("Paid to", "UTR", etc.) regardless of device locale — that's what the semantic-alias matching in `watch_ocr.py` relies on. Receiver names/remarks in another script (Hindi, Tamil, Telugu, Kannada, Malayalam, ...) are still accepted correctly since name validation is Unicode-aware, not Latin-only. If your receipts are dominantly in a non-English script, set it explicitly in `config.ini`:
   ```ini
   [ocr]
   lang = hi
   ```
   PaddleOCR binds one recognition model per language per engine instance, so a single run can't mix multiple non-Latin scripts (e.g. Hindi + Tamil) in one pass — pick the dominant one for your deployment. See `load_ocr_settings()` in `watch_ocr.py` for the full explanation.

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

This uses plain templated text. PaddleOCR only converts pixels to text (it doesn't "decide" anything); every field (amount, name, date, time, app, transaction ID, UTR, bank, status, etc.) is pulled out by matching semantic label *aliases* (e.g. "Paid to" / "Sent to" / "Beneficiary" all mean the same thing) defined in the configuration block at the top of `watch_ocr.py`, with a confidence score attached to every match. A field is only written if it clears a minimum confidence threshold — otherwise it's recorded as `Unknown` rather than guessed, and a warning is logged. **This rules pipeline always runs first and always wins when it produces a validated result** — see section 4 for the optional local LLM fallback that only ever fills in what the rules genuinely couldn't. The confirmation message is only sent for a genuinely new row — not for rejected non-payment images, and not for duplicate transactions.

If the message doesn't arrive, the row is still safely recorded in the CSV — the confirmation is a courtesy, never a requirement for the ledger to be correct.

---

## How to Customize Parsing Patterns

If a UPI app (existing or brand new) shows a field under wording the parser doesn't recognize yet, you add a keyword — you don't rewrite logic. **All alias lists live in a clearly labeled configuration block at the top of `watch_ocr.py`.** Because matching is semantic (label-based) rather than tied to any one app's screen layout, this is normally the *only* change needed to support a new app or a redesigned receipt screen.

### 1. Adding a New Payee Trigger Phrase
If a new phrasing is introduced for the recipient's name, add it to `PAYEE_STRONG_TRIGGERS` (safe to split across two OCR lines) or `PAYEE_WEAK_TRIGGERS` (single ambiguous words, same-line match only) at the top of `watch_ocr.py`:
```python
PAYEE_STRONG_TRIGGERS = [
    "paid to",
    "sent to",
    ...
    "new payment trigger phrase",  # Add here!
]
```

### 1b. Adding Aliases for Other Fields
The same pattern applies to every other field - just add a keyword to its alias list:
- `TRANSACTION_ID_LABEL_ALIASES` / `UTR_LABEL_ALIASES` — kept strictly separate on purpose (see "Transaction ID vs UTR" below). Add a new label to whichever one it actually is; never add the same wording to both.
- `UPI_ID_LABEL_ALIASES`, `BANK_NAME_LABEL_ALIASES`, `SENDER_BANK_LABEL_ALIASES`, `PAYMENT_METHOD_LABEL_ALIASES`, `REMARKS_LABEL_ALIASES`, `STATUS_KEYWORDS`, `APP_BRANDS`.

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

### 3. Transaction ID vs UTR — Why They're Never Copied
`TxnID` and `UTR` are matched from completely separate alias lists (`TRANSACTION_ID_LABEL_ALIASES` vs `UTR_LABEL_ALIASES`) and never fall back to each other. If a receipt only shows a UTR and no explicit "Transaction ID" label, the `TxnID` column is `Unknown` — it is never filled in from the UTR value. This is deliberate: the two are different bank-side identifiers and conflating them was a past bug. A screenshot still counts as a valid payment as long as *any one* of TxnID / UTR / ReferenceNumber is found alongside an amount.

---

## Production-Hardening Details

A few extra safeguards worth knowing about when reading logs or debugging an unusual result:

- **Duplicate OCR detections**: overlapping detection boxes sometimes make PaddleOCR report the same physical text twice. `deduplicate_ocr_lines()` collapses same-text detections that are at (near-)identical positions or adjacent in detection order down to the single highest-confidence copy, before any field extraction runs — so a label/value can never be matched twice from one physical line. Genuinely repeated content at different positions on the receipt (e.g. the amount shown twice) is left alone.
- **Amount disambiguation**: when a receipt shows several money figures (cashback, GST, processing fee, wallet/available balance, the actual paid amount), lines mentioning `cashback`, `reward`, `balance`, `processing fee`, `gst`, `discount`, etc. are excluded outright, and lines with `Paid` / `Amount Paid` / `Sent` / `Debited` wording are boosted so the real transaction amount wins even when a bigger balance figure is also on screen.
- **Timestamp priority & noise rejection**: the device status-bar clock is never used (see `is_probable_status_bar_line`), and lines that look like chat/notification/gallery UI (`forwarded`, `delivered`, `seen`, `screenshot`, ...) are excluded from date/time extraction too — only the receipt's own "Payment Completed" → "Paid On" → "Transaction Time" → "Receipt" timestamp (in that priority order) is used.
- **Receiver/Bank/UPI ID cross-validation**: the receiver name can never end up being a UPI ID, a long ID-shaped token, an app brand name, or an amount that got misread as a name. Bank names are matched two ways — an explicit "Bank Name:" label, or (since real bank names are usually written as "`<Name>` Bank", e.g. "HDFC Bank", with "Bank" as a *suffix* not a label) a whole standalone line ending in "Bank". Receiver Bank, Sender Bank, and App Name are always three separate alias lists, never conflated.
- **UPI ID format validation**: only a plausible `local@handle` VPA shape is accepted — URLs and full email addresses (dotted domains like `gmail.com`) are explicitly rejected, even when the OCR line is truncated or a fallback unlabeled scan is used.
- **Transaction ID / UTR format validation**: both must be 6-30 alphanumeric characters and not an obvious placeholder (`000000000000`, `XXXXXXXXXX`) - format-invalid matches are discarded to `Unknown`, never repaired or guessed. The one narrow exception is UTR-specific: since a UTR is canonically exactly 12 digits, a small, logged correction for characters OCR commonly confuses with digits (`O↔0`, `I↔1`, `S↔5`, `B↔8`, `G↔6`) is applied *only* when it resolves the value to a clean 12-digit number — this is disambiguating pixels OCR already saw, never inventing new ones, and it's never applied to Transaction ID (letters are legitimately part of those formats).
- **Multiple receipts in one screenshot**: if a status phrase or an ID label (Transaction ID / UTR) appears twice, that's a strong signal two receipts are stacked in one image (e.g. a gallery collage). Rather than guess how to split or merge fields between them, the row is written with a `multiple_receipts_detected` flag in the `Flags` column so an accountant reviews it.
- **Final traceability check**: as a last-resort safety net, every finalized text field (name, bank, UPI ID, status, IDs, etc.) is checked against the raw OCR text before being written — if a value somehow isn't traceable to real OCR text, it's discarded to `Unknown` and logged as an error. This should never fire in normal operation; it exists purely to guarantee nothing is ever hallucinated even if a future code change introduces a bug.

### Unit Tests
`test_watch_ocr.py` exercises the parsing engine directly (no PaddleOCR/model download needed - it builds the same `OCRLine` objects a real OCR pass would produce) and covers all nine required apps, missing TxnID/missing UTR, cropped/partial/near-empty OCR, cashback and multi-amount disambiguation, timestamp priority vs chat/status-bar noise, receiver/bank/UPI ID validation, the OCR digit-confusion correction, duplicate-detection merging, and multi-receipt detection. Run it with:
```cmd
.\venv\Scripts\python.exe -m unittest test_watch_ocr.py -v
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
   * **RAW OCR LINES**: Every line of text the computer extracted, with status-bar, promotional/cashback, and duplicate-detection lines flagged as excluded/merged.
   * A notice if the screenshot looks like it contains **multiple stacked receipts**.
   * **PARSED FIELDS**: Date, Time, App, Receiver Name, UPI ID, Amount, Currency, Transaction ID, UTR, Reference Number, Bank Name, Sender Bank, Status, Payment Method, Remarks — each either a verified value or `Unknown`.
   * **IS PAYMENT?**: Whether it qualifies as a payment transaction (requires an amount plus at least one of Transaction ID / UTR / Reference Number).

Low-confidence fields that got discarded to `Unknown` are also logged as warnings in `ocr_log.txt` (and on the console when run via `test_one.py`), so you can see exactly what was found but rejected, and why.

Use the raw lines output to fine-tune the alias lists in `watch_ocr.py` without restarting the full watchdog.

---

## Running, Stopping, and Restarting (Full Control)

Both programs are independent. You always start/stop them separately.

**To start:** Double-click `start_bot.bat` and `start_ocr.bat`. Two console windows open — leave them running in the background.

**To stop:** Click into the console window and press `Ctrl+C`. Both scripts shut down cleanly and finish whatever they were doing first — it is always safe to stop, nothing is left half-written.

**To restart:** Just double-click the `.bat` file again after stopping. It will pick up exactly where it left off — it remembers which images were already processed (`processed.json`) and never re-runs OCR on them.

**If you accidentally double-click a `.bat` file a second time while it's already running:** the new copy will refuse to start and print `already running (PID ...)`, then close itself. This is intentional — it stops the exact "two engines running at once" problem this project had before. If a program crashed hard and left a stale lock file behind, the next start automatically detects the old process is gone and clears it for you — you don't need to do anything.

**If `transactions.csv` is open in Excel when a new screenshot arrives:** the OCR still runs and the image still gets filed into `done/`. Only the write to the CSV is delayed — it's saved to `pending_writes.json` and gets written automatically (with your Telegram confirmation message) the moment you close Excel. Nothing is lost, nothing crashes.

---

## 3. Direction-Aware Sender/Receiver Resolution & Identity Config

The Telegram confirmation message's `Sender`/`Receiver` are resolved separately from the CSV `Name` column (which stays the counterparty, unchanged). A receipt's **direction** — incoming or outgoing — is detected first from its own label wording (`Received from`, `Credited to`, `Paid to`, `Debited from`, ...; see `INCOMING_DIRECTION_MARKERS`/`OUTGOING_DIRECTION_MARKERS` in `watch_ocr.py`), then Sender/Receiver are assigned from the anchor that's actually correct for that direction — never a fixed trigger order that silently assumes every receipt is outgoing. This is recorded as a new `Direction` column (`In`/`Out`/`Unknown`) in `transactions.csv`.

### Configuring the firm/device owner's identity

`Credited to`/`Received in` on an incoming receipt usually shows the device owner's own UPI handle, not a name (e.g. `GPay • srinithyanyapathi12@oksbi`). Rather than guess a display name from the handle's characters (which would be a fabricated value reaching the ledger), add it to `config.ini`:

```ini
[identity]
; one line per handle the owner uses, mapped to the display name to show instead
srinithyanyapathi12@oksbi = Srinithya Nyapathi
```

A matched handle is substituted in the Telegram message only (never in the CSV `Name`/`UPIID` columns) and always flagged `identity_from_config` in the `Flags` column, since this is the one place a value the parser itself didn't produce is allowed into the display. An unconfigured handle is used exactly as extracted — never a guessed name.

### CSV schema v2

`transactions.csv` gained four columns: `SenderUPIID` (the payer's own handle, when shown — distinct from `UPIID`, which is always the counterparty's), `Direction`, `CountsAsPayment` (`No` for incoming rows, `Yes` otherwise — incoming transactions are still recorded for visibility but should be excluded from outgoing-payment totals in Excel/Power BI), and `SchemaVersion` (bumped to `2`). Existing rows in `transactions.csv` are **not** modified automatically — they simply predate these columns. Run `.\venv\Scripts\python.exe regenerate_from_done.py` to regenerate every row from `done/`'s saved `ocr_text/` under the new schema into `transactions_regenerated.csv` (never overwrites `transactions.csv` directly) and get a report of every `TxnID`/`UTR`/`Direction` that would change plus any duplicate `TxnID` only visible once regenerated — review the diff before replacing the live file.

---

## 4. Local LLM Fallback (Ollama)

**The rules parser above is the primary path and is never bypassed.** For the receipt layouts it hasn't seen yet — a promo banner amount, a status-bar battery percentage, a branding header or button label mistaken for a payee, an app brand mistaken for an identity — a local, fully offline LLM (via [Ollama](https://ollama.com)) can optionally step in to fill in *only* the specific fields the rules left `Unknown` or flagged as shaky. It never runs on every image, never replaces a value the rules already validated, and every value it contributes must independently pass the exact same "does this literally appear in the OCR text" traceability guard the rules pipeline is held to (see `_verify_traceable`/`_is_amount_traceable` in `watch_ocr.py`, reused as-is for LLM output).

**Zero cost, fully offline, zero client-data risk.** Ollama runs entirely on this PC. Nothing is sent anywhere except the raw OCR *text* (never the image) to the local Ollama server on `localhost`. After the one-time model download, no internet access is used or required.

### A. Installing Ollama and pulling a model

1. Install Ollama for Windows: `winget install --id=Ollama.Ollama -e` (or download from [ollama.com](https://ollama.com)). The installer also registers Ollama to start automatically and serve on `http://localhost:11434`.
2. Pull a model — sized to the machine's **total** RAM, not whatever happens to be free at the moment (this machine also runs PaddleOCR and the Telegram bot concurrently):
   - ~8 GB+ total RAM, no GPU: `qwen2.5:1.5b` (recommended default — see below for why)
   - Machines with more headroom (16 GB+, or a CUDA GPU): `qwen2.5:3b` or `qwen2.5:7b` will be noticeably more accurate
   ```cmd
   ollama pull qwen2.5:1.5b
   ```
   **Why `1.5b` is the default here:** on an 8 GB total-RAM office PC with PaddleOCR and the bot also resident in memory, `7b` (≈4.7 GB just for weights) risks swapping/OOM and runs 30–90s+ per image on CPU-only inference (no CUDA GPU on this deployment). `1.5b` leaves real headroom and responds in single-digit seconds. If `evaluate_llm.py` (below) shows the accuracy isn't good enough in practice, `3b` is the next step up — re-run the evaluation before and after switching to confirm it's actually an improvement, not just a guess.
3. Add `[ollama]` to `config.ini` (already present in this deployment):
   ```ini
   [ollama]
   enabled = true
   model = qwen2.5:1.5b
   host = http://localhost:11434
   timeout_seconds = 60
   ```
4. Verify the server responds: open `http://localhost:11434` in a browser, or run `ollama list` to confirm the model is pulled.

### B. The `enabled` toggle — disabling the fallback

Set `enabled = false` in `config.ini`'s `[ollama]` section (no restart of `watch_ocr.py` required — this is read fresh on every image, the same way `[telegram]` settings are) to fully disable the fallback. The pipeline immediately reverts to exactly its rules-only behavior — nothing else changes. Turn this off if:
- The office PC is under heavy load and OCR throughput matters more than the last few percent of field recovery.
- Ollama isn't installed/running at all (the pipeline already degrades to rules-only automatically in this case too, logging it once — but setting `enabled = false` avoids the repeated connection-attempt overhead).
- You want to rule out the LLM fallback while debugging a parsing issue.

If Ollama is not installed, not running, or the configured model isn't pulled, the pipeline **continues working exactly as it does today** — this is logged once (not once per image) and never crashes the watcher or drops a row.

### C. What gets recorded

- `ExtractionMethod` column in `transactions.csv`: `rules` (LLM never needed), `hybrid` (LLM supplemented some fields), or `llm` (the row's Amount specifically required the fallback).
- `Flags` column gains `<field>_resolved_by_llm` for every field the fallback actually supplied (e.g. `name_resolved_by_llm`), plus `llm_timeout` / `llm_invalid_response` when the fallback was consulted but produced nothing usable.
- `llm_output/<stem>.json`: the raw model response, what was merged, and what was rejected by the traceability guard, for every image the fallback was consulted for — the audit trail alongside `ocr_text/`.

### D. Evaluating accuracy — `evaluate_llm.py`

Run `.\venv\Scripts\python.exe evaluate_llm.py` (requires Ollama running) to compare **rules-only**, **LLM-only**, and **hybrid** modes over the entire `tests/fixtures/` real-OCR corpus, with per-field accuracy broken down by app, fallback trigger rate, recovery rate, rejection rate, and mean latency. Hybrid should never score lower than rules-only on any field — if it does, that's a signal to tighten the prompt or reconsider the model size, not to ship it.

### E. Tests never touch the real model

`test_watch_ocr.py` mocks the Ollama client throughout (`OllamaFallbackUnitTests`, `LlmHybridFixtureTests`) — no test ever starts a real model, touches the network, or calls `notify_telegram_success()` (this deployment has a live bot token in `config.ini`). The full suite also passes unchanged with `enabled = false`.

---

## 5. Windows Task Scheduler Setup (Autostart on Logon)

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
