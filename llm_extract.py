"""
Local LLM fallback for UPI receipt field extraction (see watch_ocr.py's Ollama
integration in process_image()). Self-contained: the Ollama client, the output
schema, the prompt, and all error handling live here.

Boundary: this module never decides whether a value is trustworthy - it only asks
the model and returns what came back, schema-validated and nothing more.
Traceability verification against the real OCR text happens in watch_ocr.py,
reusing the exact guard (_verify_traceable / _is_amount_traceable) the rules
pipeline already trusts - the same value can never be "safe" in one place and
"unsafe" in the other. Design principle: the LLM supplies understanding, the
guard supplies truth - this module is deliberately the "understanding" half only.

Runs entirely offline against a local Ollama server (see README's Ollama section)
- no image, and no client payment data of any kind, ever leaves the office PC.
"""
import configparser
import logging
import os
import time

from pydantic import BaseModel, ValidationError

logger = logging.getLogger("watch_ocr")

CONFIG_FILE = "config.ini"

try:
    import httpx
    import ollama
    OLLAMA_LIBRARY_AVAILABLE = True
except ImportError:
    OLLAMA_LIBRARY_AVAILABLE = False


class ReceiptFields(BaseModel):
    """
    Every field optional, every field a string - parsing/type-conversion (amount to
    float, date/time to canonical form) happens afterwards in Python, never in the
    model. Schema-constrained generation (see extract_fields_via_llm's `format=`
    argument) makes a malformed JSON *shape* mechanically impossible; it says
    nothing about whether the *values* are real, which is exactly what the
    traceability guard in watch_ocr.py exists to check.
    """
    amount: str | None = None          # digits only, e.g. "1,975" or "250" - never the currency symbol
    currency: str | None = None
    payer_name: str | None = None
    payee_name: str | None = None
    payer_upi_id: str | None = None
    payee_upi_id: str | None = None
    date: str | None = None
    time: str | None = None
    transaction_id: str | None = None
    utr: str | None = None
    app: str | None = None
    status: str | None = None
    direction: str | None = None       # "outgoing" | "incoming"
    bank_name: str | None = None


class OllamaSettings:
    __slots__ = ("enabled", "model", "host", "timeout_seconds")

    def __init__(self, enabled: bool, model: str, host: str, timeout_seconds: int):
        self.enabled = enabled
        self.model = model
        self.host = host
        self.timeout_seconds = timeout_seconds


_DEFAULT_MODEL = "qwen2.5:1.5b"
_DEFAULT_HOST = "http://localhost:11434"
_DEFAULT_TIMEOUT = 60


def load_ollama_settings(config_file: str = CONFIG_FILE) -> OllamaSettings:
    """
    Mirrors watch_ocr.py's load_ocr_settings()/load_telegram_settings() pattern: a
    missing file, missing [ollama] section, or unreadable config all fail closed to
    enabled=False - the fallback is only ever active when explicitly turned on, never
    by omission.
    """
    defaults = OllamaSettings(enabled=False, model=_DEFAULT_MODEL, host=_DEFAULT_HOST, timeout_seconds=_DEFAULT_TIMEOUT)
    if not os.path.exists(config_file):
        return defaults
    cfg = configparser.ConfigParser()
    try:
        cfg.read(config_file)
        if not cfg.has_section("ollama"):
            return defaults
        return OllamaSettings(
            enabled=cfg.getboolean("ollama", "enabled", fallback=False),
            model=cfg.get("ollama", "model", fallback=defaults.model).strip() or defaults.model,
            host=cfg.get("ollama", "host", fallback=defaults.host).strip() or defaults.host,
            timeout_seconds=cfg.getint("ollama", "timeout_seconds", fallback=defaults.timeout_seconds),
        )
    except Exception as e:
        logger.error(f"Could not read Ollama settings from '{config_file}': {e}")
        return defaults


# One worked example, inline in the system prompt - measurably improves consistency
# on the exact edge cases this project keeps hitting: UI chrome mistaken for a value,
# a button mistaken for a party name, an app brand mistaken for an identity.
_WORKED_EXAMPLE_OCR = """9:41
82
4G
Paid to Ramesh Kumar
₹250
Pay again
Completed
14 Jun 2026, 6:05 pm
Union Bank of India
UPI transaction ID
884215907341
Google Pay • ramesh.kumar99@okhdfcbank
Having issues?
Share"""

_WORKED_EXAMPLE_JSON = """{
  "amount": "250",
  "currency": "₹",
  "payer_name": null,
  "payee_name": "Ramesh Kumar",
  "payer_upi_id": null,
  "payee_upi_id": "ramesh.kumar99@okhdfcbank",
  "date": "14 Jun 2026",
  "time": "6:05 pm",
  "transaction_id": "884215907341",
  "utr": null,
  "app": "Google Pay",
  "status": "Completed",
  "direction": "outgoing",
  "bank_name": "Union Bank of India"
}"""

SYSTEM_PROMPT = f"""You extract structured fields from raw OCR text of an Indian UPI payment receipt screenshot.

The input is raw OCR text from a UPI payment receipt screenshot. Lines may be out of order, split across two lines, merged together, or garbled by OCR misreads.

Copy values exactly as they appear in the text. Do not reformat, normalise, translate, abbreviate, or correct anything - copy the literal characters.

MOST IMPORTANT RULE: if a field is not present in the text, return null for it. Never infer, never guess, never construct a plausible value. A missing field is always correct; a guessed field is never acceptable. If you are not certain a value is really in the text, return null.

Ignore phone UI chrome - it is never a receipt value: the status-bar clock, battery percentage, signal bars, network indicators (4G/5G/LTE), Wi-Fi labels.

Ignore buttons and actions - they are never a party name or a value: "Pay again", "Send Again", "View History", "Share Receipt", "Split Expense", "Activate Now", "Having issues?", "Share".

Ignore promotional content - it is never part of the actual transaction: cashback offers, reward banners, spending-limit notices ("payments up to ₹5,000"), app branding headers ("Paid securely on").

Transaction ID and UTR are different fields and must never be copied into one another. If only a UTR is present, transaction_id is null, and vice versa. A "Google transaction ID" label is never the transaction_id field - treat it as a distinct identifier and, if the text does not separately give a real transaction ID or UTR, leave those fields null.

"<App Brand> • <identity>" (or "<App Brand> - <identity>", "<App Brand>: <identity>", any separator) means the brand issued or displays that identity - the identity after the separator is the value (a name or a UPI handle); the brand name itself (Google Pay, GPay, PhonePe, Paytm, BHIM, CRED, Navi, ...) is never a person's name or a value in its own right.

Direction: "Paid to" / "Sent to" / "Debited from" describe an OUTGOING payment - the receipt owner is the payer. "Received from" / "Credited to" describe an INCOMING payment - the receipt owner is the payee. Set direction to "outgoing" or "incoming" accordingly, or null if genuinely unclear.

Dates in this text are day-first (Indian format): "07-10-2020" means 7 October 2020, not July 10th. Copy the date exactly as printed - do not reorder or reformat it.

amount is the numeric value only, exactly as printed (e.g. "1,975" or "250.00") - never include a currency symbol or code in it; put that in the separate currency field instead.

Return only JSON matching the given schema. No commentary, no explanation, no markdown formatting - just the JSON object.

Example:

OCR TEXT:
{_WORKED_EXAMPLE_OCR}

CORRECT OUTPUT:
{_WORKED_EXAMPLE_JSON}
"""


class LlmExtractionResult:
    """
    error is None on success, otherwise one of: "disabled", "library_missing",
    "unreachable", "timeout", "model_not_found", "response_error", "invalid_schema".
    fields is a plain dict (ReceiptFields.model_dump()) on success, else None.
    """
    __slots__ = ("fields", "raw_response", "error", "latency_seconds")

    def __init__(self, fields: dict = None, raw_response: str = None, error: str = None, latency_seconds: float = 0.0):
        self.fields = fields
        self.raw_response = raw_response
        self.error = error
        self.latency_seconds = latency_seconds

    @property
    def ok(self) -> bool:
        return self.error is None and self.fields is not None


_client_cache = {}


def _get_client(settings: OllamaSettings):
    """One Ollama client reused for the process lifetime (see Part 6/README) - a new
    httpx connection pool per image would be wasteful on a modest office PC."""
    key = (settings.host, settings.timeout_seconds)
    if key not in _client_cache:
        _client_cache[key] = ollama.Client(host=settings.host, timeout=settings.timeout_seconds)
    return _client_cache[key]


def reset_client_cache():
    """Test-only hook - lets tests inject a mock client per-settings without leaking
    a real client across test cases."""
    _client_cache.clear()


def is_ollama_reachable(settings: OllamaSettings) -> bool:
    """Cheap reachability probe - used to log the 'not installed/not running' case
    once per run rather than once per image (see watch_ocr.py's LLM integration)."""
    if not OLLAMA_LIBRARY_AVAILABLE:
        return False
    try:
        r = httpx.get(settings.host, timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def extract_fields_via_llm(ocr_text: str, settings: OllamaSettings) -> LlmExtractionResult:
    """
    Sends OCR TEXT (never the image) to the local Ollama model and returns
    schema-validated fields, or an error code describing why nothing usable came
    back. Retries exactly once on a schema-invalid response (Part 2); every other
    failure mode (unreachable, timeout, model missing) fails immediately without
    retrying - a connection that isn't there won't be there a second time, and
    retrying it would only cost the office PC's limited RAM/CPU budget for nothing
    (see Part 6).

    Caller's responsibility, deliberately not this module's: deciding whether any
    returned value is actually trustworthy (traceability against the OCR text -
    see watch_ocr.py) and whether/how to merge it into the rules result.
    """
    if not settings.enabled:
        return LlmExtractionResult(error="disabled")
    if not OLLAMA_LIBRARY_AVAILABLE:
        return LlmExtractionResult(error="library_missing")

    client = _get_client(settings)
    start = time.time()
    last_raw = None
    attempts = 2  # one try + one retry on schema-invalid output only

    for attempt in range(1, attempts + 1):
        try:
            response = client.chat(
                model=settings.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"OCR TEXT:\n{ocr_text}\n\nReturn only JSON, no commentary."},
                ],
                format=ReceiptFields.model_json_schema(),
                options={"temperature": 0},
            )
        except ollama.ResponseError as e:
            status = getattr(e, "status_code", None)
            if status == 404 or "not found" in str(e).lower():
                logger.error(
                    f"Ollama model '{settings.model}' is not pulled locally - run: "
                    f"ollama pull {settings.model}"
                )
                return LlmExtractionResult(error="model_not_found", latency_seconds=time.time() - start)
            logger.warning(f"Ollama returned an error response: {e}")
            return LlmExtractionResult(error="response_error", latency_seconds=time.time() - start)
        except httpx.TimeoutException:
            return LlmExtractionResult(error="timeout", latency_seconds=time.time() - start)
        except (ConnectionError, httpx.ConnectError):
            return LlmExtractionResult(error="unreachable", latency_seconds=time.time() - start)
        except Exception as e:
            logger.warning(f"Unexpected error calling Ollama: {e}")
            return LlmExtractionResult(error="unreachable", latency_seconds=time.time() - start)

        last_raw = response.message.content
        try:
            parsed = ReceiptFields.model_validate_json(last_raw)
            return LlmExtractionResult(
                fields=parsed.model_dump(), raw_response=last_raw, latency_seconds=time.time() - start
            )
        except ValidationError as e:
            logger.warning(f"Ollama response failed schema validation (attempt {attempt}/{attempts}): {e}")
            continue

    return LlmExtractionResult(error="invalid_schema", raw_response=last_raw, latency_seconds=time.time() - start)
