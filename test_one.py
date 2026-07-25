import os
import sys
# pyrefly: ignore [missing-import]
from paddleocr import PaddleOCR

# Ensure we can import watch_ocr from the current directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import watch_ocr

def main():
    if len(sys.argv) < 2:
        print("Usage: python test_one.py <path_to_image>")
        sys.exit(1)

    image_path = sys.argv[1]
    if not os.path.exists(image_path):
        print(f"Error: File '{image_path}' not found.")
        sys.exit(1)

    print(f"Loading PaddleOCR engine (lang='{watch_ocr.OCR_LANG}' - set [ocr] lang in config.ini to change)...")
    ocr = PaddleOCR(
        lang=watch_ocr.OCR_LANG,
        use_doc_orientation_classify=True,
        use_doc_unwarping=False,
        use_textline_orientation=True,
    )

    print(f"Preprocessing '{image_path}'...")
    ocr_input_path, img_meta = watch_ocr.preprocess_image(image_path)
    if ocr_input_path != os.path.abspath(image_path):
        print(f"(preprocessing changed the image - enhanced copy used for OCR: {ocr_input_path})")

    print(f"Running OCR...")
    result = ocr.predict(input=os.path.abspath(ocr_input_path), text_rec_score_thresh=0.5)
    raw_lines = watch_ocr.build_ocr_lines(result, img_meta.get("height"))

    # Clean up the transient preprocessed copy, if one was created
    if ocr_input_path != os.path.abspath(image_path) and os.path.exists(ocr_input_path):
        os.remove(ocr_input_path)

    if len(raw_lines) <= 3:
        print(f"(only {len(raw_lines)} OCR line(s) detected - possibly a cropped/partial screenshot)")

    ocr_lines = watch_ocr.deduplicate_ocr_lines(raw_lines)
    dedupe_kept_idx = {line.index for line in ocr_lines}

    print("\n" + "=" * 60)
    print("RAW OCR LINES (status-bar/promo-noise/duplicate lines marked):")
    print("=" * 60)
    for line in raw_lines:
        marker = ""
        if watch_ocr.is_probable_status_bar_line(line):
            marker = "  [status-bar - excluded]"
        elif watch_ocr.PROMO_NOISE_RE.search(line.text):
            marker = "  [promo noise - excluded]"
        elif line.index not in dedupe_kept_idx:
            marker = "  [duplicate detection - merged]"
        print(f"{line.index+1:02d}: {line.text}{marker}")
    print("=" * 60)

    if watch_ocr.detect_multiple_receipts(ocr_lines):
        print("\n*** Multiple payment receipts may be present in this screenshot - fields below could belong to different receipts. ***")

    fields = watch_ocr.parse_transaction_fields(ocr_lines, os.path.basename(image_path))
    amount_val = fields.pop("_amount_val")

    print("\n" + "=" * 60)
    print("PARSED FIELDS:")
    print("=" * 60)
    print(f"Date:              {fields['Date']}")
    print(f"Time:              {fields['Time']}")
    print(f"App:               {fields['App']}")
    print(f"Receiver Name:     {fields['Name']}")
    print(f"UPI ID:            {fields['UPIID']}")
    print(f"Amount:            {f'{amount_val:.2f}' if amount_val is not None else watch_ocr.UNKNOWN}")
    print(f"Currency:          {fields['Currency']}")
    print(f"Transaction ID:    {fields['TxnID']}")
    print(f"UTR:               {fields['UTR']}")
    print(f"Reference Number:  {fields['ReferenceNumber']}")
    print(f"Bank Name:         {fields['BankName']}")
    print(f"Sender Bank:       {fields['SenderBank']}")
    print(f"Status:            {fields['Status']}")
    print(f"Payment Method:    {fields['PaymentMethod']}")
    print(f"Remarks:           {fields['Remarks']}")
    print("=" * 60)

    has_reference = fields["TxnID"] != watch_ocr.UNKNOWN or fields["UTR"] != watch_ocr.UNKNOWN or fields["ReferenceNumber"] != watch_ocr.UNKNOWN
    is_payment = amount_val is not None and has_reference
    print(f"Is Payment?        {'YES' if is_payment else 'NO (Will be moved to not_payment/)'}")
    print("=" * 60)

if __name__ == "__main__":
    main()
