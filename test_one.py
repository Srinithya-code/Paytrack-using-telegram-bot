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
        
    print(f"Loading PaddleOCR engine...")
    ocr = PaddleOCR(
        lang="en",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )
    
    print(f"Running OCR on '{image_path}'...")
    result = ocr.predict(input=os.path.abspath(image_path))
    
    lines = []
    for page in result:
        if "rec_texts" in page:
            lines.extend([text for text in page["rec_texts"]])
            
    print("\n" + "="*50)
    print("RAW OCR LINES:")
    print("="*50)
    for idx, line in enumerate(lines):
        print(f"{idx+1:02d}: {line}")
    print("="*50)
    
    # Run watch_ocr parsing functions
    amount = watch_ocr.extract_amount(lines)
    txnid, txn_type = watch_ocr.extract_txn_id(lines)
    payee = watch_ocr.extract_payee_name(lines)
    date = watch_ocr.extract_date(lines)
    time_val = watch_ocr.extract_time(lines)
    app = watch_ocr.extract_app(lines)

    print("\n" + "="*50)
    print("PARSED FIELDS:")
    print("="*50)
    print(f"Date (ISO):       {date or '[Not Found]'}")
    print(f"Time:             {time_val or '[Not Found]'}")
    print(f"App:              {app or '[Not Found]'}")
    print(f"Payee Name:       {payee or '[Not Found]'}")
    print(f"Amount:           {f'{amount:.2f}' if amount is not None else '[Not Found]'}")
    print(f"Transaction ID:   {txnid or '[Not Found]'} ({txn_type or 'N/A'})")
    print("="*50)
    
    is_payment = (amount is not None and txnid is not None)
    print(f"Is Payment?       {'YES' if is_payment else 'NO (Will be moved to not_payment/)'}")
    print("="*50)

if __name__ == "__main__":
    main()
