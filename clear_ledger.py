import os
import csv
import openpyxl

CSV_FILE = "transactions.csv"
EXCEL_FILE = "transactions.xlsx"
HEADERS = ["S.No", "Date", "Time", "Receiver", "Sender", "Amount", "Transaction ID"]

# 1. Clear CSV
try:
    with open(CSV_FILE, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(HEADERS)
    print(f"Successfully cleared and initialized {CSV_FILE}")
except PermissionError:
    print(f"ERROR: Permission denied on {CSV_FILE}. Please close Excel / Power BI and run this script again.")
except Exception as e:
    print(f"ERROR: Could not write to {CSV_FILE}: {e}")

# 2. Clear Excel
try:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "transactions"
    ws.append(HEADERS)
    wb.save(EXCEL_FILE)
    print(f"Successfully cleared and initialized {EXCEL_FILE}")
except PermissionError:
    print(f"ERROR: Permission denied on {EXCEL_FILE}. Please close Excel / Power BI and run this script again.")
except Exception as e:
    print(f"ERROR: Could not write to {EXCEL_FILE}: {e}")

# 3. Clean up cache and queue files
for state_file in ["pending_writes.json", "processed.json", "processed_hashes.json"]:
    if os.path.exists(state_file):
        try:
            os.remove(state_file)
            print(f"Cleared cache/queue file: {state_file}")
        except Exception as e:
            print(f"Could not remove {state_file}: {e}")
