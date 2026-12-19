"""Deterministic synthetic business document stream for type classification."""

from __future__ import annotations

import random

from .config import DOCUMENTS, TARGET, TEXT_COLUMN
from .text import compute_document_stats

BANKS = {
    "invoice": {
        "labels": ["Invoice No", "Bill To", "Total", "Due Date", "Payment Terms", "Line Items"],
        "parties": ["Acme Corp", "Globex Manufacturing", "Soylent Industries", "Umbrella Ltd"],
        "amounts": ["$1,250.00", "$4,875.50", "$12,000.00", "$842.00"],
        "dates": ["2026-11-03", "12/14/2026", "January 5, 2027"],
        "ids": ["INV-8842", "INV-9011", "#44721"],
        "sentences": [
            "Invoice {id} issued to {party} with a total of {amount} due by {date}.",
            "The {party} billing statement lists {amount} payable under net thirty terms.",
            "Line items include consulting services, licensing fees and applicable taxes.",
            "Please reference invoice {id} on all remittance advice and payments.",
            "A late fee of 1.5% per month applies to balances past the due date.",
        ],
    },
    "receipt": {
        "labels": ["Store", "Date", "Total", "Payment Method", "Items", "Tax"],
        "parties": ["Corner Market", "Northside Pharmacy", "Metro Gas & Go", "Eastside Books"],
        "amounts": ["$27.43", "$112.90", "$5.99", "$341.20"],
        "dates": ["2026-11-02", "11/14/2026", "November 18, 2026"],
        "ids": ["R-5521", "R-6033", "#11908"],
        "sentences": [
            "Purchase from {party} on {date} totaling {amount}, paid by card.",
            "Receipt {id} from {party} includes {amount} in taxable goods.",
            "Items purchased: office supplies, stationery and shipping supplies.",
            "No returns without a valid receipt and original packaging.",
            "The transaction was approved and the copy was emailed to the buyer.",
        ],
    },
    "purchase_order": {
        "labels": ["PO Number", "Vendor", "Ship To", "Item", "Quantity", "Unit Price"],
        "parties": ["Northstar Logistics", "Pinnacle Supplies", "Crestline Distributors"],
        "amounts": ["$8,300.00", "$2,150.00", "$15,400.00"],
        "dates": ["2026-12-01", "12/10/2026", "December 3, 2026"],
        "ids": ["PO-1044", "PO-1129", "#P77301"],
        "sentences": [
            "Purchase order {id} to {party} for {amount} of equipment and supplies.",
            "The PO requests {quantity} units at a unit price of {amount}.",
            "Delivery is expected to the ship-to address before {date}.",
            "All line items must be inspected upon receipt at the warehouse.",
            "Vendor invoices must reference purchase order {id} for payment.",
        ],
    },
    "contract": {
        "labels": ["Parties", "Effective Date", "Term", "Governing Law", "Signature", "Renewal"],
        "parties": ["Acme Corp", "Globex Manufacturing", "Soylent Industries"],
        "amounts": ["$50,000.00", "$120,000.00", "$15,000.00"],
        "dates": ["2027-01-15", "01/20/2027", "January 10, 2027"],
        "ids": ["CT-2026-014", "CT-2026-021"],
        "sentences": [
            "This agreement is between {party} and the undersigned, effective {date}.",
            "The contract term runs for twelve months with automatic renewal.",
            "Disputes are governed by the laws of the State of Delaware.",
            "Either party may terminate with sixty days prior written notice.",
            "Signatures appear below and the document is effective upon execution.",
        ],
    },
    "statement": {
        "labels": ["Statement Date", "Account Number", "Balance Due", "Minimum Payment", "Transaction", "Credit Limit"],
        "parties": ["First City Bank", "Meridian Credit Union", "Harbor National"],
        "amounts": ["$1,842.30", "$415.00", "$3,210.00"],
        "dates": ["2026-11-30", "11/30/2026", "November 28, 2026"],
        "ids": ["ACCT-99214", "ACCT-99305"],
        "sentences": [
            "Account statement {id} for {party} shows a balance due of {amount}.",
            "The statement date is {date} with a minimum payment of {amount}.",
            "Recent transactions include payments, credits and finance charges.",
            "The available credit limit is {amount} and the account remains in good standing.",
            "Please review the statement and report any unauthorized transaction promptly.",
        ],
    },
    "report": {
        "labels": ["Executive Summary", "Findings", "Recommendations", "Appendix", "Prepared By", "Date"],
        "parties": ["Meridian Advisory", "Crestline Analytics", "Northstar Insights"],
        "amounts": ["$2.4M", "$18.5M", "$450K"],
        "dates": ["2026-12-15", "12/15/2026", "December 16, 2026"],
        "ids": ["RP-2026-09", "RP-2026-11"],
        "sentences": [
            "This quarterly report was prepared by {party} on {date}.",
            "The executive summary outlines key findings and operational trends.",
            "Recommendations include cost controls, vendor consolidation and staffing changes.",
            "Appendix A contains the supporting data tables and methodology notes.",
            "The report covers revenue of {amount} across the reporting period.",
        ],
    },
}

TAILS = [
    "Please retain this document with your business records for future reference.",
    "Questions about this document should be directed to the issuing department.",
    "This document is provided for informational purposes and internal review only.",
]
NOISE_RATE = 0.03


def _document(rng: random.Random, doc_type: str) -> str:
    bank = BANKS[doc_type]
    sentences = rng.sample(bank["sentences"], rng.randint(3, 4))
    values = {
        "party": rng.choice(bank["parties"]),
        "amount": rng.choice(bank["amounts"]),
        "date": rng.choice(bank["dates"]),
        "id": rng.choice(bank["ids"]),
        "quantity": rng.choice(["ten", "fifty", "one hundred", "two hundred"]),
    }
    lines = [sentences[0].format(**values)]
    for sentence in sentences[1:]:
        lines.append(sentence.format(**values))
    if rng.random() < 0.4:
        lines.append(rng.choice(TAILS))
    return " ".join(lines)


def _row(rng: random.Random, doc_type: str, index: int) -> dict:
    text = _document(rng, doc_type)
    label = doc_type
    if rng.random() < NOISE_RATE:
        label = rng.choice([candidate for candidate in DOCUMENTS if candidate != doc_type])
    row = {"doc_id": f"D{index:05d}", TEXT_COLUMN: text}
    row.update(compute_document_stats(text))
    row[TARGET] = label
    return row


def build_dataset(
    train_per_document: int = 400,
    test_per_document: int = 100,
    seed: int = 42,
) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    for doc_type in DOCUMENTS:
        for _ in range(train_per_document):
            row = _row(rng, doc_type, len(rows))
            row["split"] = "train"
            rows.append(row)
        for _ in range(test_per_document):
            row = _row(rng, doc_type, len(rows))
            row["split"] = "test"
            rows.append(row)
    rng.shuffle(rows)
    for index, row in enumerate(rows):
        row["doc_id"] = f"D{index:05d}"
    return rows


def label_counts(rows: list[dict], split: str | None = None) -> dict[str, int]:
    selected = [row for row in rows if split is None or row["split"] == split]
    return {
        DOCUMENTS[code]: sum(row[TARGET] == code for row in selected)
        for code in DOCUMENTS
    }
