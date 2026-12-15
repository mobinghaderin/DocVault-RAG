"""Regenerates examples/corpus/travel-policy.pdf (a 3-page sample PDF for the demo)."""

from pathlib import Path

from tests.pdfgen import make_pdf

HEADER = "Northwind Labs - Travel and Expenses Policy"

PAGES = [
    [
        HEADER,
        "1. Booking travel",
        "",
        "All business travel is booked through the approved travel agency so that",
        "the company knows where travellers are in an emergency. Personal bookings",
        "are reimbursed only when the agency cannot offer a comparable option.",
        "",
        "Economy class is required for flights under six hours. Premium economy",
        "is allowed for flights of six hours or more, and business class needs",
        "approval from the chief financial officer.",
        "",
        "Page 1 of 3",
    ],
    [
        HEADER,
        "2. Hotels and meals",
        "",
        "Hotel stays are reimbursed up to 180 euros per night in Berlin, London",
        "and Paris, and up to 140 euros per night in other cities. Stays above",
        "the limit need written approval before booking.",
        "",
        "Meals are covered by a daily allowance of 55 euros on travel days.",
        "Alcohol is not reimbursed, except for client entertainment approved in",
        "advance by a director.",
        "",
        "Page 2 of 3",
    ],
    [
        HEADER,
        "3. Expense claims",
        "",
        "Expense claims must be submitted within 30 days of the end of the trip,",
        "with an itemised receipt for every cost above 25 euros. Claims submitted",
        "after 90 days are not reimbursed.",
        "",
        "Approved claims are paid with the next monthly salary. Mileage for",
        "private cars is reimbursed at 0.30 euros per kilometre.",
        "",
        "Page 3 of 3",
    ],
]

if __name__ == "__main__":
    out = Path(__file__).parents[1] / "examples" / "corpus" / "travel-policy.pdf"
    out.write_bytes(make_pdf(PAGES, title="Travel and Expenses Policy"))
    print(f"wrote {out}")
