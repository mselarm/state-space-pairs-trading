"""Project-wide configuration: pairs, dates and costs."""

# Two illustrative pairs from the literature + same-sector candidates.
# The final four same-sector pairs are chosen with Engle-Granger on TRAIN data only.
ILLUSTRATIVE_PAIRS = [("EWA", "EWC"), ("KO", "PEP")]

# Six definitive pairs selected on the training segment (2015-2021),
# ordered by Engle-Granger p-value (lowest to highest):
SELECTED_PAIRS = [
    ("V", "MA"),        # p = 0.0200 (pagos)
    ("KO", "PEP"),      # p = 0.0296 (bebidas - ilustrativo)
    ("JPM", "BAC"),     # p = 0.0840 (bancos)
    ("EWA", "EWC"),     # p = 0.1449 (paises - ilustrativo)
    ("XLE", "USO"),     # p = 0.1517 (energia)
    ("MSFT", "AMZN"),   # p = 0.1585 (tecnologia)
]
PAIRS = SELECTED_PAIRS

START_DATE = "2015-01-01"
END_DATE = "2025-12-31"

# Temporal split (inclusive end dates). Never shuffle.
TRAIN_END = "2021-12-31"
VALIDATION_END = "2023-12-31"
# Test = everything after VALIDATION_END. Used ONCE, at the end.

COST_BPS = 10.0          # cost per leg per trade, in basis points
COST_SENSITIVITY_BPS = (5.0, 10.0, 20.0)
ROLLING_WINDOW = 250     # B2 window, in trading days
TRADING_DAYS_PER_YEAR = 252
