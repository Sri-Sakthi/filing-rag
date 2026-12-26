"""Parse numbers the way financial statements print them."""

import re

_NUMBER = re.compile(r"^\(?[-−–]?\s*[$€£]?\s*\(?\s*(\d[\d,]*\.?\d*|\.\d+)\s*\)?\s*(%?)\s*\)?$")
_DASHES = {"-", "–", "—", "$ -", "$ –", "$ —", "$-", "$–", "$—"}


def parse_number(text):
    """'$ (1,646)' -> -1646.0, '15%' -> 15.0, a dash -> 0.0, other text -> None."""
    text = " ".join(text.split())
    if text in _DASHES:
        return 0.0
    match = _NUMBER.match(text)
    if not match:
        return None
    value = float(match.group(1).replace(",", ""))
    return -value if re.search(r"\(|^[-−–]", text) else value


def is_numeric(text):
    return parse_number(text) is not None and any(ch.isdigit() for ch in text)
