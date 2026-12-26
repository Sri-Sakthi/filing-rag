"""Look up a line item across filings and compute its growth from the extracted cells."""

import re
from collections import Counter, defaultdict


def _words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - {"and", "of", "the", "total", "net"}


def _match(item, fact):
    """Higher is better, 0 is no match. An exact label wins over a partial one."""
    if _clean(item) == _clean(fact["label"]):
        return 3.0
    wanted, label = _words(item), _words(fact["label"])
    if not wanted or not wanted & label or not wanted <= label | _words(fact["section"]):
        return 0.0
    return 1.0 + len(wanted) / len(label | wanted)


def _match_in_section(item, section, fact):
    """Match item and section in either order.

    Reports print both 'Intelligent Cloud > Revenue' and 'Revenue > Intelligent Cloud'.
    """
    for first, second in ((item, section), (section, item)):
        if _words(first) == _words(fact["label"]) and _words(second) == _words(fact["section"]):
            return 3.0
    return 0.0


def _clean(text):
    return " ".join(text.lower().split())


def trend(filings, item, section=None, company=None):
    """One row per year: value, growth, source, and values that other reports show.

    When filings disagree the latest one is used, since later reports restate earlier years.
    Growth compares two years within the latest report that contains both.
    `section` is the heading the item belongs to, e.g. a business segment.
    """
    groups = defaultdict(list)
    for filing in filings:
        if company and filing["company"].lower() != company.lower():
            continue
        for fact in filing["facts"]:
            if fact["percent"]:
                continue
            if section:
                score, key = _match_in_section(item, section, fact), ""
            else:
                score, key = _match(item, fact), (_clean(fact["label"]), _clean(fact["section"]))
            if score:
                groups[round(score, 3), key].append({**fact, "filing": filing["fiscal_year"]})
    if not groups:
        return []
    # Best label match first, then the line reported for the most years and tables
    best_score = max(score for score, _ in groups)
    facts = max(
        (found for (score, _), found in groups.items() if score == best_score),
        key=lambda found: (len({f["year"] for f in found}), len(found)),
    )

    reports = _by_report(facts)
    rows = []
    for year in sorted({year for years in reports.values() for year in years}):
        having = [filing for filing in sorted(reports, reverse=True) if year in reports[filing]]
        used = reports[having[0]][year]
        # Both years must come from one report: a recast year is not comparable with an old one
        base = next((f for f in having if year - 1 in reports[f]), None)
        rows.append(
            {
                "year": year,
                "label": used["label"],
                "section": used["section"],
                "value": used["value"],
                "text": used["text"],
                "unit": unit(used),
                "growth": growth(reports[base][year - 1]["value"], reports[base][year]["value"])
                if base is not None
                else None,
                "growth_filing": base,
                "filing": used["filing"],
                "page": used["page"],
                "table": used["table"],
                "restated": [
                    (f, reports[f][year]["text"])
                    for f in having[1:]
                    if reports[f][year]["value"] != used["value"]
                ],
            }
        )
    return rows


def basis_change(rows):
    """First year whose value is restated while the year before it is not, or None.

    The values on either side of it are not comparable, although each growth rate is.
    """
    for before, row in zip(rows, rows[1:]):
        if row["restated"] and before["filing"] != row["filing"]:
            return row["year"]
    return None


def _by_report(facts):
    """{filing: {year: fact}}, with the value a report prints most often for that year.

    The rare other value is usually a pro forma figure in the notes.
    """
    found = defaultdict(lambda: defaultdict(list))
    for fact in facts:
        found[fact["filing"] or 0][fact["year"]].append(fact)
    reports = {}
    for filing, years in found.items():
        reports[filing] = {}
        for year, same in years.items():
            counts = Counter(f["value"] for f in same)
            reports[filing][year] = min(same, key=lambda f: (-counts[f["value"]], f["page"]))
    return reports


def growth(before, after):
    """Relative change. Outflows printed in parentheses are compared by size."""
    if before == 0 or before * after < 0:
        return None
    return abs(after) / abs(before) - 1


def unit(fact):
    name = {1e3: "thousands", 1e6: "millions", 1e9: "billions"}.get(fact["scale"], "")
    per_share = re.search(r"per share", f"{fact['label']} {fact['section']}", re.I)
    return "per share" if per_share else name
