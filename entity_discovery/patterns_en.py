"""
Regex patterns for legal entity extraction in English.
"""

PATRONES_LEGALES_EN: dict[str, list[tuple[str, float]]] = {
    # --- EU secondary law ---
    "LAW_EU_SECONDARY": [
        (r"Regulation\s*\((?:EU|EC|EEC|Euratom)\)\s*(?:No\.?\s*)?(?:20\d{2}|\d{2,4})/\d{1,4}", 0.95),
        (r"(?:Delegated|Implementing)\s+Regulation\s*\((?:EU|EC)\)\s*(?:20\d{2}|\d{2,4})/\d{1,4}", 0.95),
        (r"Directive\s*(?:20\d{2}|\d{2,4})/\d{1,4}/(?:EU|EC|EEC)", 0.95),
        (r"Directive\s*\(EU\)\s*(?:20\d{2}|\d{2,4})/\d{1,4}", 0.95),
        (r"(?:Implementing\s+)?Decision\s*\((?:EU|EC|CFSP)\)\s*(?:20\d{2}|\d{2,4})/\d{1,4}", 0.95),
        (r"Recommendation\s*\(EU\)\s*(?:20\d{2}|\d{2,4})/\d{1,4}", 0.90),
    ],
    # --- EU primary law ---
    "LAW_EU_PRIMARY": [
        (r"Treaty\s+(?:of|on)\s+(?:Lisbon|Maastricht|Amsterdam|Nice|Rome|the\s+Functioning\s+of\s+the\s+European\s+Union|European\s+Union)", 0.95),
        (r"Charter\s+of\s+Fundamental\s+Rights\s+of\s+the\s+European\s+Union", 0.95),
        (r"(?:TFEU|TEU|TEEC|TEC)", 0.90),
    ],
    # --- National legislation ---
    "LAW_NATIONAL": [
        (r"(?:Data\s+Protection|Finance|Companies|Consumer\s+Rights|Environment)\s+Act\s+\d{4}", 0.92),
        (r"Public\s+Law\s+\d{2,3}-\d{1,4}", 0.90),
        (r"Loi\s+n[°º]\s*\d{2,4}-\d{1,4}", 0.85),  # French law
        (r"Gesetz\s+(?:über|zur|vom)\s+[\w\s]+", 0.80),  # German law
    ],
    # --- Parts of laws ---
    "LAW_PART": [
        (r"(?:Article|Art\.)\s+\d{1,3}(?:\s*\(\d{1,2}\))?(?:\s*(?:point|subparagraph|paragraph)\s+\(?[a-z0-9]+\)?)?", 0.92),
        (r"(?:Chapter|Title|Section|Annex)\s+[IVXLCDM]{1,6}", 0.90),
        (r"(?:Chapter|Title|Section|Annex)\s+\d{1,3}", 0.90),
        (r"[Rr]ecital\s+\d{1,3}", 0.88),
        (r"[Pp]aragraph\s+\d{1,3}", 0.88),
    ],
    # --- Legal act identifiers ---
    "ID_LEGAL_ACT": [
        (r"COM\s*\(\d{4}\)\s*\d{1,4}(?:\s+final)?", 0.95),
        (r"SWD\s*\(\d{4}\)\s*\d{1,4}(?:\s+final)?", 0.95),
        (r"CELEX\s*:?\s*\d{5}[A-Z]\d{4}", 0.95),
        (r"OJ\s+[LC]\s+\d{1,4}(?:,?\s+\d{1,2}\.\d{1,2}\.\d{4})?", 0.90),
    ],
    # --- Court cases ---
    "ID_CASE": [
        (r"[Cc]ase\s+[CT]-\d{1,4}/\d{2,4}(?:\s+[A-Z])?", 0.95),
        (r"[Jj]oined\s+[Cc]ases\s+[CT]-\d{1,4}/\d{2,4}\s+and\s+[CT]-\d{1,4}/\d{2,4}", 0.95),
        (r"ECLI:EU:[A-Z]:\d{4}:\d{1,4}", 0.95),
    ],
    # --- Technical standards ---
    "STANDARD_REFERENCE": [
        (r"ISO\s+\d{4,5}(?:[:-]\d{1,4})?(?::\d{4})?", 0.92),
        (r"EN\s+\d{4,5}(?:[:-]\d{1,4})?(?::\d{4})?", 0.92),
        (r"IEC\s+\d{4,5}(?:[:-]\d{1,4})?", 0.90),
        (r"BS\s+\d{4,6}(?:[:-]\d{1,4})?", 0.88),
    ],
    # --- Dates ---
    "DATE": [
        (r"\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}", 0.95),
        (r"(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}", 0.95),
        (r"\d{1,2}/\d{1,2}/\d{4}", 0.80),
        (r"\d{1,2}\.\d{1,2}\.\d{4}", 0.80),
    ],
    # --- Percentages ---
    "PERCENT": [
        (r"\d+(?:[.,]\d+)?\s*%", 0.90),
        (r"\d+(?:[.,]\d+)?\s+per\s+cent", 0.90),
    ],
    # --- Monetary quantities ---
    "QUANTITY": [
        (r"\d+(?:[.,]\d+)?\s*(?:million|billion|thousand)\s+euros?", 0.92),
        (r"\d+(?:[.,]\d+)?\s*EUR", 0.90),
        (r"EUR\s*\d+(?:[.,]\d+)?(?:\s*(?:million|billion))?", 0.90),
        (r"\d+(?:[.,]\d+)?\s*(?:tonnes|kilograms|kg|MW|GW|kWh|MWh)", 0.88),
    ],
    # --- Periods ---
    "PERIOD": [
        (r"(?:period|term)\s+of\s+\d+\s+(?:days|months|years|weeks)", 0.88),
        (r"(?:fiscal\s+year|financial\s+year)\s+\d{4}", 0.88),
        (r"within\s+\d+\s+(?:days|months|years|weeks)", 0.85),
    ],
    # --- Public organizations ---
    "ORG_PUBLIC": [
        (r"European\s+Commission", 0.95),
        (r"European\s+Parliament", 0.95),
        (r"Council\s+of\s+(?:the\s+European\s+Union|Europe)", 0.95),
        (r"European\s+Council", 0.95),
        (r"Court\s+of\s+Justice\s+of\s+the\s+European\s+Union", 0.95),
        (r"European\s+Court\s+of\s+(?:Justice|Auditors)", 0.95),
        (r"European\s+Central\s+Bank", 0.95),
        (r"European\s+Investment\s+Bank", 0.95),
        (r"European\s+Ombudsman", 0.92),
        (r"(?:European\s+Economic\s+and\s+Social\s+Committee|Committee\s+of\s+the\s+Regions)", 0.92),
        (r"European\s+(?:Agency|Authority)\s+(?:for|of)\s+[\w\s]+", 0.85),
        (r"Europol|Eurojust|Frontex|ENISA|EFSA|EMA|ECHA|EASA", 0.92),
    ],
    # --- EU programmes ---
    "PROGRAM": [
        (r"(?:Horizon\s+(?:Europe|2020)|Erasmus\+?|NextGenerationEU|InvestEU)", 0.92),
        (r"European\s+Green\s+Deal", 0.92),
        (r"Recovery\s+and\s+Resilience\s+(?:Facility|Mechanism)", 0.90),
        (r"(?:European\s+(?:Regional\s+Development|Social)|Cohesion)\s+Fund", 0.88),
        (r"ERDF|ESF|CF", 0.85),
    ],
    # --- Roles ---
    "ROLE": [
        (r"(?:President|Vice-President|Commissioner|Secretary-General)\s+of\s+the\s+(?:European\s+)?Commission", 0.90),
        (r"Advocate\s+General", 0.90),
        (r"(?:High\s+Representative|President\s+of\s+the\s+Council)", 0.90),
    ],
    # --- Member states ---
    "GPE_STATE": [
        (r"(?:Spain|France|Germany|Italy|Portugal|Netherlands|Belgium|Luxembourg|Austria|Greece|Ireland|Denmark|Sweden|Finland|Poland|Czech\s+Republic|Czechia|Slovakia|Hungary|Romania|Bulgaria|Croatia|Slovenia|Estonia|Latvia|Lithuania|Malta|Cyprus)", 0.92),
        (r"Member\s+States?", 0.80),
    ],
}
