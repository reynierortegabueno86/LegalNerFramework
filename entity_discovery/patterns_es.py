"""
Patrones regex para entidades legales en español.
"""

PATRONES_LEGALES_ES: dict[str, list[tuple[str, float]]] = {
    # --- Derecho secundario UE ---
    "LAW_EU_SECONDARY": [
        (r"Reglamento\s*\((?:UE|CE|CEE|Euratom)\)\s*(?:n[oº°]?\s*)?(?:20\d{2}|\d{2,4})/\d{1,4}", 0.95),
        (r"Reglamento\s+(?:Delegado|de Ejecución)\s*\((?:UE|CE)\)\s*(?:20\d{2}|\d{2,4})/\d{1,4}", 0.95),
        (r"Directiva\s*(?:20\d{2}|\d{2,4})/\d{1,4}/(?:UE|CE|CEE)", 0.95),
        (r"Directiva\s*\(UE\)\s*(?:20\d{2}|\d{2,4})/\d{1,4}", 0.95),
        (r"Decisión\s*(?:de Ejecución\s*)?\((?:UE|CE|PESC)\)\s*(?:20\d{2}|\d{2,4})/\d{1,4}", 0.95),
        (r"Recomendación\s*\(UE\)\s*(?:20\d{2}|\d{2,4})/\d{1,4}", 0.90),
    ],
    # --- Derecho primario UE ---
    "LAW_EU_PRIMARY": [
        (r"Tratado\s+de\s+(?:Lisboa|Maastricht|Ámsterdam|Niza|Roma|Funcionamiento\s+de\s+la\s+Unión\s+Europea|la\s+Unión\s+Europea)", 0.95),
        (r"Carta\s+de\s+los?\s+Derechos\s+Fundamentales\s+de\s+la\s+Unión\s+Europea", 0.95),
        (r"(?:TFUE|TUE|TCEE|TCE)", 0.90),
    ],
    # --- Legislación nacional ---
    "LAW_NATIONAL": [
        (r"Ley\s+(?:Orgánica\s+)?\d{1,3}/\d{4}", 0.92),
        (r"Real\s+Decreto(?:-[Ll]ey)?\s+\d{1,4}/\d{4}", 0.92),
        (r"Decreto\s+[Ll]egislativo\s+\d{1,3}/\d{4}", 0.90),
        (r"Orden\s+(?:Ministerial\s+)?[A-Z]{2,4}/\d{1,4}/\d{4}", 0.88),
        (r"Loi\s+n[°º]\s*\d{2,4}-\d{1,4}", 0.85),  # Ley francesa
        (r"Gesetz\s+(?:über|zur|vom)\s+[\w\s]+", 0.80),  # Ley alemana
    ],
    # --- Partes de leyes ---
    "LAW_PART": [
        (r"(?:artículo|Art\.)\s+\d{1,3}(?:\s+(?:apartado|párrafo|letra)\s+\d{1,2}(?:\s+(?:letra|inciso)\s+[a-z]\))?)?", 0.92),
        (r"(?:capítulo|título|sección|anexo)\s+[IVXLCDM]{1,6}", 0.90),
        (r"(?:capítulo|título|sección|anexo)\s+\d{1,3}", 0.90),
        (r"considerando\s+\d{1,3}", 0.88),
    ],
    # --- Identificadores de actos ---
    "ID_LEGAL_ACT": [
        (r"COM\s*\(\d{4}\)\s*\d{1,4}(?:\s+final)?", 0.95),
        (r"SWD\s*\(\d{4}\)\s*\d{1,4}(?:\s+final)?", 0.95),
        (r"CELEX\s*:?\s*\d{5}[A-Z]\d{4}", 0.95),
        (r"DO\s+[LC]\s+\d{1,4}(?:\s+de\s+\d{1,2}\.\d{1,2}\.\d{4})?", 0.90),
    ],
    # --- Casos judiciales ---
    "ID_CASE": [
        (r"[Aa]sunto\s+[CT]-\d{1,4}/\d{2,4}(?:\s+[A-Z])?", 0.95),
        (r"[Aa]suntos\s+acumulados\s+[CT]-\d{1,4}/\d{2,4}\s+y\s+[CT]-\d{1,4}/\d{2,4}", 0.95),
        (r"ECLI:EU:[A-Z]:\d{4}:\d{1,4}", 0.95),
    ],
    # --- Normas técnicas ---
    "STANDARD_REFERENCE": [
        (r"ISO\s+\d{4,5}(?:[:-]\d{1,4})?(?::\d{4})?", 0.92),
        (r"EN\s+\d{4,5}(?:[:-]\d{1,4})?(?::\d{4})?", 0.92),
        (r"IEC\s+\d{4,5}(?:[:-]\d{1,4})?", 0.90),
        (r"UNE(?:-EN)?\s+\d{4,6}", 0.90),
    ],
    # --- Fechas ---
    "DATE": [
        (r"\d{1,2}\s+de\s+(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)\s+de\s+\d{4}", 0.95),
        (r"\d{1,2}/\d{1,2}/\d{4}", 0.80),
        (r"\d{1,2}\.\d{1,2}\.\d{4}", 0.80),
    ],
    # --- Porcentajes ---
    "PERCENT": [
        (r"\d+(?:[.,]\d+)?\s*%", 0.90),
        (r"\d+(?:[.,]\d+)?\s+por\s+ciento", 0.90),
    ],
    # --- Cantidades monetarias ---
    "QUANTITY": [
        (r"\d+(?:[.,]\d+)?\s*(?:millones|miles)\s+de\s+euros", 0.92),
        (r"\d+(?:[.,]\d+)?\s*EUR", 0.90),
        (r"\d+(?:[.,]\d+)?\s*(?:toneladas|kilogramos|kg|MW|GW|kWh|MWh)", 0.88),
    ],
    # --- Períodos ---
    "PERIOD": [
        (r"(?:plazo|período|periodo)\s+de\s+\d+\s+(?:días|meses|años|semanas)", 0.88),
        (r"(?:ejercicio|año\s+fiscal)\s+\d{4}", 0.88),
    ],
    # --- Organizaciones públicas conocidas ---
    "ORG_PUBLIC": [
        (r"Comisión\s+Europea", 0.95),
        (r"Parlamento\s+Europeo", 0.95),
        (r"Consejo\s+(?:de\s+la\s+Unión\s+Europea|Europeo|de\s+Europa)", 0.95),
        (r"Tribunal\s+de\s+Justicia\s+de\s+la\s+Unión\s+Europea", 0.95),
        (r"Tribunal\s+de\s+Cuentas\s+(?:Europeo|de\s+la\s+UE)", 0.95),
        (r"Banco\s+Central\s+Europeo", 0.95),
        (r"Banco\s+Europeo\s+de\s+Inversiones", 0.95),
        (r"Defensor\s+del\s+Pueblo\s+Europeo", 0.92),
        (r"Comité\s+(?:Económico\s+y\s+Social\s+Europeo|de\s+las\s+Regiones)", 0.92),
        (r"Agencia\s+(?:Europea|de\s+la\s+UE)\s+(?:de|para)\s+[\w\s]+", 0.85),
        (r"Autoridad\s+Europea\s+de\s+[\w\s]+", 0.88),
        (r"Europol|Eurojust|Frontex|ENISA|EFSA|EMA|ECHA|AESA", 0.92),
    ],
    # --- Programas UE ---
    "PROGRAM": [
        (r"(?:Horizonte\s+(?:Europa|2020)|Erasmus\+?|NextGenerationEU|InvestEU)", 0.92),
        (r"Pacto\s+Verde\s+Europeo", 0.92),
        (r"Mecanismo\s+de\s+Recuperación\s+y\s+Resiliencia", 0.90),
        (r"Fondo\s+(?:Europeo|Social\s+Europeo|de\s+Cohesión|FEDER)", 0.88),
    ],
    # --- Roles ---
    "ROLE": [
        (r"(?:Presidente|Vicepresidente|Comisario|Secretario\s+General)\s+de\s+la\s+Comisión(?:\s+Europea)?", 0.90),
        (r"Abogado\s+General", 0.90),
        (r"(?:Alto\s+Representante|Presidente\s+del\s+Consejo)", 0.90),
    ],
    # --- Estados miembros ---
    "GPE_STATE": [
        (r"(?:España|Francia|Alemania|Italia|Portugal|Países\s+Bajos|Bélgica|Luxemburgo|Austria|Grecia|Irlanda|Dinamarca|Suecia|Finlandia|Polonia|República\s+Checa|Eslovaquia|Hungría|Rumanía|Bulgaria|Croacia|Eslovenia|Estonia|Letonia|Lituania|Malta|Chipre)", 0.92),
        (r"Estados?\s+miembros?", 0.80),
    ],
}
