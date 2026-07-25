"""Turn a tabular alloy record into the sentence the language model reads.

This is the hinge of the whole approach. A random forest sees ``Ta = 0.885`` as
an anonymous float in column 7; a language model pretrained on English sees the
token ``Ta`` and can relate it to the domain facts spliced in beside it
(atomic weight, crystal structure, melting point). The serialisation below is
what converts a composition vector into that kind of evidence.
"""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, Sequence

# Refractory elements covered by the RAYS yield-strength dataset.
ELEMENT_COLUMNS: tuple[str, ...] = (
    "W",
    "Nb",
    "Hf",
    "Mo",
    "Re",
    "Zr",
    "Ta",
    "Ti",
    "C",
    "Y",
    "Al",
    "Si",
    "V",
    "Cr",
)

PHYSICAL_COLUMNS: tuple[str, ...] = ("Test temp", "Solidus temperature")

# Domain knowledge injected as natural language. Values are conventional
# room-temperature figures; sources are listed in docs/methodology.md.
ELEMENT_FACTS: Dict[str, Dict[str, object]] = {
    "W": {
        "name": "Tungsten",
        "z": 74,
        "mass": 183.84,
        "modulus_gpa": 411,
        "structure": "BCC",
        "melting_c": 3422,
    },
    "Nb": {
        "name": "Niobium",
        "z": 41,
        "mass": 92.91,
        "modulus_gpa": 105,
        "structure": "BCC",
        "melting_c": 2468,
    },
    "Hf": {
        "name": "Hafnium",
        "z": 72,
        "mass": 178.49,
        "modulus_gpa": 78,
        "structure": "HCP",
        "melting_c": 2233,
    },
    "Mo": {
        "name": "Molybdenum",
        "z": 42,
        "mass": 95.95,
        "modulus_gpa": 329,
        "structure": "BCC",
        "melting_c": 2623,
    },
    "Re": {
        "name": "Rhenium",
        "z": 75,
        "mass": 186.21,
        "modulus_gpa": 463,
        "structure": "HCP",
        "melting_c": 3186,
    },
    "Zr": {
        "name": "Zirconium",
        "z": 40,
        "mass": 91.22,
        "modulus_gpa": 98,
        "structure": "HCP",
        "melting_c": 1855,
    },
    "Ta": {
        "name": "Tantalum",
        "z": 73,
        "mass": 180.95,
        "modulus_gpa": 186,
        "structure": "BCC",
        "melting_c": 2996,
    },
    "Ti": {
        "name": "Titanium",
        "z": 22,
        "mass": 47.87,
        "modulus_gpa": 116,
        "structure": "HCP",
        "melting_c": 1668,
    },
    "C": {
        "name": "Carbon",
        "z": 6,
        "mass": 12.01,
        "modulus_gpa": None,
        "structure": "diamond cubic",
        "melting_c": 3915,
    },
    "Y": {
        "name": "Yttrium",
        "z": 39,
        "mass": 88.91,
        "modulus_gpa": 63,
        "structure": "HCP",
        "melting_c": 1799,
    },
    "Al": {
        "name": "Aluminium",
        "z": 13,
        "mass": 26.98,
        "modulus_gpa": 69,
        "structure": "FCC",
        "melting_c": 660,
    },
    "Si": {
        "name": "Silicon",
        "z": 14,
        "mass": 28.09,
        "modulus_gpa": 130,
        "structure": "diamond cubic",
        "melting_c": 1414,
    },
    "V": {
        "name": "Vanadium",
        "z": 23,
        "mass": 50.94,
        "modulus_gpa": 128,
        "structure": "BCC",
        "melting_c": 1910,
    },
    "Cr": {
        "name": "Chromium",
        "z": 24,
        "mass": 52.00,
        "modulus_gpa": 279,
        "structure": "BCC",
        "melting_c": 1907,
    },
}

# Fractions below this are numerical noise from the source data rather than a
# deliberate alloying addition, and naming them would bury the real signal.
TRACE_THRESHOLD = 1e-4


def _format_number(value: float, digits: int = 4) -> str:
    """Render a float without exponent noise or a trailing ``.0``."""
    rounded = round(float(value), digits)
    if rounded == int(rounded):
        return str(int(rounded))
    return f"{rounded:g}"


def describe_element(symbol: str, fraction: float, verbosity: str = "rich") -> str:
    """One clause describing a single alloying addition."""
    facts = ELEMENT_FACTS.get(symbol)
    amount = _format_number(fraction * 100.0, digits=2)

    if facts is None or verbosity == "minimal":
        return f"{symbol} composition: {_format_number(fraction)}."

    name = facts["name"]
    if verbosity == "compact":
        return f"{name} ({symbol}) at {amount} atomic percent."

    modulus = (
        f"Young's modulus {facts['modulus_gpa']} GPa"
        if facts["modulus_gpa"] is not None
        else "Young's modulus varies by allotrope"
    )
    return (
        f"{name} ({symbol}) at {amount} atomic percent; "
        f"atomic number {facts['z']}, atomic weight {facts['mass']}, "
        f"{modulus}, {facts['structure']} structure, "
        f"melting point {facts['melting_c']} degrees Celsius."
    )


def record_to_text(
    record: Mapping[str, float],
    *,
    verbosity: str = "rich",
    trace_threshold: float = TRACE_THRESHOLD,
    element_columns: Sequence[str] = ELEMENT_COLUMNS,
) -> str:
    """Serialise one alloy row into a single description string.

    Args:
        record: Mapping of column name to value for one alloy.
        verbosity: ``"rich"`` splices in per-element domain facts, ``"compact"``
            names the element only, ``"minimal"`` reproduces the bare
            ``key=value`` form used by the original baseline.
        trace_threshold: Elemental fractions at or below this are omitted.
        element_columns: Which columns to treat as elemental fractions.

    Returns:
        A description safe to hand to a tokenizer.
    """
    if verbosity not in ("rich", "compact", "minimal"):
        raise ValueError(f"unknown verbosity {verbosity!r}")

    parts: list[str] = []

    temperature = record.get("Test temp")
    if temperature is not None:
        parts.append(f"Test temperature: {_format_number(temperature, 2)} K.")

    solidus = record.get("Solidus temperature")
    if solidus is not None:
        parts.append(f"Solidus temperature: {_format_number(solidus, 2)} K.")

    present = [
        (symbol, float(record[symbol]))
        for symbol in element_columns
        if symbol in record and float(record[symbol]) > trace_threshold
    ]
    present.sort(key=lambda pair: pair[1], reverse=True)

    if present:
        names = ", ".join(symbol for symbol, _ in present)
        parts.append(f"The alloy contains {names}.")
        parts.extend(describe_element(symbol, value, verbosity) for symbol, value in present)
    else:
        parts.append("The alloy contains no alloying additions above trace level.")

    return " ".join(parts)


def frame_to_texts(rows: Iterable[Mapping[str, float]], **kwargs: object) -> list[str]:
    """Vectorised convenience wrapper over :func:`record_to_text`."""
    return [record_to_text(row, **kwargs) for row in rows]  # type: ignore[arg-type]
