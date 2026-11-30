"""Pure, conservative verification of proposed cell edits and column rules.

No model explanations are used as proof. Numeric text is parsed with Decimal
and unit ratios are compared exactly; JSON floats alone allow relative error
of 1e-12 (with absolute error at most 1e-12 near zero). Integer proposals always
compare exactly, including integers larger than the precision of a float.
"""

from __future__ import annotations

import copy
import math
import operator
import re
from datetime import datetime
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Optional, Sequence, Union

_OPS = {
    "eq": operator.eq,
    "ne": operator.ne,
    "lt": operator.lt,
    "le": operator.le,
    "gt": operator.gt,
    "ge": operator.ge,
}
_NUMBER = re.compile(r"[+-]?(?:\d[\d.,_'\u00a0\u202f ]*|[.,]\d+)(?:[eE][+-]?\d+)?")
_ISO = re.compile(
    r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?"
    r"(?:Z|[+-]\d{2}:\d{2})?)?"
)
_VAGUE = re.compile(
    r"\b(?:about|around|approx(?:imately)?|roughly|circa|up to|at least|at most|"
    r"more than|less than|over|under|minimum|maximum|or more|or less|nearly|almost|"
    r"not|no|never|possibly|possible|maybe|may|might|could|should|would|"
    r"unconfirmed|uncertain|unknown|unsure|unverified|estimated|estimate)\b|[~≈<>?]",
    re.IGNORECASE,
)
_COMPOUND_UNIT = re.compile(
    r"[/\\⁄∕÷*×·⋅^²³⁻]|\b(?:per|each|every|squared|cubed|square|cubic|"
    r"times|multiplied|divided)\b",
    re.IGNORECASE,
)
_SIGN_OR_DASH = ".+-−－＋﹣﹢‐‑‒–—―"

# Symbol case matters for data units: GB is decimal, GiB is binary, and gb is
# deliberately not interpreted as bytes. Factors are in the dimension's base.
_UNITS: dict[str, tuple[str, Decimal]] = {}
for _dimension, _factor, _names in [
    ("time", "1", ("s", "sec", "secs", "second", "seconds")),
    ("time", "60", ("min", "mins", "minute", "minutes")),
    ("time", "3600", ("h", "hr", "hrs", "hour", "hours")),
    ("time", "86400", ("d", "day", "days")),
    ("mass", "1", ("kg", "kilogram", "kilograms")),
    ("mass", "0.001", ("g", "gram", "grams")),
    ("mass", "0.000001", ("mg", "milligram", "milligrams")),
    ("mass", "0.45359237", ("lb", "lbs", "pound", "pounds")),
    ("mass", "0.028349523125", ("oz", "ounce", "ounces")),
    ("length", "1", ("m", "meter", "meters", "metre", "metres")),
    ("length", "1000", ("km", "kilometer", "kilometers", "kilometre", "kilometres")),
    ("length", "0.01", ("cm", "centimeter", "centimeters", "centimetre", "centimetres")),
    ("length", "0.001", ("mm", "millimeter", "millimeters", "millimetre", "millimetres")),
    ("length", "0.0254", ("in", "inch", "inches")),
    ("length", "0.3048", ("ft", "foot", "feet")),
    ("length", "0.9144", ("yd", "yard", "yards")),
    ("length", "1609.344", ("mi", "mile", "miles")),
    ("data", "1", ("B", "byte", "bytes")),
    ("data", "1000", ("kB", "KB", "kilobyte", "kilobytes")),
    ("data", "1000000", ("MB", "megabyte", "megabytes")),
    ("data", "1000000000", ("GB", "gigabyte", "gigabytes")),
    ("data", "1000000000000", ("TB", "terabyte", "terabytes")),
    ("data", "1024", ("KiB", "kibibyte", "kibibytes")),
    ("data", "1048576", ("MiB", "mebibyte", "mebibytes")),
    ("data", "1073741824", ("GiB", "gibibyte", "gibibytes")),
    ("data", "1099511627776", ("TiB", "tebibyte", "tebibytes")),
]:
    for _name in _names:
        _UNITS[_name] = (_dimension, Decimal(_factor))


def _same(left: Any, right: Any) -> bool:
    return type(left) is type(right) and left == right


def _unit(value: str) -> Optional[tuple[str, Decimal]]:
    value = value.strip()
    return _UNITS.get(value) or (_UNITS.get(value.casefold()) if len(value) > 3 else None)


def _decimal(value: Any, spec: dict) -> Optional[Decimal]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float, Decimal)):
        try:
            parsed = Decimal(str(value))
            return parsed if parsed.is_finite() else None
        except InvalidOperation:
            return None
    if not isinstance(value, str):
        return None
    text = value.strip()
    formats = [spec, *spec.get("numeric_formats", [])]
    interpretations = {
        parsed for settings in formats if (parsed := _decimal_format(text, settings)) is not None
    }
    # Accept equivalent spellings, never choose between different quantities.
    return next(iter(interpretations)) if len(interpretations) == 1 else None


def _decimal_format(text: str, spec: dict) -> Optional[Decimal]:
    decimal = spec.get("decimal", ".")
    thousands = spec.get("thousands")
    # Grouping is accepted only when explicitly configured and correctly sized.
    fraction = rf"(?:{re.escape(decimal)}\d+)?"
    integer = r"\d+"
    if thousands:
        integer = rf"(?:\d+|\d{{1,3}}(?:{re.escape(thousands)}\d{{3}})+)"
    pattern = rf"[+-]?(?:{integer}{fraction}|{re.escape(decimal)}\d+)(?:[eE][+-]?\d+)?"
    if not re.fullmatch(pattern, text):
        return None
    if thousands:
        text = text.replace(thousands, "")
    try:
        parsed = Decimal(text.replace(decimal, "."))
        return parsed if parsed.is_finite() else None
    except InvalidOperation:
        return None


def _numeric(value: Any, spec: dict, extract: bool = False) -> Optional[Fraction]:
    target = spec.get("unit")
    target_info = _unit(target) if target else None
    if target and target_info is None:
        return None
    source_unit = ""
    number = _decimal(value, spec)
    if number is None and isinstance(value, str):
        text = value.strip()
        if _VAGUE.search(text):
            return None
        matches = list(_NUMBER.finditer(text))
        if len(matches) != 1:
            return None
        match = matches[0]
        if not extract and match.start() != 0:
            return None
        if match.start() and (
            text[match.start() - 1].isalnum()
            or text[: match.start()].rstrip()[-1:] in _SIGN_OR_DASH
        ):
            return None
        number = _decimal(match.group().strip(), spec)
        suffix = text[match.end() :].strip()
        if suffix:
            unit_match = re.match(r"([A-Za-z]+)\b", suffix)
            if not unit_match:
                return None
            source_unit = unit_match.group(1)
            tail = suffix[unit_match.end() :]
            next_word = re.match(r"[\s,;-]*([A-Za-z]+)\b", tail)
            if _COMPOUND_UNIT.search(tail) or (next_word and _unit(next_word.group(1)) is not None):
                return None
            if not extract and unit_match.end() != len(suffix):
                return None
        elif not extract and match.end() != len(text):
            return None
    if number is None:
        return None
    amount = Fraction(number)
    if source_unit:
        source_info = _unit(source_unit)
        if source_info is None or target_info is None or source_info[0] != target_info[0]:
            return None
        amount *= Fraction(source_info[1]) / Fraction(target_info[1])
    return amount


def _date(value: Any, spec: dict) -> Optional[datetime]:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if _ISO.fullmatch(text):
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    parsed = []
    for pattern in spec.get("date_formats", []):
        fields = re.findall(r"%([A-Za-z])", pattern.replace("%%", ""))
        directives = set(fields)
        # strptime can roll ordinal days into the next year and let week or
        # ordinal fields overwrite a contradictory calendar date. Only complete
        # explicit calendar dates are independently supported here.
        if (
            directives & {"j", "U", "W", "G", "V", "u", "w", "a", "A", "c", "x"}
            or len(directives) != len(fields)
            or len(directives & {"Y", "y"}) != 1
            or len(directives & {"m", "b", "B"}) != 1
            or "d" not in directives
        ):
            continue
        try:
            candidate = datetime.strptime(text, pattern)
        except ValueError:
            continue
        if "Z" in directives and candidate.utcoffset() is None:
            continue
        if candidate not in parsed:
            parsed.append(candidate)
    return parsed[0] if len(parsed) == 1 else None


def _category(value: Any, spec: dict) -> tuple[bool, Any]:
    categories = spec.get("categories", [])
    exact = [item for item in categories if _same(value, item)]
    if exact:
        return True, exact[0]
    aliases = spec.get("aliases", {})
    if isinstance(value, str) and value in aliases:
        return True, aliases[value]
    if isinstance(value, str):

        def normalized(text: str) -> str:
            return " ".join(text.casefold().replace("-", " ").split())

        matches = [
            item
            for item in categories
            if isinstance(item, str) and normalized(value) == normalized(item)
        ]
        if len(matches) == 1:
            return True, matches[0]
    return False, None


def _parse(value: Any, spec: dict, extract: bool = False) -> Any:
    if spec.get("categories"):
        supported, parsed = _category(value, spec)
        return parsed if supported else None
    aliases = spec.get("aliases", {})
    if isinstance(value, str) and value in aliases:
        value = aliases[value]
    kind = spec.get("type")
    if kind in {"number", "integer"}:
        return _numeric(value, spec, extract)
    if kind == "datetime":
        return _date(value, spec)
    if kind == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip().casefold() in {"true", "false"}:
            return value.strip().casefold() == "true"
        return None
    return value if isinstance(value, str) else None


def _equivalent(left: Any, right: Any, proposed: Any = None) -> Optional[bool]:
    if isinstance(left, datetime) and isinstance(right, datetime):
        if (left.utcoffset() is None) != (right.utcoffset() is None):
            return None
    if isinstance(left, Fraction) and isinstance(right, Fraction) and isinstance(proposed, float):
        return abs(left - right) <= max(abs(left), Fraction(1)) * Fraction(1, 10**12)
    return left == right


def verify_change(
    original: Any, proposed: Any, spec: dict, row: dict, evidence: list, operation: str
) -> tuple[Optional[bool], str]:
    """Return independent support, contradiction, or an unverifiable result.

    Repair sources are opt-in, quoted same-row fields. All parseable configured
    sources must agree. A single explicit quantity may be extracted from such a
    source; formats never extract a number from prose. Unknown units, ambiguous
    dates, and unsupported semantic category guesses remain unverified.
    """
    if operation not in {"categories", "formats", "repair"}:
        return None, "This operation does not independently verify edits"
    if spec.get("categories"):
        supported, canonical = _category(original, spec)
        if supported:
            return _same(
                canonical, proposed
            ), "Compared with a canonical category or explicit alias"
        if operation != "repair":
            return None, "Category equivalence requires an explicit alias"
    candidate = _parse(proposed, spec)
    if candidate is None:
        return None, "The proposed value cannot be independently parsed"
    if operation == "repair":
        sources = spec.get("source_columns", [])
        quoted = any(
            isinstance(item, dict)
            and item.get("column") in sources
            and item.get("column") in row
            and _same(item.get("value"), row[item["column"]])
            for item in evidence
        )
        if not sources or not quoted:
            return None, "Repair requires quoted evidence from an explicit source column"
        present = [
            row.get(column)
            for column in sources
            if row.get(column) is not None
            and not (isinstance(row.get(column), str) and not row[column].strip())
        ]
        values = [_parse(value, spec, extract=True) for value in present]
        if any(value is None for value in values):
            return None, "An authorized source is ambiguous, uncertain or unparseable"
        if not values:
            return None, "No authorized source can be independently parsed"
        if any(_equivalent(values[0], value) is not True for value in values[1:]):
            return None, "Authorized source columns disagree"
        supported = _equivalent(values[0], candidate, proposed)
        return supported, "Compared with independently parsed authorized source evidence"
    parsed = _parse(original, spec)
    if parsed is None:
        return None, "The original value cannot be independently parsed without guessing"
    return _equivalent(
        parsed, candidate, proposed
    ), "Compared with independently parsed original value"


def validate_verification_spec(spec: dict, visible_columns: Sequence[str]) -> None:
    """Validate opt-in verification settings without inspecting hidden cells."""
    if "role" in spec:
        if spec["role"] not in (
            "identifier",
            "categorical",
            "quantity",
            "ordinal",
            "datetime",
            "boolean",
            "text",
        ):
            raise ValueError("Unsupported column role")
        if spec["role"] == "identifier" and spec.get("type") != "string":
            raise ValueError("Identifiers must preserve their string representation")
    if "missing_values" in spec:
        markers = spec["missing_values"]
        if not isinstance(markers, list) or len(markers) > 50:
            raise ValueError("missing_values must be a bounded literal list")
        if any(
            v is None
            or not isinstance(v, (str, int, float, bool))
            or (isinstance(v, float) and not math.isfinite(v))
            for v in markers
        ):
            raise ValueError("missing_values must contain finite scalar markers")
    if "unit" in spec and (not isinstance(spec["unit"], str) or not spec["unit"].strip()):
        raise ValueError("unit must be a nonempty string")
    if "source_columns" in spec:
        sources = spec["source_columns"]
        if (
            not isinstance(sources, (list, tuple))
            or any(not isinstance(item, str) or item not in visible_columns for item in sources)
            or len(set(sources)) != len(sources)
        ):
            raise ValueError("source_columns must be unique visible column names")
    if "date_formats" in spec:
        formats = spec["date_formats"]
        if (
            not isinstance(formats, (list, tuple))
            or not formats
            or any(not isinstance(item, str) or not item for item in formats)
        ):
            raise ValueError("date_formats must be a nonempty sequence of strptime patterns")
        for pattern in formats:
            if re.search(r"%(?:[^aAbBcdHIjmMpSUwWxXyYfzZGgVuV%]|$)", pattern):
                raise ValueError("date_formats contains an unsupported strptime directive")
    decimal = spec.get("decimal", ".")
    thousands = spec.get("thousands")
    if not isinstance(decimal, str) or decimal not in {".", ","}:
        raise ValueError("decimal must be a dot or comma")
    if thousands is not None and (
        not isinstance(thousands, str)
        or thousands not in {".", ",", " ", "'", "_", "\u00a0", "\u202f"}
        or thousands == decimal
    ):
        raise ValueError("thousands must be a distinct supported grouping separator")
    if "numeric_formats" in spec:
        formats = spec["numeric_formats"]
        if (
            spec.get("type") not in {"number", "integer"}
            or not isinstance(formats, (list, tuple))
            or not 1 <= len(formats) <= 16
        ):
            raise ValueError("numeric_formats needs 1–16 numeric input-format objects")
        for settings in formats:
            if not isinstance(settings, dict) or not {"decimal"} <= set(settings) <= {
                "decimal",
                "thousands",
            }:
                raise ValueError("numeric_formats entries need decimal and optional thousands only")
            try:
                validate_verification_spec(settings, visible_columns)
            except ValueError as exc:
                raise ValueError("numeric_formats contains invalid separator settings") from exc
    if "aliases" in spec:
        aliases = spec["aliases"]
        if not isinstance(aliases, dict) or any(not isinstance(key, str) for key in aliases):
            raise ValueError("aliases must map strings to typed scalar values")
        for value in aliases.values():
            kind = spec.get("type")
            valid = (
                (kind == "string" and isinstance(value, str))
                or (kind == "boolean" and isinstance(value, bool))
                or (kind == "integer" and isinstance(value, int) and not isinstance(value, bool))
                or (
                    kind == "number"
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and (isinstance(value, int) or math.isfinite(value))
                )
                or (kind == "datetime" and _date(value, spec) is not None)
            )
            if not valid or (
                "categories" in spec and not any(_same(value, item) for item in spec["categories"])
            ):
                raise ValueError("Alias destinations must match the schema type and categories")


def validate_sum_rules(rules: list, visible_columns: Sequence[str]) -> list[dict]:
    """Validate bounded declarative component sums, not expressions or code."""
    if not isinstance(rules, list) or len(rules) > 50:
        raise ValueError("sum_rules must be a bounded list")
    result, names = [], set()
    for rule in rules:
        if (
            not isinstance(rule, dict)
            or set(rule) - {"name", "total", "parts", "tolerance"}
            or not isinstance(rule.get("name"), str)
            or not rule["name"].strip()
            or rule["name"] in names
            or not isinstance(rule.get("total"), str)
            or rule["total"] not in visible_columns
            or not isinstance(rule.get("parts"), list)
            or not rule["parts"]
            or any(not isinstance(c, str) or c not in visible_columns for c in rule["parts"])
            or len(set(rule["parts"])) != len(rule["parts"])
            or rule["total"] in rule["parts"]
        ):
            raise ValueError(
                "Sum rules need unique names, a visible total and unique distinct parts"
            )
        tolerance = rule.get("tolerance", 0)
        if (
            isinstance(tolerance, bool)
            or not isinstance(tolerance, (int, float))
            or not math.isfinite(tolerance)
            or tolerance < 0
        ):
            raise ValueError("Sum tolerance must be nonnegative and finite")
        names.add(rule["name"])
        result.append({**copy.deepcopy(rule), "tolerance": tolerance})
    return result


def validate_rules(
    constraints: Sequence[Union[str, dict]], visible_columns: Sequence[str], schema: dict
) -> list[dict]:
    """Copy structured comparisons; prose constraints are never executed."""
    if not isinstance(constraints, (list, tuple)):
        raise ValueError("constraints must be a sequence of strings or structured rules")
    rules = []
    names = set()
    for rule in constraints:
        if isinstance(rule, str):
            continue
        if (
            not isinstance(rule, dict)
            or set(rule) - {"name", "left", "op", "right", "type"}
            or not {"name", "left", "op", "right"}.issubset(rule)
        ):
            raise ValueError(
                "Structured rules need name, left, op and right only, with optional type"
            )
        name, left, right = rule["name"], rule["left"], rule["right"]
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Structured rule names must be nonempty and unique")
        if (
            not isinstance(left, str)
            or not isinstance(right, str)
            or left not in visible_columns
            or right not in visible_columns
        ):
            raise ValueError("Structured rules can reference only visible columns")
        if left not in schema and right not in schema:
            raise ValueError("Structured rules need at least one editable schema column")
        if not isinstance(rule["op"], str) or rule["op"] not in _OPS:
            raise ValueError("Structured rule operator must be eq, ne, lt, le, gt or ge")
        kind = rule.get("type")
        if "type" not in rule:
            types = {schema[column]["type"] for column in (left, right) if column in schema}
            types = {"numeric" if value in {"integer", "number"} else value for value in types}
            if len(types) != 1:
                raise ValueError(
                    "Structured rules with incompatible schema types need an explicit type"
                )
            kind = next(iter(types))
        if not isinstance(kind, str) or kind not in {"numeric", "datetime", "string"}:
            raise ValueError("Structured rule type must be numeric, datetime or string")
        copied = copy.deepcopy(rule)
        copied["type"] = kind
        rules.append(copied)
        names.add(name)
    return rules


def check_rules(row: dict, schema: dict, rules: list) -> list[tuple[str, str, str]]:
    """Return failed rule names, editable report columns, and explicit reasons."""
    failures = []
    for rule in rules:
        left, right = rule["left"], rule["right"]
        report_column = left if left in schema else right
        values = []
        for column in (left, right):
            value = row.get(column)
            spec = schema.get(column, {})
            if rule["type"] == "numeric":
                value = _decimal(value, spec)
            elif rule["type"] == "datetime":
                value = _date(value, spec)
            elif not isinstance(value, str):
                value = None
            values.append(value)
        if any(value is None for value in values) or (
            rule["type"] == "datetime"
            and (values[0].utcoffset() is None) != (values[1].utcoffset() is None)
        ):
            reason = f"Unable to evaluate rule {rule['name']}: missing or unparseable comparable operands"
        elif _OPS[rule["op"]](*values):
            continue
        else:
            reason = f"Rule {rule['name']} failed: {left} {rule['op']} {right}"
        failures.append((rule["name"], report_column, reason))
    return failures
