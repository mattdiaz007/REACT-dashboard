"""Enrollment-aware scheduled check-in counting for REACT monitoring views.

Only filter a partial enrollment day if both the actual enrollment timestamp
and each slot's scheduled time are present. Never fabricate eligibility.
"""
import pandas as pd

ENROLLMENT_KEYS = (
    "enrolled_at", "enrollment_at", "enrollment_datetime", "enrollment_time",
    "enrolled_on", "enrollment_date", "started_at", "study_started_at",
)
SLOT_TIME_KEYS = (
    "scheduled_at", "scheduled_for", "scheduled_time", "slot_at",
    "starts_at", "start_at", "time", "at",
)


def _timestamp(value, date=None, timezone="America/New_York"):
    if value is None or isinstance(value, (dict, list)) or str(value).strip() == "":
        return pd.NaT
    try:
        # Time-of-day values need a known local date.
        if isinstance(value, str) and len(value.strip()) <= 8 and ":" in value and date is not None:
            value = f"{date} {value.strip()}"
        result = pd.Timestamp(value)
        if result.tzinfo is None:
            result = result.tz_localize(timezone, ambiguous="NaT", nonexistent="NaT")
        else:
            result = result.tz_convert(timezone)
        return result
    except (ValueError, TypeError, OverflowError):
        return pd.NaT


def enrollment_time(*records, timezone="America/New_York"):
    """Read only explicit timestamp-bearing fields, including nested enrollment metadata."""
    for record in records:
        if not isinstance(record, dict):
            continue
        for source in (record, record.get("enrollment"), record.get("participant")):
            if not isinstance(source, dict):
                continue
            for key in ENROLLMENT_KEYS:
                if source.get(key) is not None:
                    ts = _timestamp(source[key], timezone=timezone)
                    # Date-only metadata is insufficient for an enrollment-day cutoff.
                    if pd.notna(ts) and not (isinstance(source[key], str) and len(source[key].strip()) <= 10):
                        return ts
    return pd.NaT


def eligible_slots(day, enrolled_at, timezone="America/New_York"):
    """Return (eligible slot IDs, reliable) for a day.

    None IDs means the backend does not expose enough timing data to filter
    enrollment day; callers should label its denominator unavailable.
    """
    slots = day.get("slots") or []
    day_date = pd.to_datetime(day.get("local_date"), errors="coerce")
    if pd.isna(day_date):
        return None, False
    date = day_date.date()
    if pd.isna(enrolled_at):
        # The timeline marks study_day 1+ as full post-enrollment days.
        try:
            if int(day.get("study_day")) >= 1:
                return set(range(len(slots))), True
        except (TypeError, ValueError):
            pass
        return None, False
    if date < enrolled_at.date():
        return set(), True
    if date > enrolled_at.date():
        return set(range(len(slots))), True
    selected = set()
    for idx, slot in enumerate(slots):
        if not isinstance(slot, dict):
            return None, False
        stamp = pd.NaT
        for key in SLOT_TIME_KEYS:
            if slot.get(key) is not None:
                stamp = _timestamp(slot[key], date=date, timezone=timezone)
                if pd.notna(stamp):
                    break
        if pd.isna(stamp):
            return None, False
        if stamp >= enrolled_at:
            selected.add(idx)
    return selected, True


def slot_identifier(slot, index):
    if isinstance(slot, dict):
        for key in ("slot", "slot_id", "index", "number"):
            if slot.get(key) is not None:
                return slot[key]
    return index


def eligible_slot_keys(day, enrolled_at, timezone="America/New_York"):
    indices, reliable = eligible_slots(day, enrolled_at, timezone)
    if not reliable:
        return None
    slots = day.get("slots") or []
    return {str(slot_identifier(slots[i], i)) for i in indices}
