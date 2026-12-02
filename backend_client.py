from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd
import streamlit as st


LOCAL_TIMEZONE = "America/New_York"


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MOCK_PATH = BASE_DIR / "data" / "mock_backend_health.json"

BACKEND_BASE_URL = "https://react-backend-prod-8db300645555.herokuapp.com"
PARTICIPANTS_URL = f"{BACKEND_BASE_URL}/dashboard/participants/"
LATENCY_EVENTS_URL = f"{BACKEND_BASE_URL}/dashboard/latency-events/?limit=500"
MONITOR_COHORT_URL = f"{BACKEND_BASE_URL}/api/monitor/cohort"
MONITOR_ALERTS_URL = f"{BACKEND_BASE_URL}/api/monitor/alerts"
MONITOR_GRID_URL = f"{BACKEND_BASE_URL}/api/monitor/grid"


def _read_json(url: str, api_key: str) -> Any:
    request = Request(
        url,
        headers={
            "Accept": "application/json",
            "X-API-Key": api_key,
        },
        method="GET",
    )

    try:
        with urlopen(request, timeout=15) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise RuntimeError(f"Backend returned HTTP {exc.code} for {url}") from exc
    except URLError as exc:
        raise RuntimeError(f"Could not reach backend: {exc.reason}") from exc


def _load_mock() -> list[dict[str, Any]]:
    with DEFAULT_MOCK_PATH.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    if not isinstance(payload, list):
        raise ValueError("Mock backend file must contain a JSON list.")

    return payload


def _load_live(api_key: str) -> list[dict[str, Any]]:
    participants = _read_json(PARTICIPANTS_URL, api_key)
    latency_events = _read_json(LATENCY_EVENTS_URL, api_key)

    if not isinstance(participants, list):
        raise ValueError("Participants endpoint did not return a JSON list.")
    if not isinstance(latency_events, list):
        raise ValueError("Latency endpoint did not return a JSON list.")

    participant_map: dict[Any, dict[str, Any]] = {}
    for row in participants:
        key = row.get("participant_id") or row.get("user_id")
        participant_map[key] = dict(row)

    combined_rows: list[dict[str, Any]] = []
    event_keys = set()

    for event in latency_events:
        key = event.get("participant_id") or event.get("user_id")
        event_keys.add(key)
        combined = participant_map.get(key, {}).copy()
        combined.update(event)
        # Preserve raw event provenance before participant snapshots are merged.
        combined["weekly_event"] = dict(event)
        combined_rows.append(combined)

    for key, row in participant_map.items():
        if key not in event_keys:
            combined_rows.append({**row, "weekly_event": None})

    return combined_rows



def _classify_demo_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Identify obvious live test/demo records from backend metadata.

    This is an interim safeguard until the backend supplies an explicit
    participant-type field. Strong test markers currently include:
    - reserved @example.invalid email addresses
    - email local-parts beginning with test/demo
    - simulated prompt message IDs beginning with PROMPT-SIM-
    """
    classified = frame.copy()

    existing_demo = (
        classified["is_demo"].fillna(False).astype(bool)
        if "is_demo" in classified.columns
        else pd.Series(False, index=classified.index, dtype=bool)
    )

    email = classified.get(
        "email",
        pd.Series("", index=classified.index, dtype="object"),
    ).fillna("").astype(str).str.strip().str.lower()

    message_id = classified.get(
        "message_id",
        pd.Series("", index=classified.index, dtype="object"),
    ).fillna("").astype(str).str.strip().str.upper()

    participant_id = classified.get(
        "participant_id",
        pd.Series("", index=classified.index, dtype="object"),
    ).fillna("").astype(str).str.strip().str.lower()

    user_id = classified.get(
        "user_id",
        pd.Series("", index=classified.index, dtype="object"),
    ).fillna("").astype(str).str.strip().str.lower()

    reserved_test_email = email.str.endswith("@example.invalid")
    named_test_email = email.str.match(r"^(test|demo)([-+_.]|@)")
    simulated_prompt = message_id.str.startswith("PROMPT-SIM-")
    named_test_participant = participant_id.str.match(r"^(test|demo)([-_:.]|$)")
    named_test_user = user_id.str.match(r"^(test|demo)([-_:.]|$)")

    classified["is_demo"] = (
        existing_demo
        | reserved_test_email
        | named_test_email
        | simulated_prompt
        | named_test_participant
        | named_test_user
    )

    reasons = []
    for idx in classified.index:
        row_reasons = []
        if bool(existing_demo.loc[idx]):
            row_reasons.append("backend flag")
        if bool(reserved_test_email.loc[idx]):
            row_reasons.append("reserved test email")
        elif bool(named_test_email.loc[idx]):
            row_reasons.append("test/demo email")
        if bool(simulated_prompt.loc[idx]):
            row_reasons.append("simulated prompt id")
        if bool(named_test_participant.loc[idx]):
            row_reasons.append("test/demo participant id")
        if bool(named_test_user.loc[idx]):
            row_reasons.append("test/demo user id")
        reasons.append("; ".join(row_reasons))

    classified["demo_reason"] = reasons
    return classified

def load_backend_health(use_mock: Optional[bool] = None) -> tuple[pd.DataFrame, str]:
    """Load either the live backend or seed/mock backend data explicitly.

    When ``use_mock`` is None, preserve the environment-variable behavior for
    backward compatibility. Passing True/False lets the dashboard's global
    Data mode switch control the source without silently mixing modes.
    """
    if use_mock is None:
        use_mock = os.getenv("REACT_USE_MOCK_DATA", "false").strip().lower() in {
            "1", "true", "yes", "on"
        }

    if use_mock:
        records = _load_mock()
        source = "seed data"
        is_seed_data = True
    else:
        api_key = os.getenv("REACT_DASHBOARD_API_KEY", "").strip()
        if not api_key:
            try:
                api_key = str(st.secrets["REACT_DASHBOARD_API_KEY"]).strip()
            except Exception:
                api_key = ""

        if not api_key:
            raise RuntimeError(
                "REACT_DASHBOARD_API_KEY is not configured."
            )
        records = _load_live(api_key)
        source = "live backend"
        is_seed_data = False

    frame = pd.DataFrame(records)
    frame["data_source"] = source
    frame["is_seed_data"] = is_seed_data

    if is_seed_data:
        frame["is_demo"] = False
        frame["demo_reason"] = ""
    else:
        frame = _classify_demo_rows(frame)

    timestamp_columns = [
        "last_sync_timestamp",
        "last_push_timestamp",
        "last_receipt_timestamp",
        "decision_made_at",
        "push_sent_timestamp",
        "receipt_timestamp",
        "receipt_reported_at",
    ]

    for column in timestamp_columns:
        if column in frame.columns:
            frame[column] = (
                pd.to_datetime(frame[column], errors="coerce", utc=True)
                .dt.tz_convert(LOCAL_TIMEZONE)
            )

    return frame, source

@st.cache_data(ttl=60)
def load_monitor_cohort(phase: str = "all") -> dict[str, Any]:
    """Load the latest cohort monitoring snapshot."""
    api_key = os.getenv("REACT_DASHBOARD_API_KEY", "").strip()

    if not api_key:
        try:
            api_key = str(st.secrets["REACT_DASHBOARD_API_KEY"]).strip()
        except Exception:
            api_key = ""

    if not api_key:
        raise RuntimeError("REACT_DASHBOARD_API_KEY is not configured.")

    return _read_json(
        f"{MONITOR_COHORT_URL}?phase={phase}",
        api_key,
    )


@st.cache_data(ttl=60)
def load_monitor_alerts() -> dict[str, Any]:
    """Load open monitoring alerts."""
    api_key = os.getenv("REACT_DASHBOARD_API_KEY", "").strip()

    if not api_key:
        try:
            api_key = str(st.secrets["REACT_DASHBOARD_API_KEY"]).strip()
        except Exception:
            api_key = ""

    if not api_key:
        raise RuntimeError("REACT_DASHBOARD_API_KEY is not configured.")

    return _read_json(
        MONITOR_ALERTS_URL,
        api_key,
    )

@st.cache_data(ttl=60)
def load_participant_status() -> list[dict[str, Any]]:
    """Load participant push-token presence from the backend."""

    api_key = os.getenv(
        "REACT_DASHBOARD_API_KEY", ""
    ).strip()

    if not api_key:
        try:
            api_key = str(
                st.secrets["REACT_DASHBOARD_API_KEY"]
            ).strip()
        except Exception:
            api_key = ""

    if not api_key:
        raise RuntimeError(
            "REACT_DASHBOARD_API_KEY is not configured."
        )

    return _read_json(PARTICIPANTS_URL, api_key)

@st.cache_data(ttl=60)
def load_monitor_grid(
    metric: str = "slots_covered",
    phase: str = "all",
) -> dict[str, Any]:
    """Load the Stage 2 participant monitoring grid."""

    api_key = os.getenv("REACT_DASHBOARD_API_KEY", "").strip()

    if not api_key:
        try:
            api_key = str(st.secrets["REACT_DASHBOARD_API_KEY"]).strip()
        except Exception:
            api_key = ""

    if not api_key:
        raise RuntimeError(
            "REACT_DASHBOARD_API_KEY is not configured."
        )

    url = (
        f"{MONITOR_GRID_URL}"
        f"?metric={metric}"
        f"&phase={phase}"
    )

    return _read_json(url, api_key)

@st.cache_data(ttl=60)
def load_monitor_participant(user_id: int) -> dict[str, Any]:
    """Load one participant's monitoring rollup, daily metrics, and alerts."""

    api_key = os.getenv("REACT_DASHBOARD_API_KEY", "").strip()

    if not api_key:
        try:
            api_key = str(st.secrets["REACT_DASHBOARD_API_KEY"]).strip()
        except Exception:
            api_key = ""

    if not api_key:
        raise RuntimeError(
            "REACT_DASHBOARD_API_KEY is not configured."
        )

    url = f"{BACKEND_BASE_URL}/api/monitor/participant/{user_id}"

    return _read_json(url, api_key)

@st.cache_data(ttl=60)
def load_monitor_timeline(
    user_id: int,
    local_date: Optional[str] = None,
    days: int = 1,
) -> dict[str, Any]:
    """Load participant timeline data from the monitoring API."""

    api_key = os.getenv("REACT_DASHBOARD_API_KEY", "").strip()

    if not api_key:
        try:
            api_key = str(st.secrets["REACT_DASHBOARD_API_KEY"]).strip()
        except Exception:
            api_key = ""

    if not api_key:
        raise RuntimeError(
            "REACT_DASHBOARD_API_KEY is not configured."
        )

    url = (
        f"{BACKEND_BASE_URL}"
        f"/api/monitor/participant/{user_id}/timeline"
        f"?days={days}"
    )

    if local_date:
        url += f"&date={local_date}"

    return _read_json(url, api_key)


@st.cache_data(ttl=60)
def load_monitor_funnel(
    user_id: int,
) -> dict[str, Any]:
    """Load one participant's whole-study delivery funnel."""

    api_key = os.getenv("REACT_DASHBOARD_API_KEY", "").strip()

    if not api_key:
        try:
            api_key = str(st.secrets["REACT_DASHBOARD_API_KEY"]).strip()
        except Exception:
            api_key = ""

    if not api_key:
        raise RuntimeError(
            "REACT_DASHBOARD_API_KEY is not configured."
        )

    url = (
        f"{BACKEND_BASE_URL}"
        f"/api/monitor/participant/{user_id}/funnel"
    )

    return _read_json(url, api_key)
# Route monitoring calls explicitly by the global Streamlit session mode.
# Keep cached live functions separate so synthetic results never enter live caches.
import synthetic_monitor as _seed_monitor
from functools import wraps

def _seed_mode():
    return st.session_state.get('react_data_mode') == 'Seed'

def _with_seed(live, seed):
    @wraps(live)
    def routed(*args, **kwargs):
        return seed(*args, **kwargs) if _seed_mode() else live(*args, **kwargs)
    return routed

load_monitor_grid = _with_seed(load_monitor_grid, _seed_monitor.grid)
load_monitor_timeline = _with_seed(load_monitor_timeline, _seed_monitor.timeline)
load_monitor_participant = _with_seed(load_monitor_participant, _seed_monitor.participant)
load_monitor_funnel = _with_seed(load_monitor_funnel, _seed_monitor.funnel)
load_monitor_cohort = _with_seed(load_monitor_cohort, _seed_monitor.cohort)
load_monitor_alerts = _with_seed(load_monitor_alerts, _seed_monitor.alerts)
load_participant_status = _with_seed(load_participant_status, _seed_monitor.status)
