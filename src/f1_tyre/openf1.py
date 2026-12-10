"""Small, cached client for the public OpenF1 API.

Only race sessions are downloaded.  Responses are cached as JSON so a rerun
does not depend on the network and every modelling input can be inspected.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import pandas as pd
import requests

BASE_URL = "https://api.openf1.org/v1"
RETRY_STATUSES = {429, 500, 502, 503, 504}


class OpenF1Client:
    """Fetch OpenF1 collections with disk caching and bounded retries."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        base_url: str = BASE_URL,
        min_interval_seconds: float = 0.35,
        max_retries: int = 8,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.base_url = base_url.rstrip("/")
        self.min_interval_seconds = min_interval_seconds
        self.max_retries = max_retries
        self.session = session or requests.Session()
        self.sleep = sleep
        self._last_request_at = 0.0

    def _cache_path(self, endpoint: str, params: dict[str, Any]) -> Path:
        canonical = json.dumps(params, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"{endpoint}-{digest}.json"

    def get(self, endpoint: str, **params: Any) -> list[dict[str, Any]]:
        """Return one API collection, using the cache when available."""
        cache_path = self._cache_path(endpoint, params)
        if cache_path.exists():
            with cache_path.open(encoding="utf-8") as handle:
                payload = json.load(handle)
            if not isinstance(payload, list):
                raise ValueError(f"Cached OpenF1 response is not a list: {cache_path}")
            return payload

        url = f"{self.base_url}/{endpoint}"
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            elapsed = time.monotonic() - self._last_request_at
            if elapsed < self.min_interval_seconds:
                self.sleep(self.min_interval_seconds - elapsed)
            try:
                response = self.session.get(url, params=params, timeout=30)
                self._last_request_at = time.monotonic()
            except requests.RequestException as exc:  # network error: retry below
                last_error = exc
                if attempt == self.max_retries:
                    raise
                self.sleep(min(2**attempt, 30))
                continue

            if response.status_code in RETRY_STATUSES and attempt < self.max_retries:
                retry_after = response.headers.get("Retry-After")
                try:
                    delay = float(retry_after) if retry_after else min(2**attempt, 30)
                except ValueError:
                    delay = min(2**attempt, 30)
                self.sleep(max(delay, 0.1))
                continue

            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, list):
                raise ValueError(f"OpenF1 returned a non-list payload for {endpoint}: {payload!r}")

            temporary = cache_path.with_suffix(".tmp")
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            temporary.replace(cache_path)
            return payload

        raise RuntimeError(f"OpenF1 request failed for {endpoint}") from last_error

    def fetch_race_dataset(
        self,
        seasons: Iterable[int],
        *,
        progress: Callable[[str], None] | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Download sessions, laps, stints and weather for race sessions."""
        session_rows: list[dict[str, Any]] = []
        for season in seasons:
            rows = self.get("sessions", year=int(season), session_name="Race")
            session_rows.extend(row for row in rows if not row.get("is_cancelled", False))
        sessions = pd.DataFrame(session_rows)
        if sessions.empty:
            raise ValueError(f"No OpenF1 race sessions found for seasons {list(seasons)!r}")
        sessions = sessions.drop_duplicates("session_key").sort_values("date_start")

        collections: dict[str, list[dict[str, Any]]] = {
            "laps": [],
            "stints": [],
            "weather": [],
            "race_control": [],
        }
        total = len(sessions)
        for index, session_key in enumerate(sessions["session_key"].astype(int), start=1):
            if progress:
                progress(f"OpenF1 race {index}/{total} (session {session_key})")
            for endpoint in collections:
                collections[endpoint].extend(self.get(endpoint, session_key=session_key))

        return {
            "sessions": sessions.reset_index(drop=True),
            **{name: pd.DataFrame(rows) for name, rows in collections.items()},
        }
