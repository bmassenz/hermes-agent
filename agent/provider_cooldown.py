"""Profile-wide circuit breaker for exhausted provider/account routes.

Hermes' historical ``_rate_limited_until`` flag is attached to one ``AIAgent``.
That helps a cached gateway session, but every cron fire constructs a fresh
agent and can repeat a request that another session already proved cannot
succeed.  This module stores only small, non-secret failure records below the
active ``HERMES_HOME`` so CLI, gateway, and cron processes share that evidence.

Circuits are keyed by provider/account route, not model: account rate limits,
billing exhaustion, and rejected credentials normally affect every model on the
route.  Named custom providers use their canonical ``custom:<name>`` pool
identity; anonymous custom endpoints use a hash of their normalized base URL.

No request is made solely to probe a circuit.  Once a finite cooldown expires,
one natural request acquires an atomic cross-process half-open lease.  Other
callers continue through their configured fallback chains until that request
returns usable content or the lease expires.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Iterator

from utils import atomic_replace

logger = logging.getLogger(__name__)

_SCHEMA_VERSION = 1
_STATE_SUBDIR = ("rate_limits", "providers")
_MAX_COOLDOWN_SECONDS = 7 * 24 * 60 * 60.0
_PROBE_LEASE_SECONDS = 10 * 60.0

# Deliberate fixed safety defaults. Provider reset metadata wins whenever it is
# available. Behavioral user configuration belongs in config.yaml, not new
# HERMES_* environment variables (AGENTS.md contribution contract).
_DEFAULT_COOLDOWN_SECONDS = {
    "rate_limit": 15 * 60.0,
    "billing": 60 * 60.0,
    "auth": 5 * 60.0,
}
_SUPPORTED_REASONS = frozenset(
    {*_DEFAULT_COOLDOWN_SECONDS, "auth_permanent"}
)

_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[str, threading.RLock] = {}


@dataclass(frozen=True)
class ProviderCooldownAdmission:
    """Decision and request token returned by :func:`admit_provider_request`."""

    allowed: bool
    remaining: float = 0.0
    reason: str = ""
    route_id: str = ""
    generation: str | None = None
    probe_id: str | None = None
    permanent: bool = False


def _reason_value(reason: Any) -> str:
    value = getattr(reason, "value", reason)
    return str(value or "").strip().lower()


def _normalize_provider(provider: Any) -> str:
    return str(provider or "").strip().lower()


def _normalize_custom_name(value: Any) -> str:
    return str(value or "").strip().lower().replace(" ", "-")


def _normalize_model(model: Any) -> str:
    return str(model or "").strip()


def _base_url_digest(base_url: Any) -> str:
    raw = str(base_url or "").strip()
    if not raw:
        return hashlib.sha256(b"<missing-base-url>").hexdigest()
    try:
        from hermes_cli.route_identity import normalize_route_base_url

        raw = normalize_route_base_url(raw)
    except Exception:
        raw = raw.rstrip("/")
    return hashlib.sha256(
        raw.encode("utf-8", errors="surrogatepass")
    ).hexdigest()


def _named_custom_provider(value: str) -> bool:
    if not value or value in {"auto", "custom"}:
        return False
    try:
        from hermes_cli.runtime_provider import has_named_custom_provider

        return bool(has_named_custom_provider(value))
    except Exception:
        return False


def canonical_provider_route(
    provider: Any,
    base_url: Any = "",
    *,
    requested_provider: Any = "",
) -> str:
    """Return one stable, non-secret provider/account route identity.

    Runtime resolution represents a named custom primary as
    ``provider="custom", requested_provider="<name>"``. Fallback activation
    historically keeps the configured name in both fields. Resolve both shapes
    to the same ``custom:<name>`` identity, including the supported case where
    two named custom providers share one HTTP endpoint but use different keys.
    """

    provider_value = _normalize_provider(provider)
    requested_value = _normalize_provider(requested_provider)
    if not provider_value:
        return ""
    if provider_value.startswith("custom:"):
        return provider_value

    custom_name = ""
    if provider_value == "custom":
        if _named_custom_provider(requested_value):
            custom_name = requested_value
    elif _named_custom_provider(provider_value):
        custom_name = provider_value
    elif _named_custom_provider(requested_value):
        custom_name = requested_value

    if provider_value == "custom" or custom_name:
        try:
            from agent.credential_pool import get_custom_provider_pool_key

            pool_key = get_custom_provider_pool_key(
                str(base_url or ""),
                provider_name=custom_name or None,
            )
            if pool_key:
                return pool_key.strip().lower()
        except Exception:
            pass
        if custom_name:
            return f"custom:{_normalize_custom_name(custom_name)}"
        return f"custom-url:{_base_url_digest(base_url)}"

    # Canonicalize built-in aliases (google -> gemini, claude -> anthropic,
    # etc.) without allowing a resolution/auth failure to break admission.
    try:
        from hermes_cli.auth import resolve_provider

        canonical = resolve_provider(provider_value)
        if canonical and canonical != "auto":
            provider_value = canonical.strip().lower()
    except Exception:
        pass
    return provider_value


def _state_dir() -> Path:
    try:
        from hermes_constants import get_hermes_home

        base = Path(get_hermes_home())
    except Exception:
        base = Path(os.path.expanduser("~")) / ".hermes"
    return base.joinpath(*_STATE_SUBDIR)


def _state_path(route_id: str) -> Path:
    route_hash = hashlib.sha256(
        route_id.encode("utf-8", errors="surrogatepass")
    ).hexdigest()[:24]
    return _state_dir() / f"{route_hash}.json"


def _lock_path(state_path: Path) -> Path:
    return state_path.with_suffix(".lock")


def _thread_lock(path: Path) -> threading.RLock:
    key = str(path)
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _THREAD_LOCKS[key] = lock
        return lock


@contextmanager
def _locked_state(path: Path) -> Iterator[None]:
    """Serialize a route's read-modify-write transitions across processes."""

    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = _lock_path(path)
    with _thread_lock(lock_path):
        with lock_path.open("a+b") as handle:
            # Windows byte-range locks require at least one byte.
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _read_state(path: Path) -> dict[str, Any] | None:
    try:
        with path.open(encoding="utf-8") as handle:
            state = json.load(handle)
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        # Advisory local state fails open. Remove corrupt content while holding
        # the route lock so a later healthy write starts from a clean file.
        try:
            path.unlink()
        except OSError:
            pass
        return None
    if not isinstance(state, dict) or state.get("schema_version") != _SCHEMA_VERSION:
        return None
    return state


def _write_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(state, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        atomic_replace(tmp_path, str(path))
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _coerce_reset_at(value: Any, now: float) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    # Some provider bodies return epoch milliseconds.
    if parsed > now * 100:
        parsed /= 1000.0
    return parsed if parsed > now else None


def _coerce_retry_after(value: Any, now: float) -> float | None:
    if value is None:
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        try:
            parsed_dt = parsedate_to_datetime(str(value))
            if parsed_dt.tzinfo is None:
                parsed_dt = parsed_dt.astimezone()
            seconds = parsed_dt.timestamp() - now
        except (TypeError, ValueError, OverflowError):
            return None
    return now + seconds if seconds > 0 else None


def cooldown_seconds_for_reason(reason: Any) -> float | None:
    """Return the finite default duration for a supported failover reason."""

    return _DEFAULT_COOLDOWN_SECONDS.get(_reason_value(reason))


def record_provider_cooldown(
    provider: Any,
    model: Any = "",
    base_url: Any = "",
    *,
    requested_provider: Any = "",
    reason: Any,
    cooldown_seconds: float | None = None,
    reset_at: Any = None,
    retry_after: Any = None,
    status_code: int | None = None,
    now: float | None = None,
) -> str | None:
    """Open/re-open a provider route and return its new generation token.

    Only account-level rate, billing, and auth reasons are supported.
    ``upstream_rate_limit``, overload, transport, and server failures are
    ignored because they do not prove the user's account route is unavailable.
    """

    route_id = canonical_provider_route(
        provider,
        base_url,
        requested_provider=requested_provider,
    )
    reason_value = _reason_value(reason)
    if not route_id or reason_value not in _SUPPORTED_REASONS:
        return None

    recorded_at = time.time() if now is None else float(now)
    permanent = reason_value == "auth_permanent"
    cooldown_until: float | None = None
    reset_deadline: float | None = None
    retry_deadline: float | None = None
    if not permanent:
        duration = (
            cooldown_seconds
            if cooldown_seconds is not None
            else cooldown_seconds_for_reason(reason_value)
        )
        try:
            duration_value = float(duration) if duration is not None else 0.0
        except (TypeError, ValueError):
            return None
        if duration_value <= 0:
            return None
        reset_deadline = _coerce_reset_at(reset_at, recorded_at)
        retry_deadline = _coerce_retry_after(retry_after, recorded_at)
        authoritative_deadlines = []
        if reset_deadline is not None:
            authoritative_deadlines.append(reset_deadline)
        if retry_deadline is not None:
            authoritative_deadlines.append(retry_deadline)
        # Provider metadata describes the actual account reset and therefore
        # replaces (rather than merely extending) our conservative default.
        # When both signals exist, use the later one so we do not probe before
        # either provider-advertised gate has opened.
        selected_deadline = (
            max(authoritative_deadlines)
            if authoritative_deadlines
            else recorded_at + duration_value
        )
        cooldown_until = min(
            selected_deadline,
            recorded_at + _MAX_COOLDOWN_SECONDS,
        )

    path = _state_path(route_id)
    generation = uuid.uuid4().hex
    try:
        with _locked_state(path):
            existing = _read_state(path)
            if existing is not None:
                if bool(existing.get("permanent")):
                    permanent = True
                    cooldown_until = None
                    reason_value = str(
                        existing.get("reason") or "auth_permanent"
                    )
                elif not permanent and cooldown_until is not None:
                    try:
                        cooldown_until = max(
                            cooldown_until,
                            float(existing.get("cooldown_until") or 0),
                        )
                    except (TypeError, ValueError):
                        pass
            state = {
                "schema_version": _SCHEMA_VERSION,
                "route_id": route_id,
                "provider": _normalize_provider(provider),
                "requested_provider": _normalize_provider(requested_provider),
                "last_model": _normalize_model(model),
                "reason": reason_value,
                "generation": generation,
                "recorded_at": recorded_at,
                "cooldown_until": cooldown_until,
                "permanent": permanent,
                "status_code": status_code,
                "reset_at": reset_deadline,
                "retry_after_at": retry_deadline,
                "probe_id": None,
                "probe_lease_until": 0.0,
            }
            _write_state(path, state)
    except Exception as exc:
        logger.debug(
            "Failed to record provider cooldown for %s: %s",
            route_id,
            exc,
        )
        return None

    if permanent:
        logger.warning(
            "Provider route disabled until re-auth/reset: %s reason=%s",
            route_id,
            reason_value,
        )
    else:
        logger.info(
            "Provider cooling down: %s reason=%s remaining=%.0fs",
            route_id,
            reason_value,
            max(0.0, float(cooldown_until or 0) - recorded_at),
        )
    return generation


def admit_provider_request(
    provider: Any,
    model: Any = "",
    base_url: Any = "",
    *,
    requested_provider: Any = "",
    now: float | None = None,
    probe_lease_seconds: float = _PROBE_LEASE_SECONDS,
) -> ProviderCooldownAdmission:
    """Atomically decide whether one real request may use a provider route."""

    route_id = canonical_provider_route(
        provider,
        base_url,
        requested_provider=requested_provider,
    )
    if not route_id:
        return ProviderCooldownAdmission(allowed=True)
    current_time = time.time() if now is None else float(now)
    try:
        lease_seconds = min(
            max(float(probe_lease_seconds), 1.0),
            _MAX_COOLDOWN_SECONDS,
        )
    except (TypeError, ValueError):
        lease_seconds = _PROBE_LEASE_SECONDS
    path = _state_path(route_id)
    try:
        with _locked_state(path):
            state = _read_state(path)
            if state is None:
                return ProviderCooldownAdmission(
                    allowed=True,
                    route_id=route_id,
                )
            reason = str(state.get("reason") or "")
            generation = str(state.get("generation") or "") or None
            if bool(state.get("permanent")):
                return ProviderCooldownAdmission(
                    allowed=False,
                    reason=reason,
                    route_id=route_id,
                    generation=generation,
                    permanent=True,
                )
            try:
                cooldown_until = float(state.get("cooldown_until") or 0)
            except (TypeError, ValueError):
                cooldown_until = 0.0
            if cooldown_until > current_time:
                return ProviderCooldownAdmission(
                    allowed=False,
                    remaining=cooldown_until - current_time,
                    reason=reason,
                    route_id=route_id,
                    generation=generation,
                )
            try:
                probe_lease_until = float(state.get("probe_lease_until") or 0)
            except (TypeError, ValueError):
                probe_lease_until = 0.0
            existing_probe_id = str(state.get("probe_id") or "")
            if existing_probe_id and probe_lease_until > current_time:
                return ProviderCooldownAdmission(
                    allowed=False,
                    remaining=probe_lease_until - current_time,
                    reason=reason,
                    route_id=route_id,
                    generation=generation,
                )
            probe_id = uuid.uuid4().hex
            state["probe_id"] = probe_id
            state["probe_lease_until"] = current_time + lease_seconds
            state["probe_model"] = _normalize_model(model)
            _write_state(path, state)
            return ProviderCooldownAdmission(
                allowed=True,
                reason=reason,
                route_id=route_id,
                generation=generation,
                probe_id=probe_id,
            )
    except Exception as exc:
        # The circuit is an amplification guard, not a new single point of
        # failure. Local state I/O failures therefore fail open.
        logger.debug(
            "Failed to inspect provider cooldown for %s: %s",
            route_id,
            exc,
        )
        return ProviderCooldownAdmission(
            allowed=True,
            route_id=route_id,
        )


def clear_provider_cooldown(
    provider: Any,
    model: Any = "",
    base_url: Any = "",
    *,
    requested_provider: Any = "",
    probe_id: str | None = None,
    generation: str | None = None,
    success_started_at: float | None = None,
) -> bool:
    """Clear matching failure evidence after one usable provider response."""

    route_id = canonical_provider_route(
        provider,
        base_url,
        requested_provider=requested_provider,
    )
    if not route_id:
        return False
    path = _state_path(route_id)
    try:
        with _locked_state(path):
            state = _read_state(path)
            if state is None:
                return False
            state_generation = str(state.get("generation") or "") or None
            if generation is not None and generation != state_generation:
                return False
            state_probe_id = str(state.get("probe_id") or "")
            if state_probe_id:
                if not probe_id or probe_id != state_probe_id:
                    return False
            elif probe_id:
                # A newer failure generation replaced this probe.
                return False
            if success_started_at is not None:
                try:
                    if float(state.get("recorded_at") or 0) > float(
                        success_started_at
                    ):
                        return False
                except (TypeError, ValueError):
                    return False
            try:
                path.unlink()
            except FileNotFoundError:
                return False
    except Exception as exc:
        logger.debug(
            "Failed to clear provider cooldown for %s: %s",
            route_id,
            exc,
        )
        return False
    logger.info(
        "Provider recovered; cleared cooldown: %s model=%s",
        route_id,
        _normalize_model(model),
    )
    return True


def reset_provider_cooldown(
    provider: Any,
    base_url: Any = "",
    *,
    requested_provider: Any = "",
) -> bool:
    """Explicit auth/operator reset for one provider route."""

    route_id = canonical_provider_route(
        provider,
        base_url,
        requested_provider=requested_provider,
    )
    if not route_id:
        return False
    path = _state_path(route_id)
    try:
        with _locked_state(path):
            try:
                path.unlink()
                return True
            except FileNotFoundError:
                return False
    except Exception:
        return False


def format_cooldown_remaining(
    seconds: float,
    *,
    permanent: bool = False,
) -> str:
    if permanent:
        return "until re-authentication"
    total = max(0, int(seconds))
    if total < 60:
        return f"{total}s"
    if total < 3600:
        minutes, remainder = divmod(total, 60)
        return f"{minutes}m {remainder}s" if remainder else f"{minutes}m"
    hours, remainder = divmod(total, 3600)
    minutes = remainder // 60
    return f"{hours}h {minutes}m" if minutes else f"{hours}h"


__all__ = [
    "ProviderCooldownAdmission",
    "admit_provider_request",
    "canonical_provider_route",
    "clear_provider_cooldown",
    "cooldown_seconds_for_reason",
    "format_cooldown_remaining",
    "record_provider_cooldown",
    "reset_provider_cooldown",
]
