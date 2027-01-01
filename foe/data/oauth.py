"""
foe/data/oauth.py

Google OAuth for DataEngine, framework-free. DataEngine exposes these
functions as static methods (DataEngine.build_auth_url etc.); this module is
an implementation detail of foe.data.

The PKCE verifier and any caller-supplied extra_state are encoded into
the OAuth `state` parameter itself, which Google echoes back on the
callback verbatim. This means NO server-side session storage is
required to survive the redirect -- useful for a framework whose
redirect can start a fresh session with no prior state available
(e.g. Streamlit), and for a stateless serverless callback handler.

client_id/client_secret/redirect_uri are deliberately NOT put in
state: state travels through the browser (URL bar, history, proxy and
access logs, a Referer header if the callback page later navigates
elsewhere), which is not where a confidential OAuth client secret
should ever appear. The caller already has these values -- it passed
them to build_auth_url -- so exchange_code asks for them again
directly rather than round-tripping them through the browser.

Caveat: the verifier itself still travels in that same URL, alongside
`code` on the callback request. Standard PKCE keeps the verifier out
of any URL entirely (held in server-side session/app memory, sent
only in the token-exchange POST body), specifically so that someone
who can observe the redirect chain doesn't also get the verifier.
Putting it in `state` narrows that protection -- accepted here as the
default cost of needing no server-side session at all.

Hashing the verifier before putting it in state does NOT fix this: at
exchange time Google's token endpoint needs the RAW verifier (it
hashes it itself and compares to the code_challenge sent earlier), so
a caller holding only a hash could never complete the exchange.
Hashing is a mitigation for values you only ever compare, not for a
secret a third party must receive verbatim.

A caller with real session storage and a stricter threat model should
instead: (1) keep the `verifier` build_auth_url returns entirely out of
`extra_state`, storing it server-side themselves; (2) pass it to
exchange_code(..., verifier=...) directly, which always overrides
whatever (if anything) is in `state`. This keeps the actual secret out
of the browser while state still optionally carries it for callers
who have nowhere else to put it.

extra_state is entirely caller-controlled and travels through the
browser the same way -- never put a secret in it either.
"""

from __future__ import annotations

import base64
import json
import urllib.parse
from typing import TYPE_CHECKING, List, Optional, Tuple

if TYPE_CHECKING:
    from google.oauth2.credentials import Credentials

try:
    from google.auth.transport.requests import Request as _GoogleAuthRequest
    from google.oauth2.credentials import Credentials as _Credentials
    from google_auth_oauthlib.flow import Flow as _Flow

    _OAUTH_AVAILABLE = True
except ImportError:
    _OAUTH_AVAILABLE = False


DEFAULT_SCOPES = [
    "https://www.googleapis.com/auth/bigquery",
    "https://www.googleapis.com/auth/cloud-platform.read-only",
]


def _require_oauth_deps() -> None:
    if not _OAUTH_AVAILABLE:
        raise ImportError(
            "DataEngine's BigQuery/OAuth features require the optional 'bigquery' extra. "
            "Install with: pip install 'foe[bigquery]'"
        )


def build_auth_url(
    client_id: str,
    client_secret: str,
    redirect_uri: str,
    scopes: Optional[List[str]] = None,
    extra_state: Optional[dict] = None,
) -> Tuple[str, str]:
    """
    Builds the Google OAuth consent URL. Returns (auth_url, verifier).
    `verifier` is embedded in auth_url's `state` param by default (see
    this module's docstring) so a caller with no session storage can
    ignore the returned value -- exchange_code() finds it.
    A caller that wants the verifier off the browser round-trip should
    store the returned value itself and pass it to
    exchange_code(..., verifier=...) instead.

    `extra_state` is any caller-defined dict that should survive the
    redirect -- decoded back out by exchange_code(). Never put secrets
    in it; like the verifier, it travels through the browser.
    """
    _require_oauth_deps()
    config = _client_config(client_id, client_secret, redirect_uri)
    flow = _Flow.from_client_config(
        config, scopes=scopes or DEFAULT_SCOPES, redirect_uri=redirect_uri)

    auth_url, _ = flow.authorization_url(
        access_type="offline",
        include_granted_scopes="true",
        prompt="consent",
    )

    verifier: str = getattr(flow, "code_verifier", None) or ""
    state_data = json.dumps({"verifier": verifier, "extra": extra_state or {}})
    encoded = base64.urlsafe_b64encode(state_data.encode()).decode().rstrip("=")

    parsed = urllib.parse.urlparse(auth_url)
    qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
    qs["state"] = [encoded]
    new_query = urllib.parse.urlencode({k: v[0] for k, v in qs.items()})
    return urllib.parse.urlunparse(parsed._replace(query=new_query)), verifier


def exchange_code(
    code: str,
    state: str,
    client_id: str,
    client_secret: str,
    redirect_uri: str,
    verifier: Optional[str] = None,
) -> Tuple[Credentials, dict]:
    """
    Exchanges an OAuth callback `code` for Credentials. client_id/
    client_secret/redirect_uri must be the same values passed to
    build_auth_url -- they are read from the caller's own config, not
    from `state` (state carries only the PKCE verifier and extra_state;
    see this module's docstring for why the secret never travels
    through the browser).

    `verifier`, if given, overrides whatever `state` carries -- pass
    the value returned by build_auth_url here, from your own
    server-side storage, to keep it off the browser round-trip entirely.
    In that case `state` no longer needs to decode to anything
    meaningful (a caller doing its own CSRF/state handling can pass
    state="" here) -- a malformed/empty state is treated as carrying no
    verifier and no extra_state rather than raising, so the override
    path is fully independent of state's format. Omit `verifier` to
    fall back to state's copy (the default, session-free path) --
    there it must be Google's untouched echo of build_auth_url's state.
    Returns (credentials, extra_state) -- extra_state is whatever dict
    was passed to build_auth_url's extra_state, decoded back out (or
    {} when state didn't decode).
    """
    _require_oauth_deps()
    try:
        padding = 4 - len(state) % 4
        padded = state + ("=" * (padding % 4))
        state_data = json.loads(base64.urlsafe_b64decode(padded).decode())
    except Exception:
        state_data = {}
    verifier = verifier or state_data.get("verifier") or None
    extra_state = state_data.get("extra", {}) or {}

    config = _client_config(client_id, client_secret, redirect_uri)
    flow = _Flow.from_client_config(
        config, scopes=DEFAULT_SCOPES, redirect_uri=redirect_uri)
    fetch_kwargs = {"code": code}
    if verifier:
        fetch_kwargs["code_verifier"] = verifier
    flow.fetch_token(**fetch_kwargs)
    return flow.credentials, extra_state


def refresh_if_expired(credentials: Credentials) -> Credentials:
    """Refreshes `credentials` in place if expired and a refresh_token is available."""
    _require_oauth_deps()
    if credentials.expired and credentials.refresh_token:
        credentials.refresh(_GoogleAuthRequest())
    return credentials


def credentials_to_dict(credentials: Credentials) -> dict:
    """JSON-safe representation of Credentials, for a caller's own session/token storage."""
    return {
        "token": credentials.token,
        "refresh_token": credentials.refresh_token,
        "token_uri": credentials.token_uri,
        "client_id": credentials.client_id,
        "client_secret": credentials.client_secret,
        "scopes": list(credentials.scopes) if credentials.scopes else [],
    }


def credentials_from_dict(data: dict) -> Credentials:
    """Rebuilds Credentials from credentials_to_dict's output."""
    _require_oauth_deps()
    return _Credentials(
        token=data["token"],
        refresh_token=data.get("refresh_token"),
        token_uri=data.get("token_uri"),
        client_id=data.get("client_id"),
        client_secret=data.get("client_secret"),
        scopes=data.get("scopes"),
    )


def _client_config(client_id: str, client_secret: str, redirect_uri: str) -> dict:
    return {
        "web": {
            "client_id": client_id,
            "client_secret": client_secret,
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": [redirect_uri],
        }
    }
