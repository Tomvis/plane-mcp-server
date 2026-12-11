import asyncio
import json
import os
import time

import httpx
from fastmcp.server.auth import TokenVerifier
from fastmcp.server.auth.auth import AccessToken
from fastmcp.utilities.logging import get_logger
from starlette.middleware import Middleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = get_logger(__name__)

DEFAULT_PLANE_BASE_URL = "https://api.plane.so"

# Only these answers say anything about the key. A 5xx, 429 or no answer at all
# (Plane still booting) is not a verdict: reporting it as 401 invalid_token made
# clients park the key as rejected and never retry (HERMES-75).
CREDENTIAL_VERDICT_STATUSES = (401, 403)
VALIDATION_RETRY_DELAYS = (1.0, 2.0)
RETRY_AFTER_SECONDS = 30


class PlaneUnavailableError(Exception):
    """Plane could not judge the key; answered as 503, never as 401."""


class PlaneUnavailableMiddleware:
    """Turns PlaneUnavailableError from the auth backend into 503 + Retry-After."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, tracking_send)
        except PlaneUnavailableError as e:
            if started:
                raise
            body = json.dumps(
                {
                    "error": "temporarily_unavailable",
                    "error_description": f"Plane API could not validate the key ({e}); retry later.",
                }
            ).encode()
            await send(
                {
                    "type": "http.response.start",
                    "status": 503,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode()),
                        (b"retry-after", str(RETRY_AFTER_SECONDS).encode()),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body})


class PlaneHeaderAuthProvider(TokenVerifier):
    def __init__(self, required_scopes: list[str] | None = None, timeout_seconds: int = 10):
        super().__init__(required_scopes=required_scopes)
        self.timeout_seconds = timeout_seconds

    def get_middleware(self) -> list:
        # Outermost, so it wraps the AuthenticationMiddleware that calls verify_token.
        return [Middleware(PlaneUnavailableMiddleware), *super().get_middleware()]

    async def _validate_api_key(self, token: str) -> bool:
        """Validate the API key by calling the Plane API.

        True on 200, False on 401/403. Anything else is retried briefly, then
        raises PlaneUnavailableError (served as 503).
        """
        base_url = (os.getenv("PLANE_INTERNAL_BASE_URL") or os.getenv("PLANE_BASE_URL", DEFAULT_PLANE_BASE_URL)).rstrip(
            "/"
        )
        user_url = f"{base_url}/api/v1/users/me/"

        reason = ""
        for delay in (*VALIDATION_RETRY_DELAYS, None):
            try:
                async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                    response = await client.get(
                        user_url,
                        headers={
                            "x-api-key": token,
                            "Content-Type": "application/json",
                        },
                    )
            except httpx.RequestError as e:
                reason = f"request failed: {type(e).__name__}"
            else:
                if response.status_code == 200:
                    return True
                if response.status_code in CREDENTIAL_VERDICT_STATUSES:
                    logger.warning("API key validation failed: %s", response.status_code)
                    return False
                reason = f"HTTP {response.status_code}"
            if delay is None:
                break
            logger.warning("API key validation: Plane unavailable (%s), retrying in %.0fs", reason, delay)
            await asyncio.sleep(delay)
        logger.warning("API key validation: Plane unavailable (%s), answering 503", reason)
        raise PlaneUnavailableError(reason)

    async def verify_token(self, token: str) -> AccessToken | None:
        try:
            from fastmcp.server.dependencies import get_http_headers

            headers = get_http_headers()

            if token:
                workspace_slug = headers.get("x-workspace-slug")
                if not workspace_slug:
                    logger.warning("x-api-key header found but x-workspace-slug is missing")
                    return None

                if not await self._validate_api_key(token):
                    logger.warning("API key validation against Plane API failed")
                    return None

                logger.info("API key validated successfully via Plane API")
                expires_at = int(time.time() + 3600)
                return AccessToken(
                    token=token,
                    client_id="api_key_header_user",
                    scopes=["read", "write"],
                    expires_at=expires_at,
                    claims={
                        "auth_method": "api_key_header",
                        "workspace_slug": workspace_slug,
                    },
                )
        except RuntimeError:
            # No active HTTP request available (e.g., stdio transport)
            logger.debug("No active HTTP request available for header check")
