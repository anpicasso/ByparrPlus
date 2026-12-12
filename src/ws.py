"""
Optional Playwright-over-WebSocket control mode.

Allowed with ``BROWSER_WS_HOST`` (and optional ``BROWSER_WS_PORT``). The browser
launches on demand at the first ``GET /ws_endpoint`` and stays up while clients
connect; ``watch_ws_idle`` closes it after ``BROWSER_WS_IDLE_SECONDS`` without
any client, and the next ``/ws_endpoint`` call relaunches it. ``BROWSER_WS_PATH``
pins the URL path (default ``byparr``) so the endpoint stays predictable across
relaunches; pass an empty ``BROWSER_WS_PATH`` for a random one per launch. The
URL is also on ``app.state.ws_server.ws_endpoint``. Bind it to loopback: the
endpoint grants full browser control with no authentication.

Telemetry prefs are the same ``LAUNCH_PREFS`` as the HTTP path (issue #459);
``launch_server`` measures egress timezone/locale itself through the proxy.
"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

from fastapi import FastAPI
from invisible_playwright import RemoteServer, launch_server

from src.consts import (
    BROWSER_IDLE_POLL_SECONDS,
    BROWSER_LOCALE,
    BROWSER_TIMEZONE,
    BROWSER_WS_AUTOSOLVE,
    BROWSER_WS_HOST,
    BROWSER_WS_IDLE_SECONDS,
    BROWSER_WS_PATH,
    BROWSER_WS_PORT,
    PROXY_PASSWORD,
    PROXY_SERVER,
    PROXY_USERNAME,
)
from src.utils import LAUNCH_PREFS, logger

LAUNCHING: Any = object()  # sentinel while a launch task is in flight


def current_server(app: FastAPI) -> Any:
    """The live server, the in-flight launch sentinel, or None."""
    return getattr(app.state, "ws_server", None)


def _engine_died(app: FastAPI) -> None:
    """Forget a dead browser so the next ``/ws_endpoint`` call relaunches it."""
    if current_server(app) is not LAUNCHING:
        app.state.ws_server = None


def start_ws_server(app: FastAPI) -> RemoteServer | None:
    """Launch the WebSocket browser server and install it on app.state."""
    if not BROWSER_WS_HOST:
        return None
    proxy: dict[str, Any] | None = None
    if PROXY_SERVER:
        proxy = {
            "server": PROXY_SERVER,
            "username": PROXY_USERNAME,
            "password": PROXY_PASSWORD,
        }
    server = launch_server(
        host=BROWSER_WS_HOST,
        port=BROWSER_WS_PORT,
        path=BROWSER_WS_PATH or None,
        headless=True,
        humanize=True,
        locale=BROWSER_LOCALE or "auto",
        timezone=BROWSER_TIMEZONE or "",
        proxy=proxy,
        extra_prefs=LAUNCH_PREFS,
        on_engine_closed=lambda: _engine_died(app),
    )
    app.state.ws_server = server
    logger.info("Playwright WebSocket endpoint: %s", server.ws_endpoint)
    if BROWSER_WS_AUTOSOLVE:
        _arm_page_watchers(server)
    return server


def _arm_page_watchers(server: RemoteServer) -> None:
    """Give every served page the patience /v1 has, without client involvement.

    The server registry sees every dispatcher it announces; wrapping its
    ``register`` lets the process spawn one watcher thread per client page.
    Opt out with ``BROWSER_WS_AUTOSOLVE=false``.
    """
    # ponytail: RemoteEndpoint keeps the registry private; same pinned library
    registry = getattr(getattr(server, "_endpoint", None), "server", None)
    if registry is None:
        logger.debug("WS autosolve unavailable: no dispatcher registry on the server")
        return
    original = registry.register

    def register(obj: Any) -> None:
        original(obj)
        try:
            if getattr(obj, "TYPE", "") == "Page" and not obj.disposed:
                threading.Thread(
                    target=_watch_page, args=(obj,), daemon=True,
                    name="byparr-ws-autosolve",
                ).start()
        except Exception:  # noqa: BLE001 - the watcher must never break serving
            logger.debug("WS autosolve watcher could not start", exc_info=True)

    registry.register = register
    logger.info("WS autosolve armed: every served page gets a watcher")


_WIDGET_PROBE = """
() => {
  const input = document.querySelector('input[name="cf-turnstile-response"]');
  if (!input) return 'none';
  if (input.value) return 'solved';
  const candidates = [];
  const visible = document.querySelector('iframe[src*="challenges.cloudflare.com"]');
  if (visible) candidates.push(visible);
  const wrap = input.parentElement;
  for (const child of wrap ? wrap.children : []) {
    if (child.tagName === 'DIV') candidates.push(child);
  }
  let el = wrap;
  for (let i = 0; i < 4 && el; i++) {
    if (candidates.indexOf(el) < 0) candidates.push(el);
    el = el.parentElement;
  }
  for (const el of candidates) {
    const r = el.getBoundingClientRect();
    if (r.width > 40 && r.height > 20 && r.height < 120 && r.width < 700)
      return r.x + ',' + r.y + ',' + r.width + ',' + r.height;
  }
  return 'none';
}
"""

_POLL_S = 10.0   # quiet time between checks of a quiet page
_CLICK_S = 4.0   # same cooldown between clicks as /v1
_MAX_ERRORS = 3  # consecutive failures before a watcher gives up on its page
_CHECKBOX_INSET = 25
_sleep = time.sleep  # module alias so tests can speed the watcher up


def _watch_page(page: Any) -> None:
    """Wait out and click through the page's own verification widget.

    Runs on its own daemon thread: the ops are blocking engine calls, which
    must never touch the endpoint's loop (the dependency deadlocks there).
    """
    from invisible_playwright._pw._impl._js_handle import parse_value

    errors = 0
    clicks = 0
    logged_solved = False
    while not page.disposed and not _gone(page):
        try:
            frame = getattr(page, "frame", None)
            if frame is None:  # still building
                _sleep(1.0)
                continue
            state = parse_value(frame.op_evaluate({"expression": _WIDGET_PROBE}).get("value"))
            if state == "solved":
                if clicks and not logged_solved:
                    logger.info(
                        "WS autosolve: token landed after our click %d on %s",
                        clicks, getattr(frame, "url", ""),
                    )
                    logged_solved = True
                elif not clicks and not logged_solved:
                    logger.info(
                        "WS autosolve: token landed on its own on %s (no clicks needed)",
                        getattr(frame, "url", ""),
                    )
                    logged_solved = True
                continue  # stand down: keep the quiet 10s cadence
            if state and state != "none":
                x, y, _w, h = (float(v) for v in str(state).split(","))
                if getattr(page, "pointer", None) is None:  # hand not built yet
                    _sleep(1.0)
                    continue
                logger.info(
                    "WS autosolve: interactive widget on %s; clicking",
                    getattr(frame, "url", ""),
                )
                clicks += 1
                page.op_mouse_click({"x": x + _CHECKBOX_INSET, "y": y + h / 2})
                _sleep(_CLICK_S)
                after = parse_value(frame.op_evaluate({"expression": _WIDGET_PROBE}).get("value"))
                logger.info("WS autosolve: click %d done on %s, widget now %s",
                            clicks, getattr(frame, "url", ""), after)
                continue  # re-probe right after a click
            errors = 0
        except Exception as exc:  # noqa: BLE001 - the page moved or died
            errors += 1
            logger.info("WS autosolve: watcher error %d on %s: %s: %s",
                        errors, getattr(getattr(page, "frame", None), "url", "?"),
                        type(exc).__name__, exc)
            if errors >= _MAX_ERRORS:
                return
        _sleep(_POLL_S)


def _gone(page: Any) -> bool:
    gone = getattr(page, "_is_gone", None)
    try:
        return bool(gone()) if callable(gone) else False
    except Exception:  # noqa: BLE001 - a dead engine answers gone
        return True


async def launch_once(app: FastAPI) -> None:
    """Own one launch from creation to install, independent of any request.

    The launch runs on a thread and installs the server on ``app.state``; on
    failure it releases the in-flight slot so the next caller can retry. The
    route awaits this through ``asyncio.shield``: a caller cancelled mid-launch
    (audit M-launch) must not strand or rewind the launch for everyone else.
    """
    try:
        await asyncio.to_thread(start_ws_server, app)
    except Exception:
        if current_server(app) is LAUNCHING:
            app.state.ws_server = None
        raise


async def watch_ws_idle(app: FastAPI, poll_seconds: float = BROWSER_IDLE_POLL_SECONDS) -> None:
    """Close the WebSocket browser after BROWSER_WS_IDLE_SECONDS without clients.

    One task per app, started by the ``/ws_endpoint`` route after a launch; it
    never exits on its own — after closing an idle browser it keeps watching so
    the next generation (the next ``/ws_endpoint`` launch) is swept too (audit M5),
    and a failed close just waits for a fresh idle window and tries again.
    """
    # ponytail: idle detection is sampled; poll<=0 would spin, so clamp it.
    if poll_seconds <= 0:
        poll_seconds = 0.05
    empty_since: float | None = None
    while True:
        await asyncio.sleep(poll_seconds)
        server = getattr(app.state, "ws_server", None)
        if server is None:
            empty_since = None  # wait for the next launch instead of exiting
            continue
        # ponytail: reads invisible-playwright's private RemoteEndpoint.clients;
        # if it ever disappears the sweep fails "busy" and the browser just stays up.
        clients = getattr(getattr(server, "_endpoint", None), "clients", None)
        if clients is None or len(clients) > 0:
            empty_since = None
            continue
        now = time.monotonic()
        if empty_since is None:
            empty_since = now
            continue
        if now - empty_since >= BROWSER_WS_IDLE_SECONDS:
            try:
                await server.aclose()
            except Exception as e:  # noqa: BLE001
                logger.error("Idle close failed; waiting for a fresh idle window: %s", e)
                empty_since = None
                continue
            app.state.ws_server = None
            empty_since = None
            logger.info(
                "Idle Playwright WebSocket browser closed after %s s without clients; "
                "the next /ws_endpoint call relaunches it",
                BROWSER_WS_IDLE_SECONDS,
            )
