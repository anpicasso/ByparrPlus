import asyncio
import json
import time
import warnings
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from http import HTTPStatus
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import RedirectResponse
from invisible_playwright.async_api import Error as PlaywrightError
from invisible_playwright.async_api import TimeoutError as PlaywrightTimeoutError
from playwright.async_api import Download, Frame, Page, Response, Route
from pydantic import ValidationError

from src.challenge import challenge_present, solve_challenge
from src.content import (
    DISPLAYED_FILES,
    build_response_content,
    has_type,
    read_download,
)
from src.models import (
    HealthcheckResponse,
    LinkRequest,
    LinkResponse,
    Solution,
)
from src.utils import (
    BrowserDepClass,
    TimeoutTimer,
    expired_ms,
    get_browser,
    logger,
    remaining_ms,
)
from src.consts import BROWSER_WS_HOST
from src import ws

warnings.filterwarnings("ignore", category=SyntaxWarning)


router = APIRouter()

# Cloudflare contract: the widget writes its one-time token to this hidden input.
# ponytail: first widget only; pages with several Turnstile widgets need a custom wait_for.
TURNSTILE_WAIT = "() => { const el = document.querySelector('[name=cf-turnstile-response]'); return !el || !!el.value; }"
TURNSTILE_TOKEN_EXPR = "() => document.querySelector('[name=cf-turnstile-response]')?.value ?? null"  # noqa: S105 - CSS selector, not a secret

BrowserDep = Annotated[BrowserDepClass, Depends(get_browser)]


@router.get("/", include_in_schema=False)
def read_root():
    """Redirect to /docs."""
    logger.debug("Redirecting to /docs")
    return RedirectResponse(url="/docs", status_code=301)


_ws_lock = asyncio.Lock()


@router.get("/ws_endpoint")
async def ws_endpoint(request: Request) -> dict[str, str]:
    """Launch the WebSocket browser on first call; 503 when BROWSER_WS_HOST is unset."""
    if not BROWSER_WS_HOST:
        raise HTTPException(status_code=503, detail="WebSocket mode is disabled")
    app = request.app
    server = ws.current_server(app)
    launch: asyncio.Task | None = None
    if server is None or server is ws.LAUNCHING:
        async with _ws_lock:
            # The launch decision is re-made under the lock (audit M4); the slot
            # is marked before leaving the lock so a caller cancelled mid-launch
            # cannot rewind it (audit M-launch): the task owns the launch and
            # every waiter follows it through asyncio.shield instead.
            server = ws.current_server(app)
            if server is None:
                app.state.ws_server = ws.LAUNCHING
                launch = asyncio.create_task(ws.launch_once(app))
                app.state.ws_launch_task = launch
            elif server is ws.LAUNCHING:
                launch = getattr(app.state, "ws_launch_task", None)
                if launch is None or launch.done():
                    app.state.ws_server = None
                    server = None
                    app.state.ws_server = ws.LAUNCHING
                    launch = asyncio.create_task(ws.launch_once(app))
                    app.state.ws_launch_task = launch
        try:
            await asyncio.shield(launch)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            raise HTTPException(
                status_code=502, detail=f"Browser launch failed: {e}"
            ) from e
        server = ws.current_server(app)
        if server is None or server is ws.LAUNCHING:
            raise HTTPException(status_code=502, detail="Browser launch failed")
    watcher = getattr(app.state, "ws_idle_task", None)
    if watcher is None or watcher.done():
        # A watcher that died (e.g. a failed close) is replaced on the next
        # discovery instead of leaving the browser unswept (audit M-watcher).
        app.state.ws_idle_task = asyncio.create_task(ws.watch_ws_idle(app))
    return {"wsEndpoint": server.ws_endpoint}


@router.get("/health")
async def health_check() -> HealthcheckResponse:
    """Report that the server is up, without starting a browser."""
    return HealthcheckResponse()


async def _validate_link_request(raw_request: Request) -> None:
    """Validate /v1 JSON body before Depends(get_browser) launches a browser."""
    try:
        payload = await raw_request.json()
        LinkRequest.model_validate(payload)
    except json.JSONDecodeError as exc:
        raise RequestValidationError(
            [
                {
                    "type": "json_invalid",
                    "loc": ("body", exc.pos),
                    "msg": "JSON decode error",
                    "input": {},
                    "ctx": {"error": exc.msg},
                }
            ],
            body=exc.doc,
        ) from exc
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from exc


@router.post(
    "/v1",
    dependencies=[Depends(_validate_link_request)],
    operation_id="read_item_v1_post",
)
async def read_item(request: LinkRequest, dep: BrowserDep) -> LinkResponse:
    """Handle POST requests."""
    start_time = int(time.time() * 1000)
    timer = TimeoutTimer(duration=request.max_timeout)
    request.url = request.url.replace('"', "").strip()

    await setup_routes(request, dep)

    try:
        page_request, download = await _navigate_and_solve(dep, request, timer)
        final_url = download.url if download else dep.page.url
        cookie_urls = [request.url]
        if final_url and final_url not in cookie_urls:
            cookie_urls.append(final_url)
        cookies = await dep.context.cookies(cookie_urls)
        evaluated = None
        if download:
            content_type, response_content = await read_download(
                download, request, page_request, timer
            )
        else:
            try:
                wait_expr = request.wait_for or (
                    TURNSTILE_WAIT if request.evaluate else None
                )
                if wait_expr:
                    if expired_ms(timer):
                        raise TimeoutError()
                    await dep.page.wait_for_function(
                        wait_expr, timeout=remaining_ms(timer)
                    )
                if request.evaluate:
                    # Enforce the caller's deadline ourselves: no grace evaluation once
                    # it is spent (the dependency only checks after a failed iteration,
                    # so an unbounded window could evaluate seconds past maxTimeout).
                    if expired_ms(timer):
                        raise TimeoutError()
                    async with asyncio.timeout(remaining_ms(timer) / 1000):
                        # Byparr reads the token so the caller's script does not repeat the lookup.
                        turnstile = await dep.page.evaluate(TURNSTILE_TOKEN_EXPR)
                        evaluated = await dep.page.evaluate(
                            request.evaluate,
                            {"turnstile": turnstile, "args": request.args},
                        )
            except (TimeoutError, PlaywrightTimeoutError) as e:
                logger.error(
                    "Timed out while waiting for the page condition or running evaluate"
                )
                raise HTTPException(
                    status_code=408,
                    detail="Timed out while waiting for the page condition or running evaluate",
                ) from e
            except PlaywrightError as e:
                logger.error("Evaluate failed: %s", e)
                raise HTTPException(
                    status_code=502, detail=f"Evaluate failed: {e}"
                ) from e
            content_type, response_content = await build_response_content(
                dep.page,
                request,
                page_request,
                timer,
            )
    except (TimeoutError, PlaywrightTimeoutError) as e:
        logger.error("Timed out while loading the page or solving the challenge")
        raise HTTPException(
            status_code=408,
            detail="Timed out while loading the page or solving the challenge",
        ) from e
    except PlaywrightError as e:
        logger.error("Could not reach the target: %s", e)
        raise HTTPException(
            status_code=502,
            detail=f"Could not reach the target: {e}",
        ) from e

    user_agent = (
        page_request.request.headers.get("user-agent") or "" if page_request else ""
    )

    return LinkResponse(
        message="Success",
        solution=Solution(
            user_agent=user_agent,
            url=download.url if download else dep.page.url,
            status=page_request.status if page_request else HTTPStatus.OK,
            cookies=cookies,
            headers=page_request.headers if page_request else {},
            response=response_content,
            content_type=content_type,
            evaluated=evaluated,
        ),
        start_timestamp=start_time,
    )


async def setup_routes(request: LinkRequest, dep: BrowserDep) -> None:
    """Install request routes for media blocking."""
    if request.block_media:

        async def block_media_route(route: Route) -> None:
            if route.request.resource_type in ("image", "media", "font"):
                await route.abort()
            else:
                # ponytail: routes run LIFO, so the one-shot POST handler (registered
                # later) runs FIRST; fallback() (not continue_) hands control to this
                # media route after it.
                await route.fallback()

        await dep.page.route("**/*", block_media_route)


@asynccontextmanager
async def _post_navigation_route(
    dep: BrowserDep,
    request: LinkRequest,
) -> AsyncIterator[None]:
    """Intercept the initial main-frame navigation and rewrite it as a form POST."""
    if request.cmd != "request.post":
        yield
        return

    handled = False

    async def post_route(route: Route) -> None:
        nonlocal handled
        if (
            not handled
            and route.request.is_navigation_request()
            and route.request.frame == dep.page.main_frame
        ):
            handled = True
            headers = {
                k: v
                for k, v in route.request.headers.items()
                if k.lower() not in ("content-type", "content-length")
            }
            headers["content-type"] = "application/x-www-form-urlencoded"
            await route.continue_(
                method="POST",
                post_data=request.post_data or "",
                headers=headers,
            )
            return
        await route.fallback()

    await dep.page.route("**/*", post_route)
    try:
        yield
    finally:
        await dep.page.unroute("**/*", post_route)


def _without_fragment(url: str) -> str:
    return url.partition("#")[0]


def _watch_for_download(
    page: Page,
) -> tuple[asyncio.Future[Download], dict[str, Response]]:
    """Catch the page's first download and its navigation responses by URL."""
    download = asyncio.get_running_loop().create_future()
    responses = {}

    def on_download(started: Download) -> None:
        if not download.done():
            download.set_result(started)

    def on_response(response: Response) -> None:
        if response.request.is_navigation_request():
            responses[_without_fragment(response.url)] = response

    page.on("download", on_download)
    page.on("response", on_response)
    return download, responses


async def _navigate_and_solve(
    dep: BrowserDep,
    request: LinkRequest,
    timer: TimeoutTimer,
) -> tuple[Response | None, Download | None]:
    """Open the URL past any challenge; return its response and any file."""
    page = dep.page
    download, responses = _watch_for_download(page)
    landing = None

    def current_document() -> Response | None:
        return responses.get(_without_fragment(page.url), landing)

    try:
        async with _post_navigation_route(dep, request):
            landing = await page.goto(
                request.url, wait_until="commit", timeout=remaining_ms(timer)
            )
    except PlaywrightError as e:
        if "Download is starting" not in str(e):
            raise
        downloading = True
    else:
        downloading = not has_type(
            current_document(), DISPLAYED_FILES
        ) and not await _load_page(page, timer, download)

    if not downloading:
        if not has_type(current_document(), DISPLAYED_FILES):
            await _wait_for_networkidle(dep, timer)
        return current_document(), None

    async with asyncio.timeout(timer.remaining()):
        started = await download
    return responses.get(_without_fragment(started.url)), started


async def _load_page(page: Page, timer: TimeoutTimer, download: asyncio.Future) -> bool:
    """Load an HTML page past any challenge; False means it became a download."""
    for state in ("domcontentloaded", "load"):
        await page.wait_for_load_state(state=state, timeout=remaining_ms(timer))
        async with asyncio.timeout(timer.remaining()):
            challenged = await challenge_present(page)
        if challenged:
            return await solve_challenge(page, timer, download)
    return True


async def _wait_for_networkidle(dep: BrowserDep, timer: TimeoutTimer) -> None:
    """Wait for network idle, tolerating post-DOM-load stalls."""
    try:
        await dep.page.wait_for_load_state("networkidle", timeout=remaining_ms(timer))
    except PlaywrightTimeoutError:
        logger.info(
            "networkidle timed out after domcontentloaded; continuing with loaded page"
        )
