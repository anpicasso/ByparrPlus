import asyncio
import base64
import html
import json
import re
import threading
from collections.abc import Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from json import JSONDecodeError
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, call, patch

import httpx2
import pytest
from fastapi import HTTPException
from invisible_playwright.async_api import Error as PlaywrightError
from invisible_playwright.async_api import TimeoutError as PlaywrightTimeoutError
from pydantic import ValidationError
from starlette.testclient import TestClient

from main import app
from src.challenge import CF_INTERSTITIAL_SELECTOR, challenge_present
from src.consts import VERSION
from src.endpoints import TURNSTILE_WAIT, read_item
from src.models import LinkRequest
from src.utils import BrowserDepClass, TimeoutTimer, get_browser, remaining_ms

client = TestClient(app)

test_websites = [
    "https://ext.to/",
    # "https://www.ygg.re/",
    "https://extratorrent.st/",
    "https://speed.cd/login",
    'https://www.yggtorrent.top/engine/search?do=search&order=desc&sort=publish_date&name="UNESCAPED"+"DOUBLEQUOTES"&category=2145',
    "https://1337x.to/home/",
    "http://1337x.to/home/",
]


@pytest.mark.parametrize("website", test_websites)
@pytest.mark.external
def test_bypass(website: str):
    """
    Tests if the service can bypass cloudflare/DDOS-GUARD on given websites.

    This test is skipped if the website is not reachable or does not have cloudflare/DDOS-GUARD.
    """
    test_request = httpx2.get(
        website,
    )
    if (
        test_request.status_code >= HTTPStatus.INTERNAL_SERVER_ERROR
        and "Just a moment..." not in test_request.text
    ):
        try:
            error_details = test_request.json()
        except JSONDecodeError:
            error_details = test_request.text
        pytest.skip(
            f"Skipping {website} - ({test_request.status_code}) {error_details}"
        )

    response = client.post(
        "/v1",
        json=LinkRequest.model_construct(
            url=website, cmd="request.get", max_timeout=60
        ).model_dump(),
    )

    assert response.status_code == HTTPStatus.OK
    solution = response.json()["solution"]
    assert "_cf_chl_opt" not in solution["response"]
    assert "__cf_chl" not in solution["url"]


@pytest.mark.external
def test_json_api():
    """
    JSON APIs must return 200, not crash on the UA evaluate.

    Firefox renders application/json in a built-in viewer whose CSP blocks
    Playwright's eval-based evaluate() (issue #394). The browser must be
    launched with the viewer disabled so /v1 works and returns the raw JSON.
    """
    url = "https://api.ipify.org?format=json"
    test_request = httpx2.get(url)
    if test_request.status_code >= HTTPStatus.INTERNAL_SERVER_ERROR:
        pytest.skip(
            f"Skipping JSON API test - upstream error ({test_request.status_code})"
        )

    response = client.post(
        "/v1",
        json=LinkRequest.model_construct(url=url, cmd="request.get").model_dump(),
    )

    if response.status_code == HTTPStatus.REQUEST_TIMEOUT:
        pytest.skip("Skipping JSON API test - timed out (upstream issue)")

    assert response.status_code == HTTPStatus.OK
    solution = response.json()["solution"]
    assert solution["userAgent"]
    assert '"ip"' in solution["response"]


def test_lifespan_warms_up_before_serving():
    """Uvicorn opens the port only after the GeoIP warm-up has finished."""
    with patch("main.warm_up", new=AsyncMock()) as warm, TestClient(app) as local:
        warm.assert_awaited_once()
        assert (
            local.get("/", follow_redirects=False).status_code
            == HTTPStatus.MOVED_PERMANENTLY
        )


def test_health_check_answers_like_flaresolverr_without_a_browser():
    """Clients such as Kapowarr require status "ok" and give up after a few seconds."""
    with patch("src.utils.InvisiblePlaywright") as launcher:
        response = client.get("/health")

    launcher.assert_not_called()
    assert response.status_code == HTTPStatus.OK
    assert response.json() == {
        "status": "ok",
        "msg": "Byparr is working!",
        "version": VERSION,
    }


@pytest.mark.external
def test_pdf_handling():
    """Tests that PDF URLs return the raw PDF bytes, not the Firefox viewer HTML."""
    pdf_url = "https://mondaymandala.com/wp-content/uploads/Mickey-And-Minnie-Mouse-Holding-An-Easter-Egg-Basket-Coloring-Page-For-Kids.pdf"
    response = client.post(
        "/v1",
        json=LinkRequest.model_construct(url=pdf_url, cmd="request.get").model_dump(),
    )
    if response.status_code == HTTPStatus.REQUEST_TIMEOUT:
        pytest.skip("Skipping PDF test - timed out (upstream issue)")
    assert response.status_code == HTTPStatus.OK
    solution = response.json()["solution"]
    assert solution["contentType"] == "application/pdf"
    assert base64.b64decode(solution["response"])[:5] == b"%PDF-"


@pytest.mark.parametrize("fragment", ["", "#logo"])
def test_image_handling(fragment: str):
    """An image URL returns the raw image bytes, not the page Firefox shows it in."""
    url = "https://www.google.com/images/branding/googlelogo/2x/googlelogo_color_272x92dp.png"
    response = client.post(
        "/v1",
        json=LinkRequest.model_construct(
            url=url + fragment, cmd="request.get"
        ).model_dump(),
    )
    if response.status_code == HTTPStatus.REQUEST_TIMEOUT:
        pytest.skip("Skipping image test - timed out (upstream issue)")
    assert response.status_code == HTTPStatus.OK
    solution = response.json()["solution"]
    assert solution["contentType"] == "image/png"
    assert base64.b64decode(solution["response"])[:8] == b"\x89PNG\r\n\x1a\n"


def test_download_handling():
    """A URL the browser downloads returns the raw file bytes (#452)."""
    url = "https://github.com/ThePhaseless/Byparr/archive/refs/heads/main.tar.gz"
    response = client.post(
        "/v1",
        json=LinkRequest.model_construct(url=url, cmd="request.get").model_dump(),
    )
    if response.status_code == HTTPStatus.REQUEST_TIMEOUT:
        pytest.skip("Skipping download test - timed out (upstream issue)")
    assert response.status_code == HTTPStatus.OK
    solution = response.json()["solution"]
    assert solution["contentType"] == "application/x-gzip"
    assert base64.b64decode(solution["response"])[:2] == b"\x1f\x8b"


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"max_timeout": 60}, 60),  # native API: seconds
        ({"maxTimeout": 60}, 60),  # FlareSolverr alias, seconds-range value
        ({"maxTimeout": 60000}, 60),  # FlareSolverr alias: milliseconds
        ({"maxTimeout": 55000}, 55),
        ({"maxTimeout": 1000}, 1),
        ({}, 60),  # default
    ],
)
def test_max_timeout_normalization(payload: dict, expected: int):
    """MaxTimeout must accept FlareSolverr's milliseconds while keeping seconds."""
    request = LinkRequest(url="https://example.com", **payload)
    assert request.max_timeout == expected


def fake_dep(
    *,
    fail_states: set[str] | None = None,
    challenged: bool = False,
    marker_counts: list[int] | None = None,
    widget_box: dict[str, float] | None = None,
    widget_error: Exception | None = None,
    user_agent: str | None = "UnitTestBrowser/1.0",
) -> BrowserDepClass:
    """Build a browser dependency pair backed by mocks."""
    page = AsyncMock()
    page.on = MagicMock()
    page.remove_listener = MagicMock()
    page.url = "https://example.test/login"
    page.goto.return_value = MagicMock(
        status=HTTPStatus.OK,
        headers={"content-type": "text/html"},
        request=MagicMock(headers={"user-agent": user_agent} if user_agent else {}),
    )
    page.title.return_value = "Login"
    page.content.return_value = "<html><title>Login</title></html>"
    remaining = list(marker_counts or [])

    def count_for(selector: str) -> int:
        """Answer the marker check from the script, else from `challenged`."""
        if selector != CF_INTERSTITIAL_SELECTOR or not remaining:
            return 1 if challenged else 0
        return remaining.pop(0) if len(remaining) > 1 else remaining[0]

    def locator(selector: str) -> MagicMock:
        handle = MagicMock()
        handle.count = AsyncMock(side_effect=lambda: count_for(selector))
        handle.first.bounding_box = AsyncMock(
            return_value=widget_box, side_effect=widget_error
        )
        handle.first.input_value = AsyncMock(return_value="")
        return handle

    page.locator = MagicMock(side_effect=locator)

    def wait_for_load_state(state: str, **_kwargs: object) -> None:
        """Fail the wait when asked for a configured state."""
        if state in (fail_states or set()):
            message = "load state wait timed out"
            raise PlaywrightTimeoutError(message)

    page.wait_for_load_state.side_effect = wait_for_load_state

    context = AsyncMock()
    context.cookies.return_value = []
    return BrowserDepClass(page=page, context=context)


@pytest.mark.asyncio
async def test_networkidle_timeout_after_domcontentloaded_returns_content():
    """Pages that never go idle after DOM load must still return their content."""
    dep = fake_dep(fail_states={"networkidle"})
    response = await read_item(
        LinkRequest(url="https://example.test/login"),
        dep,
    )

    assert response.status == "ok"
    assert response.solution.response == "<html><title>Login</title></html>"


@pytest.mark.asyncio
async def test_html_is_read_after_a_js_redirect_lands():
    """A non-Cloudflare guard that redirects during the idle wait must not leak (#418)."""
    dep = fake_dep()
    dep.page.content.return_value = "<html><title>Checking</title></html>"
    load_state = dep.page.wait_for_load_state.side_effect

    def redirect_while_idling(state: str, **kwargs: object) -> None:
        load_state(state, **kwargs)
        if state == "networkidle":
            dep.page.content.return_value = "<html><title>Article</title></html>"

    dep.page.wait_for_load_state.side_effect = redirect_while_idling

    response = await read_item(LinkRequest(url="https://example.test/login"), dep)

    assert response.solution.response == "<html><title>Article</title></html>"


@pytest.mark.asyncio
async def test_domcontentloaded_timeout_returns_408():
    """Fatal timeouts during initial page load still return a controlled 408."""
    with pytest.raises(HTTPException) as exc:
        await read_item(
            LinkRequest(url="https://example.test/login"),
            fake_dep(fail_states={"domcontentloaded"}),
        )

    assert exc.value.status_code == HTTPStatus.REQUEST_TIMEOUT


@pytest.mark.asyncio
async def test_oneshot_ops_honor_the_callers_deadline():
    """A spent maxTimeout raises 408 without running wait_for or evaluate."""
    dep = fake_dep()
    dep.page.wait_for_function = AsyncMock(return_value=None)
    dep.page.evaluate = AsyncMock(return_value=None)

    with (
        patch("src.endpoints.remaining_ms", return_value=0),
        patch("src.endpoints.expired_ms", return_value=True),
        pytest.raises(HTTPException) as exc,
    ):
        await read_item(
            LinkRequest(
                url="https://example.test/login",
                maxTimeout=60000,
                wait_for="() => true",
                evaluate="() => 1",
            ),
            dep,
        )

    assert exc.value.status_code == HTTPStatus.REQUEST_TIMEOUT
    dep.page.wait_for_function.assert_not_awaited()
    dep.page.evaluate.assert_not_awaited()


@pytest.mark.asyncio
async def test_unreachable_host_is_a_502_not_a_500():
    """An upstream we cannot reach is a gateway failure, never a Byparr crash."""
    dep = fake_dep()
    dep.page.goto.side_effect = PlaywrightError("Page.goto: NS_ERROR_UNKNOWN_HOST")

    with pytest.raises(HTTPException) as exc:
        await read_item(LinkRequest(url="https://nope.invalid/"), dep)

    assert exc.value.status_code == HTTPStatus.BAD_GATEWAY


async def never(*_args: object, **_kwargs: object) -> None:
    """Hang like a call into a page whose JS thread is blocked."""
    await asyncio.Event().wait()


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ["count", "mouse"])
async def test_blocked_page_returns_408(call: str):
    """No call before the page is ready may outlast maxTimeout."""
    dep = fake_dep(
        challenged=call == "mouse",
        widget_box={"x": 100.0, "y": 200.0, "width": 300.0, "height": 60.0},
    )
    if call == "count":
        dep.page.locator = MagicMock(return_value=MagicMock(count=never))
    else:
        dep.page.mouse.down.side_effect = never
        dep.page.mouse.up.side_effect = never

    request = LinkRequest(url="https://example.test/login", max_timeout=1)
    task = asyncio.create_task(read_item(request, dep))
    done, _ = await asyncio.wait({task}, timeout=5)
    if not done:
        task.cancel()
        pytest.fail("still running after 5 s")

    error = task.exception()
    assert isinstance(error, HTTPException)
    assert error.status_code == HTTPStatus.REQUEST_TIMEOUT


@pytest.mark.asyncio
async def test_challenge_solved_just_before_the_deadline_is_not_a_408():
    """The settle pause after a click may run up to the deadline."""
    dep = fake_dep(
        challenged=True,
        marker_counts=[1, 1, 0],
        widget_box={"x": 100.0, "y": 200.0, "width": 300.0, "height": 60.0},
    )

    response = await read_item(
        LinkRequest(url="https://example.test/login", max_timeout=1), dep
    )

    dep.page.mouse.down.assert_awaited_once()
    assert response.solution.response == "<html><title>Login</title></html>"


@pytest.mark.asyncio
async def test_networkidle_using_the_whole_budget_still_returns_content():
    """A page that idled through its budget is still read after the deadline."""
    dep = fake_dep()

    async def idle_out(state: str, **kwargs: float) -> None:
        if state == "networkidle":
            await asyncio.sleep(kwargs["timeout"] / 1000)
            message = "load state wait timed out"
            raise PlaywrightTimeoutError(message)

    async def slow_content() -> str:
        await asyncio.sleep(0.2)
        return "<html></html>"

    dep.page.wait_for_load_state.side_effect = idle_out
    dep.page.content.side_effect = slow_content

    response = await read_item(
        LinkRequest(url="https://example.test/login", max_timeout=1), dep
    )

    assert response.solution.response == "<html></html>"


@pytest.mark.asyncio
async def test_page_blocking_before_the_read_returns_408():
    """The browser gives up on a blocked read by itself; that is a timeout too."""
    dep = fake_dep()
    dep.page.content.side_effect = PlaywrightTimeoutError("no response")

    with pytest.raises(HTTPException) as exc:
        await read_item(LinkRequest(url="https://example.test/login"), dep)

    assert exc.value.status_code == HTTPStatus.REQUEST_TIMEOUT


@pytest.mark.asyncio
async def test_browser_dying_after_navigation_is_a_502_not_a_500():
    """A browser lost while its cookies are read is a gateway failure too."""
    dep = fake_dep()
    dep.context.cookies.side_effect = PlaywrightError("the pipe is closed")

    with pytest.raises(HTTPException) as exc:
        await read_item(LinkRequest(url="https://example.test/login"), dep)

    assert exc.value.status_code == HTTPStatus.BAD_GATEWAY


@pytest.mark.asyncio
async def test_successful_fetch_preserves_target_status():
    """A successful fetch does not imply an HTTP 200 from the target."""
    dep = fake_dep()
    dep.page.goto.return_value = MagicMock(
        status=HTTPStatus.FORBIDDEN,
        headers={"content-type": "text/html"},
        request=MagicMock(headers={"user-agent": "UnitTestBrowser/1.0"}),
    )

    response = await read_item(LinkRequest(url="https://example.test/login"), dep)

    assert response.status == "ok"
    assert response.solution.status == HTTPStatus.FORBIDDEN


def test_exhausted_budget_never_disables_playwright_timeouts():
    """Playwright reads timeout=0 as no timeout at all, so the floor must hold."""
    spent = TimeoutTimer(duration=0)

    assert spent.remaining() == 0
    assert remaining_ms(spent) > 0


@pytest.mark.asyncio
async def test_missing_user_agent_header_is_not_a_500():
    """A request without a user-agent header degrades to empty, never a 500 (#394)."""
    response = await read_item(
        LinkRequest(url="https://example.test/login"),
        fake_dep(user_agent=None),
    )

    assert response.status == "ok"
    assert response.solution.user_agent == ""


@pytest.mark.asyncio
async def test_checkbox_is_clicked_while_the_challenge_is_up():
    """A measurable widget gets a humanised press, not a raw synthetic click."""
    dep = fake_dep(
        challenged=True,
        marker_counts=[1, 1, 0],
        widget_box={"x": 100.0, "y": 200.0, "width": 300.0, "height": 60.0},
    )

    response = await read_item(
        LinkRequest(url="https://example.test/login", max_timeout=5), dep
    )

    assert response.status == "ok"
    dep.page.mouse.move.assert_awaited_once_with(125.0, 230.0)
    dep.page.mouse.down.assert_awaited_once()
    dep.page.mouse.up.assert_awaited_once()


@pytest.mark.asyncio
async def test_challenge_that_clears_on_its_own_is_never_clicked():
    """A challenge is over when its markup goes, and until then we keep our hands off."""
    dep = fake_dep(
        challenged=True,
        marker_counts=[1, 0],
        widget_box={"x": 100.0, "y": 200.0, "width": 300.0, "height": 60.0},
    )

    response = await read_item(
        LinkRequest(url="https://example.test/login", max_timeout=5), dep
    )

    assert response.status == "ok"
    dep.page.mouse.down.assert_not_awaited()


@pytest.mark.asyncio
async def test_slow_widget_read_does_not_abort_the_solve():
    """One widget read outlasting its short timeout is retried, never a 500 (#419)."""
    dep = fake_dep(
        challenged=True,
        marker_counts=[1, 1, 1, 0],
        widget_error=PlaywrightTimeoutError(
            "Locator.bounding_box: Timeout 1000ms exceeded."
        ),
    )

    response = await read_item(
        LinkRequest(url="https://example.test/login", max_timeout=5), dep
    )

    assert response.status == "ok"
    dep.page.mouse.down.assert_not_awaited()


@pytest.mark.asyncio
async def test_challenge_that_never_clears_returns_408():
    """A challenge still up when the budget runs out is a timeout, not a 500."""
    dep = fake_dep(challenged=True, marker_counts=[1])

    with pytest.raises(HTTPException) as exc:
        await read_item(
            LinkRequest(url="https://example.test/login", max_timeout=2), dep
        )

    assert exc.value.status_code == HTTPStatus.REQUEST_TIMEOUT


@pytest.mark.asyncio
async def test_marker_vanishing_mid_navigation_is_not_a_solved_challenge():
    """The marker drops out between challenge rounds; one clear read proves nothing."""
    dep = fake_dep(challenged=True, marker_counts=[1, 0, 1])

    with pytest.raises(HTTPException) as exc:
        await read_item(
            LinkRequest(url="https://example.test/login", max_timeout=2), dep
        )

    assert exc.value.status_code == HTTPStatus.REQUEST_TIMEOUT


@pytest.mark.parametrize(
    ("payload", "expected_cmd", "expected_post_data"),
    [
        ({"cmd": "request.post", "postData": "a=1&b=2"}, "request.post", "a=1&b=2"),
        ({"cmd": "request.post", "post_data": "a=1&b=2"}, "request.post", "a=1&b=2"),
        ({"cmd": "request.post", "postData": ""}, "request.post", ""),
        ({"cmd": "request.post"}, "request.post", None),
        ({"cmd": "request.get", "postData": None}, "request.get", None),
        ({"cmd": "request.get", "postData": ""}, "request.get", ""),
    ],
)
def test_request_post_model_validation(
    payload: dict[str, object],
    expected_cmd: str,
    expected_post_data: str | None,
):
    """LinkRequest must accept request.post and postData/post_data aliases."""
    request = LinkRequest(url="https://example.test/post", **payload)  # type: ignore[arg-type]
    assert request.cmd == expected_cmd
    assert request.post_data == expected_post_data


@pytest.mark.parametrize(
    "payload",
    [
        {"cmd": "request.put", "url": "https://example.test"},
        {"cmd": "sessions.list", "url": "https://example.test"},
        {"cmd": "request.get", "url": "https://example.test", "postData": "a=1"},
        {"url": "https://example.test", "postData": "a=1"},
        {"url": "https://example.test", "maxTimeout": 0},
    ],
)
def test_invalid_cmd_or_get_post_data_rejected_with_422(payload: dict[str, object]):
    """Invalid cmd, nonempty postData on GET, or bad maxTimeout returns 422."""
    with pytest.raises(ValidationError):
        LinkRequest.model_validate(payload)
    assert client.post("/v1", json=payload).status_code == HTTPStatus.UNPROCESSABLE_ENTITY


def test_v1_malformed_json_returns_422():
    """Malformed JSON on POST /v1 is a 422, not a 500, before any transport starts."""
    response = client.post(
        "/v1",
        content=b"{not-json",
        headers={"content-type": "application/json"},
    )
    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY


class _RouteHarness:
    """Simulate Playwright's LIFO page.route / unroute / fallback chain."""

    def __init__(self, dep: BrowserDepClass) -> None:
        self.dep = dep
        self.handlers: list[tuple[str, Callable[[MagicMock], Awaitable[None]]]] = []
        self.unrouted: list[tuple[str, object]] = []
        self.outcomes: list[tuple[str, dict[str, object]]] = []

        async def route_fn(
            pattern: str, handler: Callable[[MagicMock], Awaitable[None]]
        ) -> None:
            self.handlers.insert(0, (pattern, handler))

        async def unroute_fn(pattern: str, handler: object = None) -> None:
            self.unrouted.append((pattern, handler))
            self.handlers = [
                item
                for item in self.handlers
                if not (item[0] == pattern and (handler is None or item[1] == handler))
            ]

        dep.page.route = AsyncMock(side_effect=route_fn)
        dep.page.unroute = AsyncMock(side_effect=unroute_fn)

    async def dispatch(
        self,
        url: str,
        *,
        resource_type: str = "document",
        is_navigation: bool = True,
        frame: object | None = None,
        headers: dict[str, str] | None = None,
    ) -> str:
        """Dispatch a synthetic request through active LIFO handlers."""
        request_mock = MagicMock()
        request_mock.url = url
        request_mock.resource_type = resource_type
        request_mock.is_navigation_request = MagicMock(return_value=is_navigation)
        request_mock.frame = self.dep.page.main_frame if frame is None else frame
        request_mock.headers = (
            {"user-agent": "UnitTestBrowser/1.0"} if headers is None else headers
        )

        active = list(self.handlers)
        for index, (_pattern, handler) in enumerate(active):
            terminal: str | None = None
            fell_back = False

            async def continue_(**kwargs: object) -> None:
                nonlocal terminal
                terminal = "continue"
                self.outcomes.append(("continue", kwargs))

            async def abort(*args: object) -> None:
                nonlocal terminal
                terminal = "abort"
                self.outcomes.append(("abort", {"args": args}))

            async def fallback(**kwargs: object) -> None:
                nonlocal fell_back
                fell_back = True
                if kwargs:
                    self.outcomes.append(("fallback_overrides", kwargs))

            route = MagicMock()
            route.request = request_mock
            route.continue_ = AsyncMock(side_effect=continue_)
            route.abort = AsyncMock(side_effect=abort)
            route.fallback = AsyncMock(side_effect=fallback)

            await handler(route)
            if terminal is not None:
                return terminal
            if not fell_back and index == len(active) - 1:
                break
        self.outcomes.append(("network", {"url": url}))
        return "network"


@pytest.mark.asyncio
async def test_request_post_rewrites_only_initial_main_frame_navigation():
    """request.post rewrites the initial main-frame navigation once and unroutes."""
    dep = fake_dep()
    harness = _RouteHarness(dep)
    original_goto = dep.page.goto.return_value

    async def simulate_goto(url: str, **_kwargs: object) -> object:
        await harness.dispatch(
            url,
            headers={
                "User-Agent": "UnitTestBrowser/1.0",
                "Content-Type": "text/plain",
                "Content-Length": "99",
            },
        )
        # Non-navigation, iframe navigation, and subsequent redirects must fall back.
        await harness.dispatch(
            f"{url}/app.js", resource_type="script", is_navigation=False
        )
        await harness.dispatch(f"{url}/frame", frame=MagicMock(), is_navigation=True)
        await harness.dispatch(f"{url}/after-redirect", is_navigation=True)
        return original_goto

    dep.page.goto = AsyncMock(side_effect=simulate_goto)

    response = await read_item(
        LinkRequest(
            cmd="request.post",
            url="https://example.test/post",
            postData="a=1&b=2",
        ),
        dep,
    )

    assert response.status == "ok"
    assert harness.outcomes == [
        (
            "continue",
            {
                "method": "POST",
                "post_data": "a=1&b=2",
                "headers": {
                    "User-Agent": "UnitTestBrowser/1.0",
                    "content-type": "application/x-www-form-urlencoded",
                },
            },
        ),
        ("network", {"url": "https://example.test/post/app.js"}),
        ("network", {"url": "https://example.test/post/frame"}),
        ("network", {"url": "https://example.test/post/after-redirect"}),
    ]
    dep.page.unroute.assert_awaited_once()
    assert harness.handlers == []


@pytest.mark.asyncio
@pytest.mark.parametrize("post_data", ["", None])
async def test_request_post_allows_empty_or_omitted_post_data(post_data: str | None):
    """Empty or omitted postData still submits an HTTP POST with empty body."""
    dep = fake_dep()
    harness = _RouteHarness(dep)
    original_goto = dep.page.goto.return_value

    async def simulate_goto(url: str, **_kwargs: object) -> object:
        await harness.dispatch(url)
        return original_goto

    dep.page.goto = AsyncMock(side_effect=simulate_goto)

    await read_item(
        LinkRequest(
            cmd="request.post",
            url="https://example.test/post",
            post_data=post_data,
        ),
        dep,
    )

    assert harness.outcomes[0] == (
        "continue",
        {
            "method": "POST",
            "post_data": "",
            "headers": {
                "user-agent": "UnitTestBrowser/1.0",
                "content-type": "application/x-www-form-urlencoded",
            },
        },
    )


@pytest.mark.asyncio
async def test_request_post_composes_with_block_media_routes():
    """POST interceptor and block_media_route cooperate cleanly via route.fallback()."""
    dep = fake_dep()
    harness = _RouteHarness(dep)
    original_goto = dep.page.goto.return_value

    async def simulate_goto(url: str, **_kwargs: object) -> object:
        assert await harness.dispatch(url) == "continue"
        assert (
            await harness.dispatch(
                f"{url}/img.png", resource_type="image", is_navigation=False
            )
            == "abort"
        )
        assert (
            await harness.dispatch(
                f"{url}/data.json", resource_type="fetch", is_navigation=False
            )
            == "network"
        )
        return original_goto

    dep.page.goto = AsyncMock(side_effect=simulate_goto)

    response = await read_item(
        LinkRequest(
            cmd="request.post",
            url="https://example.test/post",
            postData="a=1&b=2",
            blockMedia=True,
        ),
        dep,
    )

    assert response.status == "ok"
    assert harness.outcomes[0][0] == "continue"
    assert harness.outcomes[1][0] == "abort"
    assert harness.outcomes[2] == ("network", {"url": "https://example.test/post/data.json"})
    # Only the one-shot POST route is unrouted; block_media stays registered.
    assert len(harness.handlers) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "expected_status"),
    [
        (PlaywrightTimeoutError("timed out"), HTTPStatus.REQUEST_TIMEOUT),
        (PlaywrightError("NS_ERROR_UNKNOWN_HOST"), HTTPStatus.BAD_GATEWAY),
    ],
)
async def test_request_post_unroutes_when_goto_fails(
    error: Exception,
    expected_status: HTTPStatus,
):
    """The one-shot POST route must be unrouted even when page.goto fails."""
    dep = fake_dep()
    harness = _RouteHarness(dep)
    dep.page.goto = AsyncMock(side_effect=error)

    with pytest.raises(HTTPException) as exc:
        await read_item(
            LinkRequest(
                cmd="request.post",
                url="https://example.test/post",
                postData="a=1&b=2",
            ),
            dep,
        )

    assert exc.value.status_code == expected_status
    dep.page.unroute.assert_awaited_once()
    assert harness.handlers == []


@pytest.mark.asyncio
async def test_request_get_does_not_install_post_route():
    """request.get without block_media does not register or remove routes."""
    dep = fake_dep()
    response = await read_item(LinkRequest(url="https://example.test/get"), dep)

    assert response.status == "ok"
    dep.page.route.assert_not_called()
    dep.page.unroute.assert_not_called()


@dataclass
class _CapturedRequest:
    method: str
    path: str
    headers: dict[str, str]
    body: bytes


@dataclass
class _LocalPostTarget:
    base_url: str
    requests: list[_CapturedRequest] = field(default_factory=list)


@contextmanager
def _local_post_server() -> Iterator[_LocalPostTarget]:
    """Run an in-process HTTP server recording methods, headers, and raw bodies."""
    target = _LocalPostTarget(base_url="")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:
            return

        def _record(self) -> _CapturedRequest:
            length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            captured = _CapturedRequest(
                method=self.command,
                path=self.path,
                headers={k.lower(): v for k, v in self.headers.items()},
                body=body,
            )
            target.requests.append(captured)
            return captured

        def do_GET(self) -> None:
            self._record()
            if self.path == "/pixel.png":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.end_headers()
                return
            self.send_response(HTTPStatus.METHOD_NOT_ALLOWED)
            self.end_headers()

        def do_POST(self) -> None:
            captured = self._record()
            if self.path == "/redirect-307":
                # 307/308 preserve the method; the browser re-POSTs the target.
                self.send_response(HTTPStatus.TEMPORARY_REDIRECT)
                self.send_header("Location", "/post")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if self.path == "/html-with-image":
                body = (
                    f"<html><body><p>{html.escape(captured.body.decode())}</p>"
                    '<img src="/pixel.png" alt="pixel" /></body></html>'
                ).encode()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            payload = json.dumps(
                {
                    "method": captured.method,
                    "contentType": captured.headers.get("content-type", ""),
                    "rawBody": captured.body.decode("utf-8"),
                }
            ).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    host, port = server.server_address
    target.base_url = f"http://{host}:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield target
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _extract_json_from_solution(solution_response: str) -> dict[str, object]:
    """Parse JSON returned directly or wrapped in Firefox's <pre> view."""
    match = re.search(r"<pre[^>]*>(.*)</pre>", solution_response, re.DOTALL)
    raw = html.unescape(match.group(1)) if match else solution_response
    return json.loads(raw)


@pytest.mark.parametrize(
    "payload_data",
    ["a=1&b=2", "a=1&a=2&q=hello%20world&plus=a%2Bb&empty=", "", None],
)
def test_real_browser_request_post_against_local_server(payload_data: str | None):
    """Real InvisiblePlaywright sends POST with exact body and form Content-Type."""
    with _local_post_server() as target:
        request_body: dict[str, object] = {
            "cmd": "request.post",
            "url": f"{target.base_url}/post",
            "maxTimeout": 60000,
        }
        if payload_data is not None:
            request_body["postData"] = payload_data

        response = client.post("/v1", json=request_body)

    assert response.status_code == HTTPStatus.OK
    post_requests = [req for req in target.requests if req.path == "/post"]
    assert len(post_requests) == 1
    assert all(req.method == "GET" for req in target.requests if req.path == "/favicon.ico")
    recorded = post_requests[0]
    assert recorded.method == "POST"
    assert recorded.headers.get("content-type", "").startswith(
        "application/x-www-form-urlencoded"
    )
    expected_body = (payload_data or "").encode("utf-8")
    assert recorded.body == expected_body

    echoed = _extract_json_from_solution(response.json()["solution"]["response"])
    assert echoed["method"] == "POST"
    assert echoed["rawBody"] == (payload_data or "")


@pytest.mark.external
def test_real_browser_request_post_307_reposts_with_empty_body():
    """Firefox keeps the method on 307 and re-POSTs the target with an empty body."""
    with _local_post_server() as target:
        response = client.post(
            "/v1",
            json={
                "cmd": "request.post",
                "url": f"{target.base_url}/redirect-307",
                "postData": "tag=a",
                "maxTimeout": 60000,
            },
        )

    posts = [req for req in target.requests if req.method == "POST"]
    assert [req.path for req in posts] == ["/redirect-307", "/post"]
    assert posts[0].body == b"tag=a"
    assert posts[1].body == b""  # the redirect replay drops the form payload
    assert response.status_code == HTTPStatus.OK
    assert response.json()["solution"]["url"].endswith("/post")


def test_real_browser_request_post_with_block_media_against_local_server():
    """Real InvisiblePlaywright POST works alongside blockMedia=True."""
    with _local_post_server() as target:
        response = client.post(
            "/v1",
            json={
                "cmd": "request.post",
                "url": f"{target.base_url}/html-with-image",
                "postData": "a=1&b=2",
                "blockMedia": True,
                "maxTimeout": 60000,
            },
        )

    assert response.status_code == HTTPStatus.OK
    non_favicon = [req for req in target.requests if req.path != "/favicon.ico"]
    assert [req.path for req in non_favicon] == ["/html-with-image"]
    assert non_favicon[0].method == "POST"
    assert non_favicon[0].body == b"a=1&b=2"
    assert "a=1&amp;b=2" in response.json()["solution"]["response"]


@pytest.mark.asyncio
async def test_wait_for_and_evaluate_run_after_solve():
    """The default Turnstile wait applies, the token is read for the caller and the result lands in solution.evaluated."""
    dep = fake_dep()
    dep.page.wait_for_function = AsyncMock(return_value=None)
    dep.page.evaluate = AsyncMock(side_effect=["tok-123", {"cod": 1}])

    response = await read_item(
        LinkRequest(url="https://example.test/form", evaluate="async ({args}) => args[0]", args=["CBF268"]),
        dep,
    )

    assert response.status == "ok"
    assert response.solution.evaluated == {"cod": 1}
    dep.page.wait_for_function.assert_awaited_once_with(
        TURNSTILE_WAIT, timeout=dep.page.wait_for_function.await_args.kwargs["timeout"]
    )
    assert dep.page.evaluate.await_args_list == [
        call(
            "() => document.querySelector('[name=cf-turnstile-response]')?.value ?? null"
        ),
        call(
            "async ({args}) => args[0]", {"turnstile": "tok-123", "args": ["CBF268"]}
        ),
    ]


@pytest.mark.asyncio
async def test_custom_wait_for_skips_default():
    """An explicit wait_for is honored verbatim; with no wait_for and no evaluate there are no waits."""
    dep = fake_dep()
    dep.page.wait_for_function = AsyncMock(return_value=None)

    await read_item(LinkRequest(url="https://example.test/a", wait_for="() => true"), dep)
    dep.page.wait_for_function.assert_awaited_once_with("() => true", timeout=dep.page.wait_for_function.await_args.kwargs["timeout"])
    dep.page.evaluate.assert_not_awaited()

    dep2 = fake_dep()
    await read_item(LinkRequest(url="https://example.test/b"), dep2)
    dep2.page.wait_for_function.assert_not_called()


@pytest.mark.asyncio
async def test_wait_for_timeout_is_a_408():
    """A wait_for that never passes hits the same 408 path as a load timeout."""
    dep = fake_dep()
    dep.page.wait_for_function = AsyncMock(side_effect=PlaywrightTimeoutError("no token"))

    with pytest.raises(HTTPException) as exc:
        await read_item(
            LinkRequest(url="https://example.test/form", wait_for="() => false"),
            dep,
        )
    assert exc.value.status_code == HTTPStatus.REQUEST_TIMEOUT


def test_wait_for_and_evaluate_size_limits():
    """Oversized wait_for or evaluate bodies are rejected at validation."""
    with pytest.raises(ValidationError):
        LinkRequest(url="https://example.test", wait_for="x" * 8193)
    with pytest.raises(ValidationError):
        LinkRequest(url="https://example.test", evaluate="x" * 65537)


def test_ws_endpoint_route_disabled_and_lazy():
    """/ws_endpoint is 503 when disabled, and launches on demand when allowed."""
    assert client.get("/ws_endpoint").status_code == HTTPStatus.SERVICE_UNAVAILABLE

    from types import SimpleNamespace

    fake = SimpleNamespace(ws_endpoint="ws://127.0.0.1:1/x")

    def fake_start(target_app):
        target_app.state.ws_server = fake
        return fake

    with (
        patch("src.endpoints.BROWSER_WS_HOST", "127.0.0.1"),
        patch("src.ws.start_ws_server", side_effect=fake_start) as start,
    ):
        response = client.get("/ws_endpoint")
        assert response.status_code == HTTPStatus.OK
        assert response.json() == {"wsEndpoint": "ws://127.0.0.1:1/x"}
        start.assert_called_once_with(app)

        # A second call reuses the running server instead of launching again.
        with patch("src.ws.start_ws_server") as start2:
            assert client.get("/ws_endpoint").json() == {"wsEndpoint": "ws://127.0.0.1:1/x"}
        start2.assert_not_called()

    task = getattr(app.state, "ws_idle_task", None)
    if task is not None:
        task.cancel()
        del app.state.ws_idle_task
    del app.state.ws_server

@pytest.mark.asyncio
async def test_only_a_real_interstitial_counts_as_a_challenge():
    """Lookalike markup on a normal page is not a challenge (#476)."""
    documents = {
        '<script src="/cdn-cgi/challenge-platform/scripts/precursor/main.js"></script>': False,
        '<script src="/cdn-cgi/challenge-platform/h/g/orchestrate/chl_page/v1?ray=1"></script>': True,
        '<form id="challenge-form" action="/?__cf_chl_f_tk=token"></form>': True,
        '<form id="challenge-form" action="/submit-solution"></form>': False,
    }
    detected = {}
    async with asynccontextmanager(get_browser)() as dep:
        for html in documents:
            await dep.page.set_content(html)
            detected[html] = await challenge_present(dep.page)

    assert detected == documents


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (
            "Locator.count: Execution context was destroyed, most likely because of a navigation",
            False,
        ),
        ("Target page, context or browser has been closed", True),
    ],
)
async def test_failed_marker_read_is_a_challenge_unless_navigating(
    message: str, *, expected: bool
):
    """Only a navigation in progress reads as the challenge being gone."""
    page = MagicMock()
    page.locator.return_value.count = AsyncMock(side_effect=PlaywrightError(message))

    assert await challenge_present(page) is expected


FILE_URL = "https://cdn.example.test/file.gz"
DOWNLOAD_STARTING = "Page.goto: Download is starting"
FILE_BYTES = b"\x1f\x8bdata"


def emit(page: AsyncMock, event: str, payload: object) -> None:
    """Call the page's listeners for an event."""
    for call in page.on.call_args_list:
        if call.args[0] == event:
            call.args[1](payload)


def start_download(
    page: AsyncMock, tmp_path: Path, content_type: str | None = "application/x-gzip"
) -> MagicMock:
    """Emit what the browser does when a navigation turns into a download."""
    file = tmp_path / "download"
    file.write_bytes(FILE_BYTES)
    headers = {"content-type": content_type} if content_type else {}
    response = MagicMock(url=FILE_URL, headers=headers)
    response.request.headers = {"user-agent": "DownloadBrowser/1.0"}
    emit(page, "response", response)
    download = MagicMock(url=FILE_URL, path=AsyncMock(return_value=file))
    emit(page, "download", download)
    return download


def downloading_dep(tmp_path: Path, **kwargs: str | None) -> BrowserDepClass:
    """Build a dependency whose navigation turns into a download."""
    dep = fake_dep()
    dep.page.url = "about:blank"

    def goto(*_args: object, **_kwargs: object) -> None:
        dep.page.download = start_download(dep.page, tmp_path, **kwargs)
        raise PlaywrightError(DOWNLOAD_STARTING)

    dep.page.goto.side_effect = goto
    return dep


@pytest.mark.asyncio
async def test_download_returns_the_file(tmp_path: Path):
    """A navigation that becomes a download returns the file as base64 (#452)."""
    dep = downloading_dep(tmp_path)

    solution = (await read_item(LinkRequest(url="https://a.test/file"), dep)).solution

    assert base64.b64decode(solution.response) == FILE_BYTES
    assert solution.content_type == "application/x-gzip"
    assert solution.headers == {"content-type": "application/x-gzip"}
    assert solution.url == FILE_URL
    assert solution.user_agent == "DownloadBrowser/1.0"
    dep.context.cookies.assert_awaited_once_with(["https://a.test/file", FILE_URL])


@pytest.mark.asyncio
async def test_download_event_may_follow_the_navigation_error(tmp_path: Path):
    """The library aborts the navigation before it announces the download."""
    dep = fake_dep()

    def goto(*_args: object, **_kwargs: object) -> None:
        asyncio.get_running_loop().call_later(0.1, start_download, dep.page, tmp_path)
        raise PlaywrightError(DOWNLOAD_STARTING)

    dep.page.goto.side_effect = goto

    response = await read_item(LinkRequest(url=FILE_URL), dep)

    assert base64.b64decode(response.solution.response) == FILE_BYTES


@pytest.mark.asyncio
async def test_challenge_that_clears_into_a_download_returns_the_file(tmp_path: Path):
    """The interstitial stays in the page when the protected URL is a file."""
    dep = fake_dep(challenged=True)
    challenge = dep.page.goto.return_value

    def goto(*_args: object, **_kwargs: object) -> MagicMock:
        asyncio.get_running_loop().call_later(0.3, start_download, dep.page, tmp_path)
        return challenge

    dep.page.goto.side_effect = goto

    solution = (await read_item(LinkRequest(url=FILE_URL, max_timeout=5), dep)).solution

    assert base64.b64decode(solution.response) == FILE_BYTES
    assert solution.content_type == "application/x-gzip"
    assert solution.url == FILE_URL


@pytest.mark.asyncio
async def test_challenge_downloads_before_its_page_has_loaded(tmp_path: Path):
    """A challenge page that never fires load must not hold the file back."""
    dep = fake_dep(challenged=True)
    challenge = dep.page.goto.return_value

    async def goto(*_args: object, **kwargs: object) -> MagicMock:
        asyncio.get_running_loop().call_later(0.3, start_download, dep.page, tmp_path)
        if kwargs.get("wait_until", "load") == "load":
            await never()
        return challenge

    async def wait_for_load_state(state: str, **_kwargs: object) -> None:
        if state == "load":
            await never()

    dep.page.goto.side_effect = goto
    dep.page.wait_for_load_state.side_effect = wait_for_load_state

    response = await asyncio.wait_for(
        read_item(LinkRequest(url=FILE_URL, max_timeout=5), dep), timeout=5
    )

    assert base64.b64decode(response.solution.response) == FILE_BYTES


@pytest.mark.asyncio
async def test_challenge_that_appears_while_the_page_loads_is_solved():
    """A page may hand over to the interstitial before its load event."""
    dep = fake_dep(
        challenged=True,
        marker_counts=[0, 1, 1, 0],
        widget_box={"x": 100.0, "y": 200.0, "width": 300.0, "height": 60.0},
    )

    await read_item(LinkRequest(url="https://example.test/login", max_timeout=5), dep)

    dep.page.mouse.down.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["event", "file"])
async def test_unfinished_download_returns_408(tmp_path: Path, missing: str):
    """A download that does not finish within maxTimeout is a timeout."""
    dep = fake_dep()

    def goto(*_args: object, **_kwargs: object) -> None:
        if missing == "file":
            start_download(dep.page, tmp_path).path.side_effect = never
        raise PlaywrightError(DOWNLOAD_STARTING)

    dep.page.goto.side_effect = goto

    with pytest.raises(HTTPException) as exc:
        await asyncio.wait_for(
            read_item(LinkRequest(url=FILE_URL, max_timeout=1), dep), timeout=5
        )

    assert exc.value.status_code == HTTPStatus.REQUEST_TIMEOUT


@pytest.mark.asyncio
async def test_failed_download_returns_502(tmp_path: Path):
    """A download the browser could not finish is a gateway failure."""
    dep = fake_dep()

    def goto(*_args: object, **_kwargs: object) -> None:
        start_download(dep.page, tmp_path).path.side_effect = PlaywrightError(
            "Download.path: canceled"
        )
        raise PlaywrightError(DOWNLOAD_STARTING)

    dep.page.goto.side_effect = goto

    with pytest.raises(HTTPException) as exc:
        await read_item(LinkRequest(url=FILE_URL), dep)

    assert exc.value.status_code == HTTPStatus.BAD_GATEWAY
    assert "canceled" in exc.value.detail


@pytest.mark.asyncio
@pytest.mark.parametrize("content_type", [None, "text/html; charset=utf-8"])
async def test_download_is_never_labelled_as_html(
    tmp_path: Path, content_type: str | None
):
    """Clients read text/html as plain text, so base64 needs another type."""
    dep = downloading_dep(tmp_path, content_type=content_type)

    response = await read_item(LinkRequest(url=FILE_URL), dep)

    assert response.solution.content_type == "application/octet-stream"
    assert base64.b64decode(response.solution.response) == FILE_BYTES


@pytest.mark.asyncio
async def test_return_only_cookies_does_not_read_the_download(tmp_path: Path):
    """The file is left alone when only the cookies are wanted."""
    dep = downloading_dep(tmp_path)

    response = await read_item(LinkRequest(url=FILE_URL, return_only_cookies=True), dep)

    assert response.solution.response == ""
    assert response.solution.content_type == "text/html"
    dep.page.download.path.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("challenged", [False, True])
async def test_page_that_starts_a_download_still_returns_its_html(
    tmp_path: Path, *, challenged: bool
):
    """Only a navigation that became a download replaces the page."""
    dep = fake_dep(challenged=challenged, marker_counts=[1, 0] if challenged else None)

    def download_while_idling(state: str, **_kwargs: object) -> None:
        if state == "networkidle":
            start_download(dep.page, tmp_path)

    dep.page.wait_for_load_state.side_effect = download_while_idling

    response = await read_item(LinkRequest(url="https://example.test/login"), dep)

    assert response.solution.response == "<html><title>Login</title></html>"
    assert response.solution.content_type == "text/html"
    assert response.solution.url == "https://example.test/login"


def displayed_file(content_type: str) -> MagicMock:
    """Build the response of a file the browser shows instead of downloading."""
    response = MagicMock(
        url=FILE_URL,
        headers={"content-type": content_type},
        body=AsyncMock(return_value=FILE_BYTES),
    )
    response.request.headers = {"user-agent": "FileBrowser/1.0"}
    response.request.timing = {"responseEnd": 1.0}
    response.request.failure = None
    return response


def displaying_dep(
    tmp_path: Path, content_type: str, *, challenged: bool = False
) -> BrowserDepClass:
    """Build a dependency that shows a file, at once or after a challenge."""
    dep = fake_dep(challenged=challenged, marker_counts=[1, 1, 0])
    challenge = dep.page.goto.return_value
    dep.page.url = f"{FILE_URL}#top"
    dep.page.file = file = displayed_file(content_type)

    def goto(*_args: object, **_kwargs: object) -> MagicMock:
        if not challenged:
            return file
        challenge.url = FILE_URL
        emit(dep.page, "response", challenge)
        asyncio.get_running_loop().call_later(0.1, emit, dep.page, "response", file)
        return challenge

    def evaluate_read(_script: str) -> str:
        if content_type.startswith("application/pdf"):
            return base64.b64encode(FILE_BYTES).decode()
        dep.page.download = start_download(dep.page, tmp_path, content_type)
        return ""

    dep.page.goto.side_effect = goto
    dep.page.evaluate_read.side_effect = evaluate_read
    return dep


@pytest.mark.asyncio
@pytest.mark.parametrize("challenged", [False, True])
@pytest.mark.parametrize(
    "content_type",
    ["image/png", "Image/SVG+xml", "video/mp4", "audio/mpeg", "application/pdf"],
)
async def test_displayed_file_returns_the_file(
    tmp_path: Path, content_type: str, *, challenged: bool
):
    """A file the browser shows comes back as base64, like one it downloads."""
    dep = displaying_dep(tmp_path, content_type, challenged=challenged)

    solution = (await read_item(LinkRequest(url=FILE_URL, max_timeout=5), dep)).solution

    assert base64.b64decode(solution.response) == FILE_BYTES
    assert solution.content_type == content_type
    assert solution.headers == {"content-type": content_type}
    assert solution.url.startswith(FILE_URL)
    assert solution.user_agent == "FileBrowser/1.0"
    assert dep.page.goto.await_args.kwargs["wait_until"] == "commit"
    states = [call.kwargs["state"] for call in dep.page.wait_for_load_state.mock_calls]
    assert states == (["domcontentloaded"] if challenged else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("content_type", ["image/png", "application/pdf"])
async def test_displayed_file_too_big_for_the_browser_to_keep(
    tmp_path: Path, content_type: str
):
    """The engine drops a body over 10 MB, so the file comes from the page."""
    dep = displaying_dep(tmp_path, content_type)
    dep.page.file.body.side_effect = PlaywrightError("Response.body: evicted")

    response = await read_item(LinkRequest(url=FILE_URL, max_timeout=5), dep)

    assert base64.b64decode(response.solution.response) == FILE_BYTES
    dep.page.evaluate_read.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("content_type", ["image/png", "video/mp4", "application/pdf"])
async def test_sandboxed_file_is_never_downloaded(tmp_path: Path, content_type: str):
    """Firefox silently refuses a download from a sandboxed document."""
    dep = displaying_dep(tmp_path, content_type)
    dep.page.file.headers["content-security-policy"] = "default-src 'none'; sandbox"

    response = await read_item(LinkRequest(url=FILE_URL, max_timeout=5), dep)

    assert base64.b64decode(response.solution.response) == FILE_BYTES
    dep.page.evaluate_read.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("policy", "downloads"),
    [
        ("frame-src https://www.sandbox.paypal.com", 1),
        ("sandbox allow-same-origin allow-downloads", 1),
        ("sandbox allow-downloads", 0),
        ("default-src *, Sandbox allow-scripts", 0),
    ],
)
async def test_only_a_sandbox_that_forbids_downloads_stops_them(
    tmp_path: Path, policy: str, downloads: int
):
    """Media is downloaded unless a sandbox directive really forbids it."""
    dep = displaying_dep(tmp_path, "video/mp4")
    dep.page.file.headers["content-security-policy"] = policy

    await read_item(LinkRequest(url=FILE_URL, max_timeout=5), dep)

    assert dep.page.evaluate_read.await_count == downloads


def request_ending(status: HTTPStatus) -> MagicMock:
    """Build the response to the download's own request."""
    response = MagicMock(url=FILE_URL, status=status, headers={})
    response.request.is_navigation_request.return_value = True
    return response


@pytest.mark.asyncio
async def test_refused_download_fails_at_once(tmp_path: Path):
    """A download request that ends without a download is a 502, not a full wait."""
    dep = displaying_dep(tmp_path, "video/mp4")

    def refuse(_script: str) -> None:
        response = request_ending(HTTPStatus.FORBIDDEN)
        emit(dep.page, "response", response)
        emit(dep.page, "requestfailed", response.request)

    dep.page.evaluate_read.side_effect = refuse

    with pytest.raises(HTTPException) as exc:
        await asyncio.wait_for(read_item(LinkRequest(url=FILE_URL), dep), timeout=5)

    assert exc.value.status_code == HTTPStatus.BAD_GATEWAY


@pytest.mark.asyncio
async def test_other_requests_ending_do_not_refuse_the_download(tmp_path: Path):
    """The shown document and a redirect also end before the download starts."""
    dep = displaying_dep(tmp_path, "video/mp4")

    def redirect(_script: str) -> None:
        emit(dep.page, "requestfailed", dep.page.file.request)
        response = request_ending(HTTPStatus.FOUND)
        emit(dep.page, "response", response)
        emit(dep.page, "requestfinished", response.request)
        start_download(dep.page, tmp_path, "video/mp4")

    dep.page.evaluate_read.side_effect = redirect

    response = await read_item(LinkRequest(url=FILE_URL, max_timeout=5), dep)

    assert base64.b64decode(response.solution.response) == FILE_BYTES


@pytest.mark.asyncio
@pytest.mark.parametrize("content_type", ["image/png", "application/pdf"])
@pytest.mark.parametrize(
    ("event", "failure", "expected"),
    [
        (None, None, HTTPStatus.REQUEST_TIMEOUT),
        ("requestfailed", "NS_ERROR_NET_RESET", HTTPStatus.BAD_GATEWAY),
        ("requestfinished", None, None),
    ],
)
async def test_displayed_file_still_arriving(
    tmp_path: Path,
    content_type: str,
    event: str | None,
    failure: str | None,
    expected: HTTPStatus | None,
):
    """The file is read once received; one that never ends is a timeout."""
    dep = displaying_dep(tmp_path, content_type)
    file_request = dep.page.file.request
    file_request.timing = {"responseEnd": -1}

    def end() -> None:
        file_request.failure = failure
        emit(dep.page, event, file_request)

    if event:
        asyncio.get_running_loop().call_later(0.1, end)
    reading = asyncio.wait_for(
        read_item(LinkRequest(url=FILE_URL, max_timeout=1), dep), timeout=5
    )

    if expected is None:
        solution = (await reading).solution
        assert base64.b64decode(solution.response) == FILE_BYTES
        return
    with pytest.raises(HTTPException) as exc:
        await reading
    assert exc.value.status_code == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("content_type", ["video/mp4", "application/pdf"])
@pytest.mark.parametrize(
    ("effect", "expected"),
    [
        (never, HTTPStatus.REQUEST_TIMEOUT),
        (PlaywrightError("Page.evaluate: broken"), HTTPStatus.BAD_GATEWAY),
    ],
)
async def test_unreadable_displayed_file_is_an_error(
    tmp_path: Path, content_type: str, effect: object, expected: HTTPStatus
):
    """A shown file that cannot be read never degrades to the viewer HTML."""
    dep = displaying_dep(tmp_path, content_type)
    dep.page.file.body.side_effect = PlaywrightError("Response.body: evicted")
    dep.page.evaluate_read.side_effect = effect

    with pytest.raises(HTTPException) as exc:
        await asyncio.wait_for(
            read_item(LinkRequest(url=FILE_URL, max_timeout=1), dep), timeout=5
        )

    assert exc.value.status_code == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("content_type", ["image/png", "application/pdf"])
async def test_return_only_cookies_does_not_read_a_displayed_file(
    tmp_path: Path, content_type: str
):
    """A shown file is left alone when only the cookies are wanted."""
    dep = displaying_dep(tmp_path, content_type)

    response = await read_item(LinkRequest(url=FILE_URL, return_only_cookies=True), dep)

    assert response.solution.response == ""
    assert response.solution.content_type == "text/html"
    dep.page.evaluate_read.assert_not_awaited()
    dep.page.file.body.assert_not_awaited()
    dep.page.wait_for_load_state.assert_not_awaited()


@pytest.mark.asyncio
async def test_html_page_keeps_its_load_sequence():
    """HTML waits for every load state and runs no script in the page."""
    dep = fake_dep()

    await read_item(LinkRequest(url="https://example.test/login"), dep)

    calls = dep.page.wait_for_load_state.mock_calls
    states = [call.kwargs.get("state") or call.args[0] for call in calls]
    assert states == ["domcontentloaded", "load", "networkidle"]
    dep.page.evaluate_read.assert_not_awaited()


@pytest.mark.parametrize(
    "body",
    ["{bad", "[]", '{"url": "ftp://example.test"}', '{"maxTimeout": "soon"}'],
)
def test_invalid_request_is_rejected_without_a_browser(body: str):
    """A malformed body is the client's error, reported before a browser starts."""
    with patch("src.utils.InvisiblePlaywright") as launcher:
        response = client.post("/v1", content=body)

    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY
    assert response.json()["detail"][0]["msg"]
    launcher.assert_not_called()
