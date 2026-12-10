"""Headless browser service for the agent swarm (Playwright + Chromium).

The model can't see pixels, so every response is a text snapshot: the page title,
URL, visible text, and a numbered list of things it can interact with:

    [3] a Pricing -> https://example.com/pricing
    [7] input(search) Search docs

The model then acts by number: {"action": "click", "ref": 3}. Numbers are stamped
on the elements (data-agent-ref) when the snapshot is taken.

Safety: every request the page makes is checked, and anything that resolves to a
private, loopback or link-local address is blocked, so a page can't use the
browser to reach your internal services. Downloads are refused.
"""

from __future__ import annotations

import asyncio
import ipaddress
import os
import socket
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException
from playwright.async_api import Browser, Locator, Page, Route, async_playwright
from playwright.async_api import Error as PlaywrightError
from pydantic import BaseModel

MAX_SESSIONS = int(os.environ.get("BROWSER_MAX_SESSIONS", "4"))
SESSION_TTL = int(os.environ.get("BROWSER_SESSION_TTL", "900"))
SHOTS = os.environ.get("BROWSER_SCREENSHOT_DIR", "/workspace/screenshots")
EXECUTABLE = os.environ.get("BROWSER_EXECUTABLE") or None  # default: Playwright's bundled Chromium
ALLOW_HOSTS = {h.strip() for h in os.environ.get("BROWSER_ALLOW_HOSTS", "").split(",") if h.strip()}

SNAPSHOT_JS = r"""() => {
  document.querySelectorAll('[data-agent-ref]').forEach(e => e.removeAttribute('data-agent-ref'));
  const sel = 'a[href], button, input, textarea, select, '
    + '[role=button], [role=link], [contenteditable=true]';
  const items = []; let n = 0;
  for (const el of document.querySelectorAll(sel)) {
    const r = el.getBoundingClientRect(); const st = getComputedStyle(el);
    const hidden = st.visibility === 'hidden' || st.display === 'none';
    if (!r.width || !r.height || hidden) continue;
    n += 1; el.setAttribute('data-agent-ref', String(n));
    const label = (el.innerText || el.value || el.getAttribute('aria-label')
      || el.getAttribute('placeholder') || el.getAttribute('title') || el.getAttribute('name')
      || '').trim().replace(/\s+/g, ' ').slice(0, 80);
    const typed = el.type && el.tagName !== 'BUTTON';
    const kind = el.tagName.toLowerCase() + (typed ? '(' + el.type + ')' : '');
    items.push('[' + n + '] ' + kind + ' ' + label + (el.href ? ' -> ' + el.href : ''));
    if (n >= 150) break;
  }
  const text = document.body ? document.body.innerText.replace(/\n{3,}/g, '\n\n') : '';
  return {items, text: text.slice(0, 12000)};
}"""


async def is_public(url: str) -> bool:
    u = urlparse(url)
    if u.scheme in {"data", "blob", "about"}:
        return True
    if u.scheme not in {"http", "https"} or not u.hostname:
        return False
    if u.hostname in ALLOW_HOSTS:
        return True
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(u.hostname, None)
    except socket.gaierror:
        return False
    return all(ipaddress.ip_address(i[4][0]).is_global for i in infos)


class Session:
    def __init__(self, page: Page) -> None:
        self.page = page
        self.used = time.time()


state: dict[str, Any] = {"sessions": {}}


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    async with async_playwright() as p:
        state["browser"] = await p.chromium.launch(
            executable_path=EXECUTABLE, args=["--disable-dev-shm-usage"]
        )
        reaper = asyncio.create_task(_reap())
        yield
        reaper.cancel()
        await state["browser"].close()


app = FastAPI(title="agent-browser", lifespan=lifespan)


async def _reap() -> None:
    while True:
        await asyncio.sleep(60)
        for sid, s in list(state["sessions"].items()):
            if time.time() - s.used > SESSION_TTL:
                await _close(sid)


async def _close(sid: str) -> None:
    s = state["sessions"].pop(sid, None)
    if s:
        await s.page.context.close()


async def _guard(route: Route) -> None:
    if await is_public(route.request.url):
        await route.continue_()
    else:
        await route.abort("blockedbyclient")


async def snapshot(page: Page, note: str = "") -> dict[str, Any]:
    await page.wait_for_load_state("domcontentloaded")
    data = await page.evaluate(SNAPSHOT_JS)
    return {
        "title": await page.title(),
        "url": page.url,
        "note": note,
        "text": data["text"],
        "elements": data["items"],
    }


class NewSession(BaseModel):
    url: str


class Act(BaseModel):
    action: Literal["goto", "click", "type", "press", "select", "scroll", "back", "screenshot"]
    ref: int | None = None
    text: str = ""


@app.post("/sessions")
async def new_session(req: NewSession) -> dict[str, Any]:
    if len(state["sessions"]) >= MAX_SESSIONS:
        oldest = min(state["sessions"], key=lambda k: state["sessions"][k].used)
        await _close(oldest)
    if not await is_public(req.url):
        raise HTTPException(400, "URL is not public; blocked")
    browser: Browser = state["browser"]
    context = await browser.new_context(
        accept_downloads=False, viewport={"width": 1280, "height": 900}
    )
    await context.route("**/*", _guard)
    page = await context.new_page()
    sid = uuid.uuid4().hex[:12]
    state["sessions"][sid] = Session(page)
    try:
        await page.goto(req.url, timeout=30000)
    except PlaywrightError as e:
        await _close(sid)
        raise HTTPException(502, f"could not load page: {str(e).splitlines()[0]}") from e
    return {"session": sid, **await snapshot(page)}


@app.post("/sessions/{sid}/act")
async def act(sid: str, req: Act) -> dict[str, Any]:
    s = state["sessions"].get(sid)
    if not s:
        raise HTTPException(404, "session expired; open the page again")
    s.used = time.time()
    page = s.page
    target = page.locator(f'[data-agent-ref="{req.ref}"]') if req.ref is not None else None
    if req.action in {"click", "type", "select"} and target is None:
        raise HTTPException(400, f"{req.action} needs a ref number from the last snapshot")
    note = ""
    try:
        note = await _do(page, req, target, sid)
    except (
        PlaywrightError
    ) as e:  # timeouts, detached elements, navigation errors -> back to the model
        raise HTTPException(502, f"{req.action} failed: {str(e).splitlines()[0]}") from e
    return await snapshot(page, note)


async def _do(page: Page, req: Act, target: Locator | None, sid: str) -> str:
    note = ""
    match req.action:
        case "goto":
            if not await is_public(req.text):
                raise HTTPException(400, "URL is not public; blocked")
            await page.goto(req.text, timeout=30000)
        case "click":
            assert target is not None
            await target.click(timeout=10000)
            await page.wait_for_timeout(800)
        case "type":
            assert target is not None
            await target.fill(req.text, timeout=10000)
        case "press":
            await page.keyboard.press(req.text or "Enter")
            await page.wait_for_timeout(800)
        case "select":
            assert target is not None
            await target.select_option(req.text, timeout=10000)
        case "scroll":
            await page.mouse.wheel(0, -800 if req.text == "up" else 800)
        case "back":
            await page.go_back()
        case "screenshot":
            Path(SHOTS).mkdir(parents=True, exist_ok=True)
            path = f"{SHOTS}/{sid}-{int(time.time())}.png"
            await page.screenshot(path=path)
            note = f"saved {path.removeprefix('/workspace/')}"
    return note


@app.delete("/sessions/{sid}")
async def close(sid: str) -> dict[str, str]:
    await _close(sid)
    return {"closed": sid}


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"ok": True, "sessions": len(state["sessions"])}
