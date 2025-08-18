from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional, Tuple
from collections import deque

import httpx
from telegram import Update
from telegram.constants import ParseMode
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes

# Load .env so os.getenv picks up values when running as a script
try:
    from dotenv import load_dotenv, find_dotenv

    load_dotenv(find_dotenv())
except Exception:
    pass


# -------- Config (set via env or edit defaults) --------
BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
SERVER_BASE = os.getenv("RAG_SERVER_URL", "http://127.0.0.1:8000/").rstrip("/") + "/"

# Fixed RAG params (adjust to your preference)
RAG_PARAMS = {
    "n": int(os.getenv("RAG_N", "30")),
    "m": int(os.getenv("RAG_M", "16")),
    "alpha": float(os.getenv("RAG_ALPHA", "0.75")),
    "fusion": os.getenv("RAG_FUSION", "ranked"),
    "include_sections": False,
    "sections_per_paper": 0,
    "section_alpha": float(os.getenv("RAG_SECTION_ALPHA", "0.75")),
    "section_fusion": os.getenv("RAG_SECTION_FUSION", "ranked"),
    "section_limit": int(os.getenv("RAG_SECTION_LIMIT", "16")),
    "k": int(os.getenv("RAG_K", "10")),
    "parse_mode": os.getenv("RAG_PARSE_MODE", "latex"),
    "expand_queries": True,
    "max_expanded_queries": int(os.getenv("RAG_MAX_EXPANDED", "20")),
    "cross_fusion": os.getenv("RAG_CROSS_FUSION", "ranked"),
    "return_answer": True,
}

# Concurrency & timing
WORKER_CONCURRENCY = int(os.getenv("BOT_CONCURRENCY", "1"))
STATUS_POLL_INTERVAL = float(os.getenv("BOT_STATUS_POLL_SEC", "1.5"))
HTTP_TIMEOUT = float(os.getenv("BOT_HTTP_TIMEOUT", "300"))


# -------- Queue structures --------
@dataclass
class QueueItem:
    chat_id: int
    user_id: int
    query: str
    pos_msg_id: Optional[int] = None
    status_msg_id: Optional[int] = None
    job_id: Optional[str] = None
    last_stage: Optional[str] = None
    last_percent: Optional[float] = None


QUEUE: Deque[QueueItem] = deque()
ACTIVE: int = 0
LOCK = asyncio.Lock()
# Per-user single-flight limiter: user_id -> QueueItem
USER_PENDING: Dict[int, QueueItem] = {}


def _chunk_text(text: str, max_len: int = 3500) -> list[str]:
    if not text:
        return []
    out: list[str] = []
    i = 0
    while i < len(text):
        out.append(text[i : i + max_len])
        i += max_len
    return out


async def _broadcast_positions(app) -> None:
    # Notify all queued users of their updated positions
    total = len(QUEUE)
    for idx, item in enumerate(QUEUE, start=1):
        txt = f"Queue update: position {idx} of {total}."
        try:
            if item.pos_msg_id:
                await app.bot.edit_message_text(chat_id=item.chat_id, message_id=item.pos_msg_id, text=txt)
            else:
                msg = await app.bot.send_message(chat_id=item.chat_id, text=txt)
                item.pos_msg_id = msg.message_id
        except Exception:
            # Fallback to sending new message
            try:
                msg = await app.bot.send_message(chat_id=item.chat_id, text=txt)
                item.pos_msg_id = msg.message_id
            except Exception:
                pass


async def _start_job(client: httpx.AsyncClient, question: str) -> str:
    payload = dict(RAG_PARAMS)
    payload["query"] = question
    resp = await client.post(SERVER_BASE + "query_async", json=payload, timeout=HTTP_TIMEOUT)
    resp.raise_for_status()
    data = resp.json()
    return data["job_id"]


async def _poll_status(client: httpx.AsyncClient, job_id: str) -> Tuple[str, Optional[str], Optional[float]]:
    resp = await client.get(SERVER_BASE + f"query_status/{job_id}", timeout=max(10.0, STATUS_POLL_INTERVAL + 2.0))
    resp.raise_for_status()
    data = resp.json()
    return data.get("status", "unknown"), data.get("stage"), data.get("percent")


async def _fetch_result(client: httpx.AsyncClient, job_id: str) -> dict:
    resp = await client.get(SERVER_BASE + f"query_result/{job_id}", timeout=HTTP_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


async def _process_item(app, item: QueueItem) -> None:
    global ACTIVE
    async with httpx.AsyncClient() as client:
        # Update position message and send status starter
        try:
            if item.pos_msg_id:
                await app.bot.edit_message_text(chat_id=item.chat_id, message_id=item.pos_msg_id, text="Starting your request...")
            else:
                msg = await app.bot.send_message(chat_id=item.chat_id, text="Starting your request...")
                item.pos_msg_id = msg.message_id
        except Exception:
            pass

        # Start async job on the RAG server
        try:
            job_id = await _start_job(client, item.query)
            item.job_id = job_id
        except Exception as e:
            await app.bot.send_message(chat_id=item.chat_id, text=f"Failed to start job: {e}")
            return

        # Create or update a status message to edit in place
        try:
            status_msg = await app.bot.send_message(chat_id=item.chat_id, text=f"Job {item.job_id}: queued...")
            item.status_msg_id = status_msg.message_id
        except Exception:
            item.status_msg_id = None

        # Poll status until done/error
        last_stage = None
        last_percent = None
        while True:
            try:
                state, stage, percent = await _poll_status(client, item.job_id)
            except Exception as e:
                # transient errors: inform and keep trying
                try:
                    if item.status_msg_id:
                        await app.bot.edit_message_text(chat_id=item.chat_id, message_id=item.status_msg_id, text=f"Job {item.job_id}: status fetch error, retrying...")
                except Exception:
                    pass
                await asyncio.sleep(STATUS_POLL_INTERVAL)
                continue

            if stage != last_stage or percent != last_percent:
                pct = int(percent * 100) if isinstance(percent, (int, float)) else 0
                text = f"Job {item.job_id}: {stage or 'running'} ({pct}%)"
                try:
                    if item.status_msg_id:
                        await app.bot.edit_message_text(chat_id=item.chat_id, message_id=item.status_msg_id, text=text)
                    else:
                        m = await app.bot.send_message(chat_id=item.chat_id, text=text)
                        item.status_msg_id = m.message_id
                except Exception:
                    pass
                last_stage = stage
                last_percent = percent
                item.last_stage = stage
                item.last_percent = percent

            if state in ("done", "error"):
                break
            await asyncio.sleep(STATUS_POLL_INTERVAL)

        # Fetch result and deliver
        try:
            res = await _fetch_result(client, item.job_id)
        except Exception as e:
            await app.bot.send_message(chat_id=item.chat_id, text=f"Job {item.job_id} failed to fetch result: {e}")
            return

        if res.get("status") != "done":
            await app.bot.send_message(chat_id=item.chat_id, text=f"Job {item.job_id} ended with status: {res.get('status')}\n{res.get('error') or ''}")
            return

        payload = res.get("result") or {}
        answer = payload.get("answer") or ""
        citations = payload.get("citations") or []
        if not answer:
            await app.bot.send_message(chat_id=item.chat_id, text="No answer generated. Try rephrasing your question.")
        else:
            # Send answer in chunks
            for chunk in _chunk_text(answer, 3500):
                await app.bot.send_message(chat_id=item.chat_id, text=chunk)
        if citations:
            links = "\n".join(f"- {u}" for u in citations)
            await app.bot.send_message(chat_id=item.chat_id, text=f"Citations:\n{links}")


async def _worker(app) -> None:
    global ACTIVE
    while True:
        try:
            async with LOCK:
                if ACTIVE >= WORKER_CONCURRENCY or not QUEUE:
                    # nothing to do
                    pass
                else:
                    item = QUEUE.popleft()
                    ACTIVE += 1
                    # Update positions for those still waiting
                    await _broadcast_positions(app)
                    # Process outside the lock
                    asyncio.create_task(_run_and_finalize(app, item))
            await asyncio.sleep(0.3)
        except Exception:
            await asyncio.sleep(0.5)


async def _run_and_finalize(app, item: QueueItem) -> None:
    global ACTIVE
    try:
        await _process_item(app, item)
    finally:
        async with LOCK:
            ACTIVE = max(0, ACTIVE - 1)
            # Update positions for remaining
            await _broadcast_positions(app)
            # Release per-user lock
            try:
                if USER_PENDING.get(item.user_id) is item:
                    USER_PENDING.pop(item.user_id, None)
            except Exception:
                USER_PENDING.pop(item.user_id, None)


# -------- Telegram Handlers --------
async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Welcome to arXiv RAG Bot!\nUse /query <your question> to run a retrieval-augmented answer with citations."
    )


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Commands:\n/query <text> — ask a question and get a grounded answer with citations."
    )


async def query_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not BOT_TOKEN:
        await update.message.reply_text("Bot token not configured. Set TELEGRAM_BOT_TOKEN env var.")
        return
    text = (" ".join(context.args)).strip() if context.args else ""
    if not text:
        await update.message.reply_text("Usage: /query <your question>")
        return

    user_id = update.effective_user.id if update.effective_user else update.effective_chat.id
    async with LOCK:
        # Rate-limit: allow at most 1 job per user across queue+active
        if user_id in USER_PENDING:
            existing = USER_PENDING[user_id]
            # Compute current position if still queued
            pos = None
            try:
                pos = list(QUEUE).index(existing) + 1
            except ValueError:
                pos = None
            if existing.job_id is None and pos is not None:
                await update.message.reply_text(
                    f"You already have a queued request. Current position: {pos} of {len(QUEUE)}."
                )
            else:
                st = existing.last_stage or "running"
                pct = int((existing.last_percent or 0.0) * 100)
                await update.message.reply_text(
                    f"You already have a running request (job {existing.job_id}). Status: {st} ({pct}%)."
                )
            return

        item = QueueItem(chat_id=update.effective_chat.id, user_id=user_id, query=text)
        USER_PENDING[user_id] = item
        QUEUE.append(item)
        position = len(QUEUE)
        try:
            msg = await update.message.reply_text(f"Queued. Position {position} of {position}.")
            item.pos_msg_id = msg.message_id
        except Exception:
            pass
        # Inform others of updated positions
        app = context.application
        await _broadcast_positions(app)


async def status_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id if update.effective_user else update.effective_chat.id
    # Snapshot under lock
    async with LOCK:
        total_waiting = len(QUEUE)
        total_active = ACTIVE
        item = USER_PENDING.get(user_id)
        # Prepare base text
        base = f"Queue size: {total_waiting} waiting, {total_active} active."
        if not item:
            await update.message.reply_text(base + "\nNo current job for you. Use /query <text> to ask.")
            return
        # Determine user's status
        try:
            pos = list(QUEUE).index(item) + 1
        except ValueError:
            pos = None
    # Outside lock for network IO
    if item.job_id and item.job_id is not None:
        # Try to query latest status
        try:
            async with httpx.AsyncClient() as client:
                state, stage, percent = await _poll_status(client, item.job_id)
            stage = stage or item.last_stage or "running"
            pct = int((percent if percent is not None else (item.last_percent or 0.0)) * 100)
            await update.message.reply_text(base + f"\nYour job {item.job_id}: {stage} ({pct}%).")
        except Exception:
            st = item.last_stage or "running"
            pct = int((item.last_percent or 0.0) * 100)
            await update.message.reply_text(base + f"\nYour job {item.job_id}: {st} ({pct}%).")
    else:
        # Still queued
        if pos is None:
            await update.message.reply_text(base + "\nYou have a queued job, computing position...")
        else:
            await update.message.reply_text(base + f"\nYou are queued. Position {pos} of {len(QUEUE)}.")


async def on_startup(app) -> None:
    # Launch worker loop
    asyncio.create_task(_worker(app))


def main() -> None:
    if not BOT_TOKEN:
        raise SystemExit("TELEGRAM_BOT_TOKEN is not set.")
    application = ApplicationBuilder().token(BOT_TOKEN).post_init(on_startup).build()

    application.add_handler(CommandHandler("start", start_cmd))
    application.add_handler(CommandHandler("help", help_cmd))
    application.add_handler(CommandHandler("query", query_cmd))
    application.add_handler(CommandHandler("status", status_cmd))

    application.run_polling(close_loop=False)


if __name__ == "__main__":
    main()
