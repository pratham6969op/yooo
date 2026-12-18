"""Anonymous, read-only Twitch IRC over WebSocket, with auto-reconnect."""
import asyncio
import logging
import random

import websockets

log = logging.getLogger("vd.chat")
IRC_URL = "wss://irc-ws.chat.twitch.tv:443"

_UNESCAPE = {"\\s": " ", "\\:": ";", "\\\\": "\\", "\\r": "", "\\n": ""}


def _unescape(v: str) -> str:
    for k, rep in _UNESCAPE.items():
        v = v.replace(k, rep)
    return v


def parse_irc_line(line: str):
    """Return (tags, prefix, command, params, trailing)."""
    tags = {}
    if line.startswith("@"):
        raw, line = line.split(" ", 1)
        for kv in raw[1:].split(";"):
            k, _, v = kv.partition("=")
            tags[k] = _unescape(v)
    prefix = ""
    if line.startswith(":"):
        prefix, line = line[1:].split(" ", 1)
    if " :" in line:
        head, trailing = line.split(" :", 1)
    else:
        head, trailing = line, ""
    parts = head.split()
    command = parts[0] if parts else ""
    return tags, prefix, command, parts[1:], trailing


class ChatListener:
    """Calls handler.on_privmsg / on_usernotice / on_room_id."""

    def __init__(self, channel: str, handler, stale_timeout_s: float = 420):
        self.channel = channel
        self.handler = handler
        self.stale_timeout_s = stale_timeout_s

    async def run(self):
        backoff = 1
        while True:
            try:
                async with websockets.connect(IRC_URL) as ws:
                    await self._handshake(ws)
                    log.info("chat_connected", extra={"data": {"channel": self.channel}})
                    backoff = 1
                    while True:
                        raw = await asyncio.wait_for(ws.recv(), timeout=self.stale_timeout_s)
                        for line in raw.split("\r\n"):
                            if line:
                                await self._handle(ws, line)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.warning("chat_disconnected", extra={"data": {"error": repr(e)[:120], "retry_in_s": backoff}})
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)

    async def _handshake(self, ws):
        await ws.send("CAP REQ :twitch.tv/tags twitch.tv/commands")
        await ws.send("PASS SCHMOOPIIE")  # conventional placeholder for anonymous login
        await ws.send(f"NICK justinfan{random.randint(10000, 99999)}")
        await ws.send(f"JOIN #{self.channel}")

    async def _handle(self, ws, line: str):
        tags, prefix, cmd, params, trailing = parse_irc_line(line)
        if cmd == "PING":
            await ws.send(f"PONG :{trailing or 'tmi.twitch.tv'}")
        elif cmd == "PRIVMSG":
            user = tags.get("display-name") or prefix.split("!")[0]
            text = trailing
            if text.startswith("\x01ACTION "):
                text = text[8:].rstrip("\x01")
            if tags.get("room-id"):
                self.handler.on_room_id(tags["room-id"])
            self.handler.on_privmsg(user, text, tags)
        elif cmd == "USERNOTICE":
            if tags.get("room-id"):
                self.handler.on_room_id(tags["room-id"])
            self.handler.on_usernotice(tags, trailing)
        elif cmd == "ROOMSTATE":
            if tags.get("room-id"):
                self.handler.on_room_id(tags["room-id"])
        elif cmd == "RECONNECT":
            raise ConnectionError("Twitch asked us to reconnect")
        elif cmd == "NOTICE":
            log.warning("twitch_notice", extra={"data": {"text": trailing[:150]}})
