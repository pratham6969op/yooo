"""Minimal async Twitch Helix client (app access token, client-credentials flow)."""
import asyncio
import logging

import httpx

log = logging.getLogger("vd.helix")
TOKEN_URL = "https://id.twitch.tv/oauth2/token"
API = "https://api.twitch.tv/helix"


class HelixClient:
    def __init__(self, client_id, client_secret, transport=None):
        self.client_id, self.client_secret = client_id, client_secret
        self.http = httpx.AsyncClient(timeout=15, transport=transport)
        self.token = None

    async def _ensure_token(self):
        if self.token:
            return
        r = await self.http.post(TOKEN_URL, data={
            "client_id": self.client_id, "client_secret": self.client_secret,
            "grant_type": "client_credentials"})
        r.raise_for_status()
        self.token = r.json()["access_token"]
        log.info("helix_token_ok")

    async def _get(self, path, params, raw=False):
        for _ in range(3):
            await self._ensure_token()
            r = await self.http.get(f"{API}{path}", params=params, headers={
                "Client-Id": self.client_id, "Authorization": f"Bearer {self.token}"})
            if r.status_code == 401:          # token expired/invalid -> fetch a new one
                self.token = None
                continue
            if r.status_code == 429:          # rate limited -> wait and retry
                await asyncio.sleep(5)
                continue
            r.raise_for_status()
            return r.json() if raw else r.json().get("data", [])
        raise RuntimeError(f"Helix request failed: {path}")

    async def get_user(self, login):
        data = await self._get("/users", {"login": login})
        return data[0] if data else None

    async def get_stream(self, user_id):
        """Returns the live-stream dict, or None if the channel is offline."""
        data = await self._get("/streams", {"user_id": user_id})
        return data[0] if data else None

    async def get_clips(self, broadcaster_id, started_at_iso):
        return await self._get("/clips", {"broadcaster_id": broadcaster_id,
                                          "started_at": started_at_iso, "first": 100})

    async def get_clips_range(self, broadcaster_id, started_at_iso, ended_at_iso, max_pages=10):
        """All clips in a time range (follows pagination). Used by evaluate.py --refresh-clips."""
        out, cursor = [], None
        for _ in range(max_pages):
            params = {"broadcaster_id": broadcaster_id, "started_at": started_at_iso,
                      "ended_at": ended_at_iso, "first": 100}
            if cursor:
                params["after"] = cursor
            page = await self._get("/clips", params, raw=True)
            out += page.get("data", [])
            cursor = (page.get("pagination") or {}).get("cursor")
            if not cursor:
                break
        return out

    async def close(self):
        await self.http.aclose()
