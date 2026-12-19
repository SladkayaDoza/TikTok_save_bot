"""Reddit через официальный API (OAuth, app-only).

Анонимно Reddit не отдаёт посты с IP дата-центров (403), поэтому нужны ключи
своего приложения: https://www.reddit.com/prefs/apps → create app → script.
В .env: REDDIT_CLIENT_ID и REDDIT_CLIENT_SECRET. Без них ссылки Reddit
бот просто не трогает.

Здесь только API и разбор поста; скачивание файлов — в main.py.
"""
import asyncio
import html
import logging
import os
import re
import time

import aiohttp

CLIENT_ID = os.getenv("REDDIT_CLIENT_ID")
CLIENT_SECRET = os.getenv("REDDIT_CLIENT_SECRET")
# Reddit просит осмысленный User-Agent: платформа:приложение:версия
USER_AGENT = "python:meowloader:1.0 (Telegram media bot)"

# Ссылка на пост: /r/sub/comments/ID/..., /comments/ID, share-ссылка /r/sub/s/CODE, redd.it/ID
POST_URL_REGEX = re.compile(
    r'https?://(?:(?:www|old|new|m)\.)?reddit\.com/(?:r/[^/\s]+/)?(?:comments|s)/\w+'
    r'|https?://redd\.it/\w+'
)

_token: str | None = None
_token_expires = 0.0
_token_lock = asyncio.Lock()


def is_configured() -> bool:
    return bool(CLIENT_ID and CLIENT_SECRET)


def post_id_from_url(url: str) -> str | None:
    m = re.search(r'reddit\.com/(?:r/[^/\s]+/)?comments/(\w+)', url)
    if m:
        return m.group(1)
    m = re.search(r'//redd\.it/(\w+)', url)
    return m.group(1) if m else None


async def resolve_share_link(session: aiohttp.ClientSession, url: str) -> str | None:
    """reddit.com/r/sub/s/CODE (ссылка из кнопки «Поделиться») → полная ссылка на пост."""
    try:
        async with session.get(url, headers={"User-Agent": USER_AGENT}, allow_redirects=False,
                               timeout=aiohttp.ClientTimeout(total=8)) as resp:
            location = resp.headers.get("Location")
            if location and post_id_from_url(location):
                return location.split("?")[0]
            logging.warning(f"Reddit share-ссылка {url}: HTTP {resp.status}, без редиректа на пост")
    except Exception as e:
        logging.warning(f"Reddit share-ссылка {url}: {e}")
    return None


async def _get_token(session: aiohttp.ClientSession, force: bool = False) -> str | None:
    global _token, _token_expires
    async with _token_lock:
        if _token and not force and time.monotonic() < _token_expires:
            return _token
        async with session.post(
            "https://www.reddit.com/api/v1/access_token",
            data={"grant_type": "client_credentials"},
            auth=aiohttp.BasicAuth(CLIENT_ID, CLIENT_SECRET),
            headers={"User-Agent": USER_AGENT},
            timeout=aiohttp.ClientTimeout(total=10),
        ) as resp:
            data = await resp.json(content_type=None)
            if resp.status != 200 or "access_token" not in data:
                logging.error(f"Reddit: не удалось получить токен: HTTP {resp.status} {data}")
                return None
        _token = data["access_token"]
        _token_expires = time.monotonic() + int(data.get("expires_in", 3600)) - 60
        return _token


async def fetch_post(session: aiohttp.ClientSession, post_id: str) -> dict | None:
    """Данные поста (t3_<id>) через oauth.reddit.com."""
    for attempt in range(2):
        token = await _get_token(session, force=attempt > 0)
        if not token:
            return None
        async with session.get(
            "https://oauth.reddit.com/api/info",
            params={"id": f"t3_{post_id}", "raw_json": "1"},
            headers={"User-Agent": USER_AGENT, "Authorization": f"bearer {token}"},
            timeout=aiohttp.ClientTimeout(total=10),
        ) as resp:
            if resp.status == 401 and attempt == 0:
                continue  # токен протух раньше срока — берём новый
            if resp.status != 200:
                logging.error(f"Reddit API: HTTP {resp.status} для поста {post_id}")
                return None
            data = await resp.json(content_type=None)
        children = (data.get("data") or {}).get("children") or []
        return children[0]["data"] if children else None
    return None


def _unescape(url: str | None) -> str | None:
    # raw_json=1 уже убирает &amp;, но на всякий случай
    return html.unescape(url) if url else None


def parse_post(post: dict) -> dict:
    """Что внутри поста и как это скачивать. Чистая функция — без сети.

    kind:
      images   — items: [("image"|"video", url), ...] (картинки, галерея, gif как mp4)
      video    — ytdlp_url: DASH-манифест v.redd.it (видео и звук склеит yt-dlp)
      external — ytdlp_url: внешняя ссылка (YouTube, Imgur, RedGifs...) для yt-dlp
      text     — текстовый пост или ссылка на статью: text, link
    """
    title = (post.get("title") or "").strip()
    result = {
        "title": title,
        "subreddit": post.get("subreddit_name_prefixed") or "",
        "permalink": "https://www.reddit.com" + (post.get("permalink") or ""),
        "id": post.get("id"),
        "kind": "text", "items": [], "ytdlp_url": None,
        "text": (post.get("selftext") or "").strip(), "link": None,
    }

    # Кросспост: медиа лежит в исходном посте, заголовок оставляем свой
    source = post
    if post.get("crosspost_parent_list"):
        source = post["crosspost_parent_list"][0]

    # --- Галерея ---
    if source.get("is_gallery") and source.get("media_metadata"):
        meta = source["media_metadata"]
        order = [i.get("media_id") for i in (source.get("gallery_data") or {}).get("items", [])]
        for media_id in order or list(meta):
            m = meta.get(media_id) or {}
            if m.get("status") not in (None, "valid"):
                continue
            s = m.get("s") or {}
            if m.get("e") == "AnimatedImage" and s.get("mp4"):
                result["items"].append(("video", _unescape(s["mp4"])))
            elif s.get("u") or s.get("gif"):
                result["items"].append(("image", _unescape(s.get("u") or s.get("gif"))))
        if result["items"]:
            result["kind"] = "images"
            return result

    # --- Видео Reddit ---
    reddit_video = ((source.get("secure_media") or source.get("media") or {}).get("reddit_video")
                    or ((source.get("preview") or {}).get("reddit_video_preview")))
    if source.get("is_video") and reddit_video:
        result["kind"] = "video"
        result["ytdlp_url"] = (reddit_video.get("dash_url") or reddit_video.get("hls_url")
                               or reddit_video.get("fallback_url"))
        return result

    url = _unescape(source.get("url_overridden_by_dest") or source.get("url")) or ""
    hint = source.get("post_hint") or ""

    # --- Картинка / gif ---
    is_image_url = re.search(r'\.(?:jpe?g|png|webp|gif)(?:\?|$)', url, re.I)
    if hint == "image" or (is_image_url and "redd.it" in url):
        preview_img = ((source.get("preview") or {}).get("images") or [{}])[0]
        mp4 = ((preview_img.get("variants") or {}).get("mp4") or {}).get("source", {}).get("url")
        if url.lower().split("?")[0].endswith(".gif") and mp4:
            result["items"] = [("video", _unescape(mp4))]   # gif → mp4, в Telegram играет
        else:
            result["items"] = [("image", url)]
        result["kind"] = "images"
        return result

    # --- Внешнее видео (YouTube, Imgur gifv, RedGifs, Streamable...) ---
    if hint in ("rich:video", "hosted:video") or re.search(
            r'(?:youtube\.com|youtu\.be|imgur\.com|redgifs\.com|streamable\.com|gfycat\.com)', url):
        result["kind"] = "external"
        result["ytdlp_url"] = url
        return result

    # --- Текст или ссылка на статью ---
    if not post.get("is_self") and url and "reddit.com" not in url:
        result["link"] = url
    return result
