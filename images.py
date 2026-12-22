"""Image planning, retrieval (openly licensed) or generation, and placement."""
from __future__ import annotations

import os
import re
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote

import requests
from google import genai
from google.genai import types
from PIL import Image
from credentials import visitor
from tavily import TavilyClient

from model import LLMError, generate
from schemas import ImagePlan, State
from sources import HEADERS, host_of, safe_get

IMAGE_MODEL = os.getenv("GEMINI_IMAGE_MODEL", "gemini-3.1-flash-image")
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
MAX_BYTES = 8_000_000

IMAGE_SYSTEM = """Choose up to 3 helpful technical illustrations for this blog.
Use the exact section headings given. Queries are short and concrete (diagrams, architecture, logos).
Alt text and captions describe the picture only and make no factual claims."""


def image_extension(data: bytes) -> str | None:
    """Trust the file's first bytes, not the URL or the server's content type."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return None


def is_valid_image(data: bytes) -> bool:
    """Decode the whole file so truncated images never reach the article."""
    if not image_extension(data):
        return False
    try:
        with Image.open(BytesIO(data)) as picture:
            picture.load()
        return True
    except Exception:
        return False


def download(url: str) -> bytes | None:
    response = safe_get(url, timeout=15)
    if response is None or response.status_code != 200:
        return None
    data = b""
    for chunk in response.iter_content(65536):
        data += chunk
        if len(data) > MAX_BYTES:
            return None
    return data if is_valid_image(data) else None


def _plain(html: str) -> str:
    return " ".join(re.sub(r"<[^>]+>|[\[\]()*_]", " ", html or "").split())


def commons_info(params: dict) -> list[dict]:
    """Return only Wikimedia Commons files with a licence that allows reuse."""
    query = {"action": "query", "format": "json", "prop": "imageinfo",
             "iiprop": "url|extmetadata", "iiurlwidth": 1200, **params}
    pages = requests.get(COMMONS_API, params=query, headers=HEADERS, timeout=15).json()
    results = []
    for page in sorted(pages.get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 0)):
        info = (page.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata", {})
        licence = meta.get("LicenseShortName", {}).get("value", "")
        if not re.match(r"(CC0|CC BY(-SA)?( [\d.]+)?|Public domain)($| \w\w$)", licence, re.I):
            continue
        results.append({
            "title": page.get("title", ""), "url": info.get("thumburl") or info.get("url"),
            "page": info.get("descriptionurl"), "licence": licence,
            "author": _plain(meta.get("Artist", {}).get("value", ""))[:80] or "Unknown author",
            "text": page.get("title", "") + " " + _plain(meta.get("ImageDescription", {}).get("value", "")),
        })
    return results


def is_relevant(text: str, query: str) -> bool:
    words = {w for w in re.findall(r"[a-z0-9]{3,}", query.lower()) if w not in {"diagram", "image", "the", "and"}}
    found = sum(w in text.lower() for w in words)
    return bool(words) and found >= min(2, len(words))


def find_web_images(query: str) -> list[dict]:
    """Tavily image search first (Commons-hosted hits only), then Commons' own free search."""
    candidates = []
    if visitor.get().tavily:
        try:
            found = TavilyClient(api_key=visitor.get().tavily).search(
                f"{query} wikimedia commons", include_images=True, max_results=3).get("images", [])
            names = []
            for item in found:
                url = item if isinstance(item, str) else item.get("url", "")
                if host_of(url) == "upload.wikimedia.org":
                    parts = url.split("?")[0].split("/")
                    names.append("File:" + unquote(parts[-2] if "thumb" in parts else parts[-1]))
            if names:
                candidates += commons_info({"titles": "|".join(names[:5])})
        except Exception:
            pass
    try:
        candidates += commons_info({"generator": "search", "gsrsearch": query,
                                    "gsrnamespace": 6, "gsrlimit": 8})
    except Exception:
        pass
    return [c for c in candidates if is_relevant(c["text"], query)]


def generate_image(prompt: str) -> bytes:
    if not visitor.get().gemini:
        raise ValueError("Gemini image generation requires your Gemini key.")
    client = genai.Client(api_key=visitor.get().gemini, vertexai=False)
    response = client.models.generate_content(
        model=IMAGE_MODEL, contents=prompt,
        config=types.GenerateContentConfig(response_modalities=["IMAGE"]))
    for part in response.parts or []:
        if part.inline_data and part.inline_data.data:
            return part.inline_data.data
    raise RuntimeError("no image returned")


def insert_after_heading(md: str, heading: str, block: str) -> str:
    """Put the image after the first paragraph of the matching section."""
    wanted = heading.lstrip("# ").strip().lower()
    match = next((m for m in re.finditer(r"(?m)^## (.+)$", md) if m[1].strip().lower() == wanted), None)
    if not match:
        return md
    end = re.compile(r"\n\n(?=\S)").search(md, match.end() + 2)
    at = end.start() if end else len(md.rstrip())
    return md[:at] + "\n\n" + block + md[at:]


def images_node(state: State) -> dict:
    md = state["merged_md"]
    mode = state.get("image_mode", "web")
    headings = [h for h in re.findall(r"(?m)^## (.+)$", md) if h != "References"]
    if mode == "none" or not headings:
        return {"final": md, "images": []}
    try:
        plan = generate(ImagePlan, IMAGE_SYSTEM,
                        f"Subject: {state['subject']}\nHeadings:\n" + "\n".join(headings), max_tokens=900)
    except LLMError:
        return {"final": md, "images": [], "notices": ["Image planning was unavailable."]}

    folder = Path("images") / state["run_id"]
    saved, used_urls, gemini_failed = [], set(), False
    for number, spec in enumerate(plan.images[:3], 1):
        data, credit = None, ""
        if mode == "gemini" and not gemini_failed:
            try:
                data = generate_image(spec.prompt)
                credit = f"Generated with {IMAGE_MODEL}."
            except Exception:
                gemini_failed = True          # quota or access problem: use web images instead
        if not data:
            for item in find_web_images(spec.query):
                if item["url"] in used_urls:
                    continue
                data = download(item["url"])
                if data:
                    used_urls.add(item["url"])
                    credit = f"Image: {item['author']}, {item['licence']}, via [Wikimedia Commons]({item['page']})."
                    break
        ext = image_extension(data) if data and is_valid_image(data) else None
        if not ext:
            continue
        folder.mkdir(parents=True, exist_ok=True)
        name = re.sub(r"[^a-z0-9]+", "_", spec.query.lower()).strip("_")[:50] or "image"
        path = folder / f"{name}_{number}{ext}"
        path.write_bytes(data)
        block = f"![{_plain(spec.alt)}]({path.as_posix()})\n*{_plain(spec.caption)} {credit}*"
        updated = insert_after_heading(md, spec.heading, block)
        if updated != md:
            md = updated
            saved.append(path.as_posix())
        else:
            path.unlink()

    notices = []
    if gemini_failed:
        notices.append("Gemini image generation was unavailable, so web images were tried instead.")
    if not saved:
        notices.append("No suitable reusable image was found. The article was saved without images.")
    return {"final": md, "images": saved, "notices": notices}
