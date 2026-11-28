import io
from dataclasses import dataclass
from typing import List

import requests
from PIL import Image

from config import GEMINI_API_KEY, SERPAPI_KEY


@dataclass
class HdCandidate:
    source_label: str
    image_bytes: bytes
    width: int
    height: int


def suggest_search_query(cutout_rgba: Image.Image) -> str:
    """Через Gemini определяет объект на вырезанном куске и формирует короткий запрос."""
    if not GEMINI_API_KEY:
        print("[GEMINI QUERY ERR] GEMINI_API_KEY is empty")
        return "cartoon character clipart png high resolution"

    try:
        from google import genai
        from google.genai import types

        buf = io.BytesIO()
        cutout_rgba.convert("RGBA").save(buf, format="PNG")

        client = genai.Client(api_key=GEMINI_API_KEY)
        prompt = (
            "Identify the single subject on this cropped sticker/cake-topper image. "
            "Output ONLY a short 3-6 word English search query to find a clean, high-resolution "
            "PNG or clipart version of this exact subject. No quotes, no markdown."
        )
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"),
                prompt,
            ],
        )
        query = (resp.text or "").strip().strip('"').strip("'")
        return query or "cartoon character clipart png high resolution"
    except Exception as e:
        print("[GEMINI QUERY ERR]", repr(e))
        return "cartoon character clipart png high resolution"


def generate_clean_variant_gemini(cutout_rgba: Image.Image, hint_query: str = "") -> HdCandidate | None:
    """
    Запасной вариант через Gemini: перерисовывает/очищает элемент на чистом белом фоне
    в высоком разрешении, если внешний поиск картинок не настроен или ничего не нашёл.
    """
    if not GEMINI_API_KEY:
        print("[GEMINI IMG ERR] GEMINI_API_KEY is empty")
        return None

    try:
        from google import genai
        from google.genai import types

        buf = io.BytesIO()
        cutout_rgba.convert("RGBA").save(buf, format="PNG")

        client = genai.Client(api_key=GEMINI_API_KEY)
        subject_part = f" ({hint_query})" if hint_query else ""
        prompt = (
            f"Recreate this exact sticker/cake topper element{subject_part} cleanly and sharply "
            "on a solid pure white background (#FFFFFF). Keep the exact character/design, "
            "remove blur and compression artifacts, no extra objects, no text."
        )
        resp = client.models.generate_content(
            model="gemini-2.5-flash-image",
            contents=[
                types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"),
                prompt,
            ],
            config=types.GenerateContentConfig(
                response_modalities=["IMAGE"],
            ),
        )

        candidates_list = getattr(resp, "candidates", None) or []
        if not candidates_list:
            print("[GEMINI IMG ERR] Empty candidates in response")
            return None

        content = getattr(candidates_list[0], "content", None)
        parts = getattr(content, "parts", None) or []

        for part in parts:
            inline = getattr(part, "inline_data", None)
            if inline and getattr(inline, "data", None):
                raw = inline.data
                with Image.open(io.BytesIO(raw)) as im:
                    w, h = im.size
                return HdCandidate(
                    source_label="Gemini clean variant",
                    image_bytes=raw,
                    width=w,
                    height=h,
                )

        print("[GEMINI IMG ERR] No image inline_data in response parts")
    except Exception as e:
        print("[GEMINI IMG ERR]", repr(e))
        return None

    return None


def search_hd_candidates(
    query: str,
    cutout_rgba: Image.Image | None = None,
    min_px: int = 600,
    limit: int = 4,
    timeout_sec: int = 12,
) -> List[HdCandidate]:
    """
    Ищет крупные картинки через SerpApi (если задан SERPAPI_KEY),
    а если поиск не настроен или не дал результатов — отдаёт чистый вариант через Gemini.
    """
    candidates: List[HdCandidate] = []

    if SERPAPI_KEY and query:
        params = {
            "engine": "google_images",
            "q": query,
            "api_key": SERPAPI_KEY,
            "tbs": "isz:l",
            "num": limit * 3,
        }
        try:
            resp = requests.get("https://serpapi.com/search.json", params=params, timeout=timeout_sec)
            resp.raise_for_status()
            results = resp.json().get("images_results") or []

            for item in results:
                if len(candidates) >= limit:
                    break
                img_url = item.get("original")
                if not img_url or not isinstance(img_url, str):
                    continue
                try:
                    img_resp = requests.get(
                        img_url,
                        timeout=timeout_sec,
                        headers={"User-Agent": "Mozilla/5.0"},
                    )
                    img_resp.raise_for_status()
                    raw = img_resp.content
                    with Image.open(io.BytesIO(raw)) as im:
                        w, h = im.size
                    if max(w, h) < min_px:
                        continue
                    candidates.append(
                        HdCandidate(
                            source_label=img_url,
                            image_bytes=raw,
                            width=w,
                            height=h,
                        )
                    )
                except Exception:
                    continue
        except Exception as e:
            print("[SERPAPI ERR]", repr(e))

    if not candidates and cutout_rgba is not None:
        gen_cand = generate_clean_variant_gemini(cutout_rgba, hint_query=query)
        if gen_cand:
            candidates.append(gen_cand)

    return candidates