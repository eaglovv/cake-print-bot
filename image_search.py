import io
from dataclasses import dataclass
from typing import List

from PIL import Image, ImageFilter

from config import GEMINI_API_KEY


@dataclass
class HdCandidate:
    source_label: str
    image_bytes: bytes
    width: int
    height: int


last_debug_error: str = ""


def suggest_search_query(cutout_rgba: Image.Image) -> str:
    """Через текстовый Gemini определяет объект на куске и формирует короткий запрос."""
    global last_debug_error
    last_debug_error = ""

    if not GEMINI_API_KEY:
        last_debug_error = "GEMINI_API_KEY is empty"
        return "cartoon character clipart png"

    try:
        from google import genai
        from google.genai import types

        buf = io.BytesIO()
        cutout_rgba.convert("RGBA").save(buf, format="PNG")

        client = genai.Client(api_key=GEMINI_API_KEY)
        prompt = (
            "Identify the single subject on this cropped sticker/cake-topper image. "
            "Output ONLY a short 3-5 word English search query to find a clean, high-resolution "
            "PNG or clipart version of this exact subject on a plain background. No quotes, no markdown."
        )
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"),
                prompt,
            ],
        )
        query = (resp.text or "").strip().strip('"').strip("'")
        return query or "cartoon character clipart png"
    except Exception as e:
        last_debug_error = f"gemini_text_err: {type(e).__name__}: {e}"
        return "cartoon character clipart png"


def _make_upscaled_candidate(cutout_rgba: Image.Image, min_px: int) -> HdCandidate:
    """Аккуратно увеличивает элемент и сглаживает контуры надписей/стикеров."""
    src = cutout_rgba.convert("RGBA")
    bbox = src.getbbox()
    if bbox:
        src = src.crop(bbox)

    w, h = src.size
    target_long = max(min_px, max(w, h) * 2)
    scale = target_long / max(1, max(w, h))
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))

    # 1. Плавное масштабирование
    upscaled = src.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # 2. Лёгкое сглаживание «лесенки» на RGB и альфа-канале
    rgb = upscaled.convert("RGB").filter(ImageFilter.GaussianBlur(radius=0.55))
    rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1.3, percent=155, threshold=8))

    alpha = upscaled.getchannel("A")
    if alpha.getextrema() != (255, 255):
        alpha = alpha.filter(ImageFilter.GaussianBlur(radius=0.6))

    out_img = rgb.convert("RGBA")
    out_img.putalpha(alpha)

    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    return HdCandidate(
        source_label="Local smooth upscale",
        image_bytes=buf.getvalue(),
        width=new_w,
        height=new_h,
    )


def search_hd_candidates(
    query: str,
    cutout_rgba: Image.Image | None = None,
    min_px: int = 600,
    limit: int = 4,
    timeout_sec: int = 10,
) -> List[HdCandidate]:
    """
    Возвращает подготовленный вариант в высоком разрешении на базе вырезанного элемента,
    если внешний поиск не используется.
    """
    if cutout_rgba is None:
        return []

    cand = _make_upscaled_candidate(cutout_rgba, min_px=min_px)
    return [cand]
