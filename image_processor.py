import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter, ImageOps

try:
    from rembg import remove as _rembg_remove
except ImportError:
    _rembg_remove = None

DPI = 300


@dataclass
class CakeItem:
    image: Image.Image
    height_cm: float
    low_quality: bool
    mode: str


def cm_to_px(cm: float) -> int:
    return max(1, round((cm / 2.54) * DPI))


def add_white_contour(img: Image.Image, border_px: int = 15) -> Image.Image:
    """Добавляет аккуратную белую обводку вокруг вырезанного элемента."""
    alpha = img.getchannel("A")
    dilated = alpha.filter(ImageFilter.MaxFilter(border_px * 2 + 1))
    dilated = dilated.filter(ImageFilter.GaussianBlur(radius=1.5))

    white_bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    contour_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    contour_layer.paste(white_bg, mask=dilated)

    return Image.alpha_composite(contour_layer, img)


def _fallback_remove_bg(img: Image.Image) -> Image.Image:
    """Простой фолбэк без rembg: убирает почти белый/светлый фон, если альфы ещё нет."""
    rgba = img.convert("RGBA")
    arr = np.array(rgba, dtype=np.uint8)
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3]

    # Если уже есть прозрачные пиксели — не трогаем альфу
    if np.any(alpha < 250):
        return rgba

    is_light = (rgb[:, :, 0] >= 242) & (rgb[:, :, 1] >= 242) & (rgb[:, :, 2] >= 242)
    arr[:, :, 3] = np.where(is_light, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGBA")


def process_image(raw_bytes: bytes, target_height_cm: float, mode: str) -> CakeItem:
    """
    mode:
      'sticker' — вырезать фон + белая обводка
      'cut'     — вырезать фон без обводки
      'keep'    — сохранить исходный фон (например, для фото или паспорта)
    """
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")

    if mode in ("cut", "sticker"):
        if _rembg_remove is not None:
            img = _rembg_remove(img)
        else:
            img = _fallback_remove_bg(img)

        bbox = img.getbbox()
        if bbox:
            img = img.crop(bbox)
        if mode == "sticker":
            img = ImageOps.expand(img, border=24, fill=(0, 0, 0, 0))
            img = add_white_contour(img, border_px=14)
            bbox_after = img.getbbox()
            if bbox_after:
                img = img.crop(bbox_after)

    target_h_px = cm_to_px(target_height_cm)
    orig_w, orig_h = img.size

    # Если исходный объект по высоте меньше 75% целевого размера — предупреждаем о возможной потере резкости
    low_quality = orig_h < (target_h_px * 0.75)

    scale = target_h_px / orig_h
    target_w_px = max(1, round(orig_w * scale))
    resized = img.resize((target_w_px, target_h_px), Image.Resampling.LANCZOS)

    return CakeItem(
        image=resized,
        height_cm=target_height_cm,
        low_quality=low_quality,
        mode=mode,
    )