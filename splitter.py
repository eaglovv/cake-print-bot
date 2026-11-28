import io
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _remove_light_background_mask(
    rgba: Image.Image,
    gray_thresh: int = 238,
    sat_thresh: int = 22,
) -> np.ndarray:
    """
    Отделяет объекты от белого/светлого фона и лёгких серых теней,
    стараясь не выедать светлые участки внутри персонажей.
    """
    rgb = np.array(rgba.convert("RGB"))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Фон — только очень светлые и почти не насыщенные пиксели
    is_bg = (val >= gray_thresh) & (sat <= sat_thresh)
    fg = (~is_bg).astype(np.uint8) * 255

    # Убираем точечный шум (1-2 px)
    kernel_open = np.ones((2, 2), np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel_open)

    # Склеиваем мелкие разрывы внутри контуров (3x3)
    kernel_close = np.ones((3, 3), np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel_close)

    # Заливаем внутренние замкнутые дыры внутри контуров объектов
    h, w = fg.shape
    flood = fg.copy()
    mask = np.zeros((h + 2, w + 2), np.uint8)
    # Заливаем внешний фон с границ изображения значением 128
    for x in range(w):
        if flood[0, x] == 0:
            cv2.floodFill(flood, mask, (x, 0), 128)
        if flood[h - 1, x] == 0:
            cv2.floodFill(flood, mask, (x, h - 1), 128)
    for y in range(h):
        if flood[y, 0] == 0:
            cv2.floodFill(flood, mask, (0, y), 128)
        if flood[y, w - 1] == 0:
            cv2.floodFill(flood, mask, (w - 1, y), 128)

    # Всё, что осталось равным 0 внутри — замкнутая дыра -> делаем передним планом (255)
    holes = (flood == 0).astype(np.uint8) * 255
    return cv2.bitwise_or(fg, holes)


def split_sheet_objects(
    raw_bytes: bytes,
    min_size_px: int = 40,
    padding_px: int = 8,
) -> Tuple[List[Image.Image], Image.Image]:
    """
    Находит отдельные элементы на сборном листе, возвращает:
      1) список вырезанных RGBA-картинок
      2) превью-изображение с номерами поверх каждого найденного объекта
    """
    orig = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    binary = _remove_light_background_mask(orig)

    cutout = orig.copy()
    cutout.putalpha(Image.fromarray(binary, mode="L"))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    img_h, img_w = binary.shape
    boxes = []

    for label_id in range(1, num_labels):
        x, y, w, h, area = stats[label_id]
        if w < min_size_px or h < min_size_px or area < (min_size_px * min_size_px // 4):
            continue

        x1 = max(0, x - padding_px)
        y1 = max(0, y - padding_px)
        x2 = min(img_w, x + w + padding_px)
        y2 = min(img_h, y + h + padding_px)
        boxes.append((x1, y1, x2, y2, label_id))

    row_step = max(80, img_h // 10)
    boxes.sort(key=lambda b: (b[1] // row_step, b[0]))

    objects: List[Image.Image] = []
    preview = orig.convert("RGB").copy()
    draw = ImageDraw.Draw(preview)

    font_size = max(24, min(preview.width, preview.height) // 20)
    try:
        font = ImageFont.truetype("arialbd.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()

    for idx, (x1, y1, x2, y2, label_id) in enumerate(boxes, start=1):
        crop_rgba = np.array(cutout.crop((x1, y1, x2, y2)), dtype=np.uint8)
        sub_labels = labels[y1:y2, x1:x2]

        own_mask = (sub_labels == label_id).astype(np.uint8) * 255
        crop_rgba[:, :, 3] = np.minimum(crop_rgba[:, :, 3], own_mask)
        objects.append(Image.fromarray(crop_rgba, mode="RGBA"))

        draw.rectangle([x1, y1, x2, y2], outline=(220, 38, 38), width=3)
        tag = str(idx)
        tb = draw.textbbox((0, 0), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad = 6
        bx1, by1 = x1 + 4, y1 + 4
        bx2, by2 = min(img_w - 2, bx1 + tw + pad * 2), min(img_h - 2, by1 + th + pad * 2)
        draw.rectangle([bx1, by1, bx2, by2], fill=(220, 38, 38))
        draw.text((bx1 + pad, by1 + pad - 2), tag, fill=(255, 255, 255), font=font)

    return objects, preview