from typing import List
from PIL import Image
import rectpack

from image_processor import DPI, CakeItem, cm_to_px

A4_WIDTH_PX = cm_to_px(21.0)   # 2480 px
A4_HEIGHT_PX = cm_to_px(29.7)  # 3508 px


def _try_pack(
    items: List[CakeItem],
    item_gap_px: int,
    edge_gap_px: int,
    algo,
    allow_rotation: bool,
) -> List[Image.Image] | None:
    usable_w = A4_WIDTH_PX - edge_gap_px * 2
    usable_h = A4_HEIGHT_PX - edge_gap_px * 2

    if usable_w <= 0 or usable_h <= 0:
        raise ValueError("Слишком большие поля от краёв листа А4.")

    # Сортируем от крупных к мелким — крупный декор ложится первым, мелочь добивает пустоты
    ordered = sorted(
        enumerate(items),
        key=lambda pair: max(pair[1].image.size[0], pair[1].image.size[1]),
        reverse=True,
    )

    for orig_idx, item in ordered:
        w, h = item.image.size
        fits_normal = w <= usable_w and h <= usable_h
        fits_rotated = allow_rotation and h <= usable_w and w <= usable_h
        if not (fits_normal or fits_rotated):
            raise ValueError(
                f"Элемент #{orig_idx + 1} ({item.height_cm} см) не помещается на лист А4 с заданными полями."
            )

    packer = rectpack.newPacker(
        rotation=allow_rotation,
        sort_algo=rectpack.SORT_NONE,
        pack_algo=algo,
    )

    # Добавляем item_gap_px справа и снизу каждого прямоугольника,
    # чтобы расстояние между соседними картинками было не меньше item_gap_px
    for orig_idx, item in ordered:
        w, h = item.image.size
        packer.add_rect(w + item_gap_px, h + item_gap_px, rid=orig_idx)

    # Добавляем item_gap_px к рабочей зоне, чтобы крайние элементы не вылезли за usable_w / usable_h
    bin_w = usable_w + item_gap_px
    bin_h = usable_h + item_gap_px

    for _ in range(len(items) + 1):
        packer.add_bin(bin_w, bin_h)

    packer.pack()

    placed_rids = {rect.rid for abin in packer for rect in abin}
    if len(placed_rids) != len(items):
        return None

    sheets: List[Image.Image] = []
    for abin in packer:
        if len(abin) == 0:
            continue
        sheet = Image.new("RGB", (A4_WIDTH_PX, A4_HEIGHT_PX), (255, 255, 255))
        for rect in abin:
            item = items[rect.rid]
            img = item.image
            was_rotated = allow_rotation and rect.width != (img.size[0] + item_gap_px)
            if was_rotated:
                img = img.rotate(-90, expand=True)

            paste_x = edge_gap_px + rect.x
            paste_y = edge_gap_px + rect.y
            sheet.paste(img, (paste_x, paste_y), mask=img)
        sheets.append(sheet)

    return sheets


def pack_a4_sheets(
    items: List[CakeItem],
    gap_cm: float = 1.5,
    edge_gap_cm: float = 0.5,
    allow_rotation: bool = False,
) -> List[Image.Image]:
    """
    Собирает плотные листы А4 (300 DPI) с гарантированным зазором gap_cm (1.0 или 1.5 см) между элементами.
    """
    if not items:
        raise ValueError("Список элементов пуст.")

    item_gap_px = cm_to_px(gap_cm)
    edge_gap_px = cm_to_px(edge_gap_cm)

    algos = [
        rectpack.MaxRectsBssf,
        rectpack.MaxRectsBl,
        rectpack.MaxRectsBaf,
        rectpack.MaxRectsBlsf,
        rectpack.SkylineMwfl,
        rectpack.GuillotineBssfSas,
    ]

    best_sheets: List[Image.Image] | None = None
    for algo in algos:
        candidate = _try_pack(items, item_gap_px, edge_gap_px, algo, allow_rotation)
        if candidate is None:
            continue
        if best_sheets is None or len(candidate) < len(best_sheets):
            best_sheets = candidate
            if len(best_sheets) == 1:
                break

    if best_sheets is None:
        raise RuntimeError("Не удалось разложить элементы на лист А4.")

    return best_sheets