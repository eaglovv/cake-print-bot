from pathlib import Path
from PIL import Image, ImageOps

from image_processor import CakeItem, add_white_contour, cm_to_px
from packer import DPI, pack_a4_sheets
from splitter import split_sheet_objects

INPUT_IMAGE = Path("test_sheet.jpg")
OUT_DIR = Path("test_out")


def scale_cutout(cutout_rgba: Image.Image, height_cm: float, sticker: bool = True) -> CakeItem:
    img = cutout_rgba.copy().convert("RGBA")
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)

    if sticker:
        img = ImageOps.expand(img, border=24, fill=(0, 0, 0, 0))
        img = add_white_contour(img, border_px=14)
        bbox_after = img.getbbox()
        if bbox_after:
            img = img.crop(bbox_after)

    target_h_px = cm_to_px(height_cm)
    orig_w, orig_h = img.size
    low_quality = orig_h < (target_h_px * 0.75)

    scale = target_h_px / orig_h
    target_w_px = max(1, round(orig_w * scale))
    resized = img.resize((target_w_px, target_h_px), Image.Resampling.LANCZOS)

    return CakeItem(
        image=resized,
        height_cm=height_cm,
        low_quality=low_quality,
        mode="sticker" if sticker else "cut",
    )


def main():
    if not INPUT_IMAGE.exists():
        print(f"Положи тестовую картинку в {INPUT_IMAGE.resolve()} и перезапусти.")
        return

    OUT_DIR.mkdir(exist_ok=True)
    raw_bytes = INPUT_IMAGE.read_bytes()

    objects, preview = split_sheet_objects(raw_bytes)
    preview_path = OUT_DIR / "01_preview_numbered.png"
    preview.save(preview_path)
    print(f"Найдено элементов: {len(objects)}. Превью сохранено в {preview_path}")

    for idx, obj in enumerate(objects, start=1):
        obj.save(OUT_DIR / f"obj_{idx:02d}.png")

    # Тестовый набор: берём первые найденные элементы с разными высотами и копиями
    # Если элементов меньше — подстраиваемся под то, что нашлось
    items: list[CakeItem] = []
    if len(objects) >= 1:
        items.append(scale_cutout(objects[0], 7.0, sticker=True))
    if len(objects) >= 2:
        items.append(scale_cutout(objects[1], 12.0, sticker=True))
    if len(objects) >= 3:
        for _ in range(3):
            items.append(scale_cutout(objects[2], 4.0, sticker=True))

    if not items:
        print("Объекты не найдены — проверь порог или входную картинку.")
        return

    for gap in (1.5, 1.0):
        sheets = pack_a4_sheets(items, gap_cm=gap, edge_gap_cm=0.5, allow_rotation=False)
        for s_idx, sheet in enumerate(sheets, start=1):
            pdf_out = OUT_DIR / f"a4_gap{gap}_sheet{s_idx}.pdf"
            png_out = OUT_DIR / f"a4_gap{gap}_sheet{s_idx}.png"
            sheet.save(pdf_out, format="PDF", resolution=DPI)
            sheet.save(png_out, format="PNG", dpi=(DPI, DPI))
            print(f"Сохранено: {pdf_out} и {png_out}")


if __name__ == "__main__":
    main()