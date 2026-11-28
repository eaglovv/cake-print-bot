import asyncio
import io
import re
from typing import Any, Dict, List, Tuple
import os
import image_search


from image_search import last_debug_error, search_hd_candidates, suggest_search_query
from aiogram import Bot, Dispatcher, F, types
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.client.telegram import TelegramAPIServer
from aiogram.filters import Command
from aiogram.types import (
    BufferedInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputMediaPhoto,
    KeyboardButton,
    ReplyKeyboardMarkup,
)
from PIL import Image, ImageOps

from config import API_BASE_URL, BOT_TOKEN
from image_processor import CakeItem, add_white_contour, cm_to_px, process_image
from image_search import HdCandidate, search_hd_candidates, suggest_search_query
from packer import DPI, pack_a4_sheets
from splitter import split_sheet_objects

SIZE_PATTERN = re.compile(
    r"^\s*(\d+(?:[.,]\d+)?)\s*(?:см|cm)?(?:\s*(?:x|х|\*|шт)\s*(\d+))?\s*$",
    re.IGNORECASE,
)

SPLIT_RULE_PATTERN = re.compile(
    r"^\s*([\d,\s]+)\s*[:=-]\s*(\d+(?:[.,]\d+)?)\s*(?:см|cm)?(?:\s*(?:x|х|\*|шт)\s*(\d+))?\s*$",
    re.IGNORECASE,
)

user_sessions: Dict[int, Dict[str, Any]] = {}


def _new_session() -> Dict[str, Any]:
    return {
        "items": [],
        "pending_img": None,
        "pending_size": None,
        "split_objects": [],
        "pending_split_selection": None,
        "pending_hd_target": None,
        "hd_candidates": [],
    }


def get_session(uid: int) -> Dict[str, Any]:
    if uid not in user_sessions:
        user_sessions[uid] = _new_session()
    return user_sessions[uid]


def parse_size_and_count(text: str) -> Tuple[float, int] | None:
    match = SIZE_PATTERN.match(text.strip())
    if not match:
        return None
    height_cm = float(match.group(1).replace(",", "."))
    count = int(match.group(2)) if match.group(2) else 1
    if not (0.5 <= height_cm <= 28.5):
        return None
    if not (1 <= count <= 30):
        return None
    return height_cm, count


def parse_split_rules(text: str, total_objects: int) -> Tuple[List[Tuple[int, float, int]], str | None]:
    parsed_rules: List[Tuple[int, float, int]] = []
    raw_lines = [line.strip() for line in re.split(r"[\n;]+", text) if line.strip()]
    if not raw_lines:
        return [], "Напиши номер элемента и высоту в см, например: `2: 7` или `8: 4 x3`."

    for line in raw_lines:
        match = SPLIT_RULE_PATTERN.match(line)
        if not match:
            return [], f"Не понял строку `{line}`. Пример: `2: 7` или `1, 7: 12` или `8: 4 x3`."

        nums_part, h_str, cnt_str = match.group(1), match.group(2), match.group(3)
        height_cm = float(h_str.replace(",", "."))
        count = int(cnt_str) if cnt_str else 1

        if not (0.5 <= height_cm <= 28.5):
            return [], f"Высота `{height_cm}` должна быть от `0.5` до `28.5` см."
        if not (1 <= count <= 30):
            return [], f"Количество `{count}` должно быть от `1` до `30`."

        obj_indices = []
        for token in nums_part.split(","):
            token = token.strip()
            if not token:
                continue
            obj_num = int(token)
            if not (1 <= obj_num <= total_objects):
                return [], f"Нет элемента с номером `{obj_num}` (всего найдено: {total_objects})."
            obj_indices.append(obj_num)

        if not obj_indices:
            return [], f"Не указан номер элемента в строке `{line}`."

        for obj_num in obj_indices:
            parsed_rules.append((obj_num, height_cm, count))

    return parsed_rules, None


def _scale_cutout_to_height(cutout_rgba: Image.Image, height_cm: float, mode: str) -> CakeItem:
    img = cutout_rgba.copy().convert("RGBA")
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)

    if mode == "sticker":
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
        mode=mode,
    )


def main_keyboard() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        keyboard=[
            [
                KeyboardButton(text="🖨 Собрать А4 (зазор 1.5 см)"),
                KeyboardButton(text="📐 Собрать А4 (зазор 1.0 см)"),
            ],
            [
                KeyboardButton(text="📋 Список элементов"),
                KeyboardButton(text="🗑 Очистить лист"),
            ],
        ],
        resize_keyboard=True,
    )


def sheet_action_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="🔪 Нарезать на элементы", callback_data="sheet_split")],
            [InlineKeyboardButton(text="🖼 Добавить целиком", callback_data="sheet_whole")],
        ]
    )


def mode_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="✂️ Вырезать фон + белая обводка", callback_data="mode_sticker")],
            [InlineKeyboardButton(text="✨ Просто вырезать фон", callback_data="mode_cut")],
            [InlineKeyboardButton(text="⬜ Оставить фон (как фото)", callback_data="mode_keep")],
        ]
    )


def split_cutout_mode_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="✂️ Добавить белую обводку", callback_data="splitmode_sticker")],
            [InlineKeyboardButton(text="✨ Оставить без обводки", callback_data="splitmode_cut")],
        ]
    )


def hd_offer_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="✨ Подобрать / обновить через Gemini", callback_data="hd_find")],
            [InlineKeyboardButton(text="✅ Оставить как есть", callback_data="hd_skip")],
        ]
    )


def hd_pick_keyboard(count: int) -> InlineKeyboardMarkup:
    buttons = [
        InlineKeyboardButton(text=str(i), callback_data=f"hdpick_{i - 1}")
        for i in range(1, count + 1)
    ]
    return InlineKeyboardMarkup(
        inline_keyboard=[
            buttons,
            [InlineKeyboardButton(text="❌ Отмена", callback_data="hd_skip")],
        ]
    )


def create_bot_and_dispatcher() -> Tuple[Bot, Dispatcher]:
    if API_BASE_URL:
        session = AiohttpSession(api=TelegramAPIServer.from_base(API_BASE_URL))
        bot = Bot(token=BOT_TOKEN, session=session)
    else:
        bot = Bot(token=BOT_TOKEN)

    dp = Dispatcher()
    dp.message.register(cmd_start, Command("start"))
    dp.message.register(clear_sheet, F.text == "🗑 Очистить лист")
    dp.message.register(list_items, F.text == "📋 Список элементов")
    dp.message.register(build_a4_15, F.text == "🖨 Собрать А4 (зазор 1.5 см)")
    dp.message.register(build_a4_10, F.text == "📐 Собрать А4 (зазор 1.0 см)")
    dp.message.register(handle_image, F.document | F.photo)
    dp.message.register(handle_size_text, F.text)

    dp.callback_query.register(on_sheet_split_click, F.data == "sheet_split")
    dp.callback_query.register(on_sheet_whole_click, F.data == "sheet_whole")
    dp.callback_query.register(process_mode_callback, F.data.startswith("mode_"))
    dp.callback_query.register(on_split_mode_callback, F.data.startswith("splitmode_"))
    dp.callback_query.register(on_hd_find_click, F.data == "hd_find")
    dp.callback_query.register(on_hd_skip_click, F.data == "hd_skip")
    dp.callback_query.register(on_hd_pick_callback, F.data.startswith("hdpick_"))
    return bot, dp


async def cmd_start(message: types.Message):
    user_sessions[message.from_user.id] = _new_session()
    await message.answer(
        "Привет! Собираю листы А4 в высоком качестве (**300 DPI**) для печати на съедобной бумаге.\n\n"
        "**Как пользоваться:**\n"
        "1. Кинь картинку **файлом** (так качество без сжатия).\n"
        "2. Если это сборный лист — жми **«🔪 Нарезать на элементы»**.\n"
        "3. Напиши номера, высоту в см и при необходимости количество (`2: 7`, `1, 7: 12`, `8: 4 x3`).\n"
        "4. Когда всё добавишь — жми сборку А4 с зазором **1.5 см** или **1.0 см**.",
        reply_markup=main_keyboard(),
        parse_mode="Markdown",
    )


async def clear_sheet(message: types.Message):
    user_sessions[message.from_user.id] = _new_session()
    await message.answer("Лист очищен. Можно загружать элементы для нового торта.", reply_markup=main_keyboard())


async def list_items(message: types.Message):
    session = get_session(message.from_user.id)
    items: list[CakeItem] = session["items"]
    if not items:
        await message.answer("На листе пока нет элементов.")
        return

    lines = []
    for idx, item in enumerate(items, start=1):
        w_cm = item.image.size[0] / DPI * 2.54
        warn = " ⚠️ (исходник мелковат)" if item.low_quality else ""
        lines.append(f"{idx}. **{item.height_cm:.1f} см** (ширина ~{w_cm:.1f} см){warn}")

    await message.answer("Элементы на листе:\n" + "\n".join(lines), parse_mode="Markdown")


async def handle_image(message: types.Message, bot: Bot):
    session = get_session(message.from_user.id)
    note = ""

    if message.document:
        mime = message.document.mime_type or ""
        if not mime.startswith("image/"):
            await message.answer("Пришли именно изображение (`PNG`, `JPG`, `WEBP`).", parse_mode="Markdown")
            return
        file_id = message.document.file_id
    else:
        file_id = message.photo[-1].file_id
        note = "💡 *Совет: отправляй картинку как «Файл», чтобы Telegram не сжимал детали.*\n\n"

    tg_file = await bot.get_file(file_id)
    buf = io.BytesIO()
    await bot.download_file(tg_file.file_path, buf)

    session["pending_img"] = buf.getvalue()
    session["pending_size"] = None
    session["split_objects"] = []
    session["pending_split_selection"] = None
    session["pending_hd_target"] = None
    session["hd_candidates"] = []

    if message.caption:
        parsed = parse_size_and_count(message.caption)
        if parsed:
            height_cm, count = parsed
            session["pending_size"] = (height_cm, count)
            count_text = f" × {count} шт." if count > 1 else ""
            await message.answer(
                f"{note}Высота: **{height_cm} см**{count_text}. Выбери режим обработки:",
                reply_markup=mode_keyboard(),
                parse_mode="Markdown",
            )
            return

    await message.answer(
        f"{note}Картинку получил! Что с ней сделать?",
        reply_markup=sheet_action_keyboard(),
        parse_mode="Markdown",
    )


async def on_sheet_split_click(callback: types.CallbackQuery):
    session = get_session(callback.from_user.id)
    raw_bytes = session.get("pending_img")
    if not raw_bytes:
        await callback.answer("Картинка не найдена, отправь её заново.", show_alert=True)
        return

    await callback.message.edit_text("🔪 Нарезаю лист на отдельные элементы...")
    objects, preview_img = await asyncio.to_thread(split_sheet_objects, raw_bytes)

    if not objects:
        await callback.message.edit_text("Не удалось найти отдельные элементы — попробуй добавить картинку целиком.")
        return

    session["split_objects"] = objects
    session["pending_split_selection"] = None

    prev_buf = io.BytesIO()
    preview_img.save(prev_buf, format="PNG")
    prev_buf.seek(0)

    await callback.message.answer_photo(
        BufferedInputFile(prev_buf.read(), filename="split_preview.png"),
        caption=(
            f"Нашёл элементов: **{len(objects)}**.\n"
            "Напиши, какие номера брать, высоту в см и количество (`x3`):\n"
            "• `2: 7`\n"
            "• `1, 7: 12`\n"
            "• `8: 4 x3`"
        ),
        parse_mode="Markdown",
    )


async def on_sheet_whole_click(callback: types.CallbackQuery):
    session = get_session(callback.from_user.id)
    if not session.get("pending_img"):
        await callback.answer("Картинка устарела, отправь её заново.", show_alert=True)
        return
    await callback.message.edit_text(
        "Хорошо, берём картинку целиком. Напиши **высоту в см** (например `12` или `4.5 x5`):",
        parse_mode="Markdown",
    )


async def handle_size_text(message: types.Message):
    session = get_session(message.from_user.id)

    split_objects: List[Image.Image] = session.get("split_objects") or []
    if split_objects:
        rules, err = parse_split_rules(message.text, len(split_objects))
        if err:
            await message.answer(err, parse_mode="Markdown")
            return
        session["pending_split_selection"] = rules
        summary = ", ".join(
            [f"#{num} -> {h} см" + (f" ×{cnt}" if cnt > 1 else "") for num, h, cnt in rules]
        )
        await message.answer(
            f"Принял: **{summary}**.\nНужна белая обводка вокруг вырезанных элементов?",
            reply_markup=split_cutout_mode_keyboard(),
            parse_mode="Markdown",
        )
        return

    if not session.get("pending_img"):
        await message.answer("Сначала отправь картинку, а затем укажи высоту в см.")
        return

    parsed = parse_size_and_count(message.text)
    if not parsed:
        await message.answer(
            "Укажи высоту в см от `0.5` до `28.5` (можно с количеством, например `4 x5`).",
            parse_mode="Markdown",
        )
        return

    height_cm, count = parsed
    session["pending_size"] = (height_cm, count)
    count_text = f" × {count} шт." if count > 1 else ""
    await message.answer(
        f"Высота: **{height_cm} см**{count_text}. Как обработать картинку?",
        reply_markup=mode_keyboard(),
        parse_mode="Markdown",
    )


async def process_mode_callback(callback: types.CallbackQuery):
    session = get_session(callback.from_user.id)
    raw_bytes = session.get("pending_img")
    pending_size = session.get("pending_size")

    if not raw_bytes or not pending_size:
        await callback.answer("Данные устарели, отправь картинку заново.", show_alert=True)
        return

    mode = callback.data.split("_", 1)[1]
    height_cm, count = pending_size

    await callback.message.edit_text("⏳ Обрабатываю изображение в 300 DPI...")

    base_item = await asyncio.to_thread(process_image, raw_bytes, height_cm, mode)
    for _ in range(count):
        session["items"].append(base_item)

    session["pending_img"] = None
    session["pending_size"] = None

    quality_note = (
        "\n⚠️ *Исходник маловат для такого размера — при печати может быть слегка мыльно.*"
        if base_item.low_quality
        else "\n✅ *Разрешение исходника подходит для чёткой печати.*"
    )
    count_info = f" ({count} шт.)" if count > 1 else ""

    await callback.message.edit_text(
        f"Добавил **{height_cm} см**{count_info}. Всего на листе: **{len(session['items'])}** эл.{quality_note}\n\n"
        f"Загружай следующий элемент или нажимай сборку А4.",
        parse_mode="Markdown",
    )


async def on_split_mode_callback(callback: types.CallbackQuery):
    session = get_session(callback.from_user.id)
    split_objects: List[Image.Image] = session.get("split_objects") or []
    rules = session.get("pending_split_selection")

    if not split_objects or not rules:
        await callback.answer("Данные нарезки устарели, отправь лист заново.", show_alert=True)
        return

    mode = callback.data.split("_", 1)[1]
    await callback.message.edit_text("⏳ Масштабирую выбранные элементы в 300 DPI...")

    added_items: List[CakeItem] = []
    first_weak_target: Dict[str, Any] | None = None

    for obj_num, height_cm, count in rules:
        cutout = split_objects[obj_num - 1]
        scaled_item = await asyncio.to_thread(_scale_cutout_to_height, cutout, height_cm, mode)
        start_idx = len(session["items"]) + len(added_items)
        for _ in range(count):
            added_items.append(scaled_item)

        if scaled_item.low_quality and first_weak_target is None:
            first_weak_target = {
                "obj_num": obj_num,
                "cutout": cutout,
                "height_cm": height_cm,
                "count": count,
                "mode": mode,
                "start_idx": start_idx,
            }

    session["items"].extend(added_items)
    session["split_objects"] = []
    session["pending_split_selection"] = None
    session["pending_img"] = None
    session["pending_size"] = None

    low_cnt = sum(1 for it in added_items if it.low_quality)
    warn_text = (
        f"\n⚠️ У **{low_cnt}** эл. исходник маловат для заданной высоты."
        if low_cnt
        else ""
    )

    if first_weak_target is not None:
        session["pending_hd_target"] = first_weak_target
        await callback.message.edit_text(
            f"Добавил на лист **{len(added_items)}** эл. (всего на листе: **{len(session['items'])}**).{warn_text}\n\n"
            f"Элемент **#{first_weak_target['obj_num']}** ({first_weak_target['height_cm']} см) мелковат для печати. "
            "Подобрать вариант получше через Gemini?",
            reply_markup=hd_offer_keyboard(),
            parse_mode="Markdown",
        )
        return

    await callback.message.edit_text(
        f"Добавил на лист **{len(added_items)}** эл. (всего на листе: **{len(session['items'])}**).\n\n"
        "Можешь закинуть ещё картинки или нажимать сборку А4 с зазором **1.5 см** / **1.0 см**.",
        parse_mode="Markdown",
    )


async def on_hd_find_click(callback: types.CallbackQuery):
    session = get_session(callback.from_user.id)
    target = session.get("pending_hd_target")
    if not target:
        await callback.answer("Нет элемента для подбора.", show_alert=True)
        return

    await callback.message.edit_text("✨ Анализирую элемент через Gemini и подбираю варианты...")

    cutout: Image.Image = target["cutout"]
    height_cm: float = target["height_cm"]
    min_px = max(600, cm_to_px(height_cm))

    query = await asyncio.to_thread(suggest_search_query, cutout)
    candidates: List[HdCandidate] = await asyncio.to_thread(
        search_hd_candidates,
        query,
        cutout,
        min_px,
        4,
    )

    if not candidates:
        session["pending_hd_target"] = None
        await callback.message.edit_text(
            f"Запрос Gemini: `{query}`.\n"
            f"Пока не удалось получить готовые варианты ({image_search.last_debug_error}). Оставляю текущий элемент на листе."
            "Оставляю текущий элемент на листе.",
            parse_mode="Markdown",
        )
        return

    session["hd_candidates"] = candidates

    media = []
    desc_lines = [f"Запрос Gemini: `{query}`\nВарианты для **#{target['obj_num']}** ({height_cm} см):"]
    for idx, cand in enumerate(candidates, start=1):
        desc_lines.append(f"• Вариант **{idx}** ({cand.width}×{cand.height} px)")
        media.append(
            InputMediaPhoto(
                media=BufferedInputFile(cand.image_bytes, filename=f"option_{idx}.png"),
                caption=f"Вариант {idx} ({cand.width}×{cand.height} px)" if idx == 1 else None,
            )
        )

    await callback.message.answer_media_group(media=media)
    await callback.message.answer(
        "\n".join(desc_lines) + "\n\nВыбери номер варианта для подмены:",
        reply_markup=hd_pick_keyboard(len(candidates)),
        parse_mode="Markdown",
    )


async def on_hd_skip_click(callback: types.CallbackQuery):
    session = get_session(callback.from_user.id)
    session["pending_hd_target"] = None
    session["hd_candidates"] = []
    await callback.message.edit_text("Хорошо, оставляю элемент как есть. Можно продолжать сборку листа А4.")


async def on_hd_pick_callback(callback: types.CallbackQuery):
    session = get_session(callback.from_user.id)
    target = session.get("pending_hd_target")
    candidates: List[HdCandidate] = session.get("hd_candidates") or []

    try:
        idx = int(callback.data.split("_", 1)[1])
    except (ValueError, IndexError):
        await callback.answer("Некорректный выбор.", show_alert=True)
        return

    if not target or not (0 <= idx < len(candidates)):
        await callback.answer("Варианты устарели, попробуй ещё раз.", show_alert=True)
        return

    chosen = candidates[idx]
    height_cm: float = target["height_cm"]
    count: int = target["count"]
    mode: str = target["mode"]
    start_idx: int = target["start_idx"]

    await callback.message.edit_text(f"⏳ Обрабатываю вариант #{idx + 1} в 300 DPI и обновляю лист...")

    new_item = await asyncio.to_thread(process_image, chosen.image_bytes, height_cm, mode)
    items: List[CakeItem] = session["items"]
    for offset in range(count):
        pos = start_idx + offset
        if 0 <= pos < len(items):
            items[pos] = new_item

    session["pending_hd_target"] = None
    session["hd_candidates"] = []

    q_note = (
        "⚠️ Этот вариант тоже мелковат для заданной высоты."
        if new_item.low_quality
        else "✅ Отличное разрешение для печати в 300 DPI."
    )
    await callback.message.edit_text(
        f"Заменил **#{target['obj_num']}** ({height_cm} см × {count} шт.) на вариант **#{idx + 1}**.\n{q_note}",
    )


async def _generate_and_send_sheets(message: types.Message, gap_cm: float):
    session = get_session(message.from_user.id)
    items: list[CakeItem] = session["items"]
    if not items:
        await message.answer("Лист пуст — сначала добавь хотя бы одну картинку.")
        return

    status_msg = await message.answer(f"⚙️ Собираю плотный А4 (300 DPI, зазор {gap_cm} см)...")

    try:
        sheets = await asyncio.to_thread(
            pack_a4_sheets,
            items,
            gap_cm=gap_cm,
            edge_gap_cm=0.5,
            allow_rotation=False,
        )
    except ValueError as exc:
        await status_msg.edit_text(f"❌ {exc}")
        return

    for idx, sheet in enumerate(sheets, start=1):
        pdf_buf = io.BytesIO()
        sheet.save(pdf_buf, format="PDF", resolution=DPI)
        pdf_buf.seek(0)
        await message.answer_document(
            BufferedInputFile(pdf_buf.read(), filename=f"cake_a4_gap{gap_cm}_sheet{idx}.pdf"),
            caption=f"📄 Лист №{idx} (PDF, 300 DPI, зазор {gap_cm} см) — удобно для печати 1:1.",
        )

        png_buf = io.BytesIO()
        sheet.save(png_buf, format="PNG", dpi=(DPI, DPI))
        png_buf.seek(0)
        await message.answer_document(
            BufferedInputFile(png_buf.read(), filename=f"cake_a4_gap{gap_cm}_sheet{idx}.png"),
            caption=f"🖼 Лист №{idx} (PNG, 300 DPI, зазор {gap_cm} см).",
        )

    await status_msg.delete()


async def build_a4_15(message: types.Message):
    await _generate_and_send_sheets(message, gap_cm=1.5)


async def build_a4_10(message: types.Message):
    await _generate_and_send_sheets(message, gap_cm=1.0)


async def _start_health_server() -> None:
    from aiohttp import web

    app = web.Application()
    app.router.add_get("/", lambda request: web.Response(text="OK"))
    runner = web.AppRunner(app)
    await runner.setup()
    port = int(os.getenv("PORT", "10000"))
    await web.TCPSite(runner, "0.0.0.0", port).start()


async def main():
    await _start_health_server()
    bot, dp = create_bot_and_dispatcher()
    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())


if __name__ == "__main__":
    asyncio.run(main())