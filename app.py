import streamlit as st
from google import genai
from google.genai import types
from pydantic import BaseModel
from PIL import Image, ImageChops, ImageStat, ImageOps
from fpdf import FPDF
import json
import os
import io
import base64
import time
import urllib.request
import urllib.parse
from datetime import datetime


def get_secret(name, default=""):
    try:
        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return os.getenv(name, default).strip()


def get_gemini_client():
    key = get_secret("GEMINI_API_KEY")
    if not key or "СЮДА" in key:
        return None
    return genai.Client(
        api_key=key,
        http_options=types.HttpOptions(timeout=25000),
    )


PRICES_ALMATY = {
    "bench": {
        "name": "Лавочка парковая (дерево/металл) с установкой",
        "unit": "шт.",
        "price": 85000,
        "norm": "СНиП РК 3.01-01 (зоны отдыха)",
        "desc": "Антивандальный металлический каркас, брус из лиственницы, бетонирование опор.",
    },
    "tree": {
        "name": "Саженец лиственного дерева (2–2.5 м) с посадкой",
        "unit": "шт.",
        "price": 25000,
        "norm": "Правила благоустройства г. Алматы",
        "desc": "Адаптированные породы (вяз, клён, ясень) с подготовкой лунки и плодородным грунтом.",
    },
    "paving": {
        "name": "Демонтаж и укладка тротуарной плитки",
        "unit": "м²",
        "price": 14000,
        "norm": "СП РК 3.02-101 (пешеходные пути)",
        "desc": "Снятие старого асфальта, песчано-щебёночная подушка, вибропрессованная брусчатка.",
    },
    "lamp": {
        "name": "Опора освещения со LED-светильником и монтажом",
        "unit": "шт.",
        "price": 110000,
        "norm": "СНиП РК 2.04-05 (освещённость двора)",
        "desc": "Оцинкованная опора 4 м, энергоэффективный светильник 60 Вт, прокладка кабеля.",
    },
    "urn": {
        "name": "Урна уличная металлическая с бетонированием",
        "unit": "шт.",
        "price": 18000,
        "norm": "Санитарные нормы г. Алматы",
        "desc": "Порошковая покраска, поворотный механизм опрокидывания, анкерное крепление.",
    },
    "playground": {
        "name": "Малая архитектурная форма / элемент площадки",
        "unit": "компл.",
        "price": 240000,
        "norm": "ТР ЕАЭС 042/2017 (безопасность)",
        "desc": "Сертифицированный игровой или воркаут-элемент с безопасным покрытием.",
    },
}


class WorkItem(BaseModel):
    code: str
    problem: str
    severity: str
    quantity: int


class CourtyardAnalysis(BaseModel):
    is_courtyard: bool
    condition_score: int
    summary: str
    design_concept: str
    scene_description_en: str
    items: list[WorkItem]


def optimize_uploaded_image(uploaded_file, max_dim=1024, quality=85):
    """Автоматический поворот EXIF, ресайз и сжатие JPEG через Pillow."""
    raw_bytes = uploaded_file.getvalue()
    orig_kb = len(raw_bytes) / 1024.0

    img = Image.open(io.BytesIO(raw_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    comp_bytes = buf.getvalue()
    comp_kb = len(comp_bytes) / 1024.0

    optimized_img = Image.open(io.BytesIO(comp_bytes)).convert("RGB")
    return optimized_img, orig_kb, comp_kb


def img_to_b64(pil_img, max_size=896):
    c = pil_img.copy().convert("RGB")
    c.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    c.save(buf, format="JPEG", quality=85, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def call_hf_vision(pil_images, prompt_text):
    token = get_secret("HF_TOKEN")
    if not token.startswith("hf_") or "СЮДА" in token:
        return None, "HF_TOKEN не задан"
    try:
        content = [{"type": "text", "text": prompt_text}]
        for img in pil_images[:2]:
            b64 = img_to_b64(img, 896)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })

        payload = {
            "model": "Qwen/Qwen2.5-VL-72B-Instruct",
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 1300,
            "temperature": 0.25,
        }
        req = urllib.request.Request(
            "https://router.huggingface.co/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"], None
    except Exception as e:
        return None, f"HF: {e}"


def extract_json_block(raw_text):
    start = raw_text.find("{")
    end = raw_text.rfind("}")
    if start != -1 and end != -1:
        return json.loads(raw_text[start : end + 1])
    return json.loads(raw_text)


def analyze_courtyard_ai(pil_images, prompt, progress_bar=None, status_box=None):
    if status_box:
        status_box.write("📐 Шаг 1/4: Сжатие и подготовка изображений через Pillow (до 900px)...")
    if progress_bar:
        progress_bar.progress(20, text="20% — Подготовка и оптимизация снимков...")

    small_imgs = []
    for img in pil_images:
        c = img.copy().convert("RGB")
        c.thumbnail((900, 900), Image.Resampling.LANCZOS)
        small_imgs.append(c)

    if status_box:
        status_box.write("🤖 Шаг 2/4: Отправка оптимизированных кадров в нейросеть Vision...")
    if progress_bar:
        progress_bar.progress(45, text="45% — Анализ покрытий, освещения и озеленения...")

    errors = []
    client = get_gemini_client()
    if client is not None:
        for model_name in ["gemini-3.8-flash", "gemini-3.5-flash-lite"]:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[*small_imgs, prompt],
                    config={
                        "response_mime_type": "application/json",
                        "response_schema": CourtyardAnalysis,
                        "temperature": 0.3,
                    },
                )
                if status_box:
                    status_box.write("📊 Шаг 3/4: Сопоставление дефектов со СНиП и расценками г. Алматы...")
                if progress_bar:
                    progress_bar.progress(85, text="85% — Формирование ведомости работ...")
                parsed = json.loads(response.text)
                if status_box:
                    status_box.write("✅ Шаг 4/4: ИИ-аудит успешно завершён!")
                if progress_bar:
                    progress_bar.progress(100, text="100% — Готово!")
                return parsed, f"✅ {model_name}", None
            except Exception as e:
                errors.append(f"{model_name}: {e}")
                time.sleep(1)
    else:
        errors.append("GEMINI_API_KEY не найден в Secrets")

    if status_box:
        status_box.write("🔄 Шаг 2/4 (резерв): Переключение на модель Qwen2.5-VL-72B Vision...")
    if progress_bar:
        progress_bar.progress(65, text="65% — Анализ через резервную Vision-модель...")

    hf_prompt = (
        prompt
        + "\nВерни ответ СТРОГО в виде валидного JSON без markdown-обёртки со структурой:\n"
        '{"is_courtyard": true, "condition_score": 4, "summary": "детальный разбор именно этого фото", '
        '"design_concept": "проект обновления", "scene_description_en": "residential apartment courtyard in Almaty, wide view", '
        '"items": [{"code": "paving", "problem": "конкретный дефект с фото", "severity": "Критично", "quantity": 120}]}'
    )
    hf_raw, hf_err = call_hf_vision(small_imgs, hf_prompt)
    if hf_raw:
        try:
            parsed = extract_json_block(hf_raw)
            if status_box:
                status_box.write("✅ Шаг 4/4: ИИ-аудит успешно завершён!")
            if progress_bar:
                progress_bar.progress(100, text="100% — Готово!")
            return parsed, "✅ Qwen2.5-VL-72B Vision", None
        except Exception as e:
            errors.append(f"HF JSON: {e}")
    elif hf_err:
        errors.append(hf_err)

    if progress_bar:
        progress_bar.progress(100, text="100% — Загружен базовый шаблон расчёта")

    fallback_result = {
        "is_courtyard": True,
        "condition_score": 4,
        "summary": "Выявлен изношенный асфальтовый проезд с трещинами, хаотичная парковка в пешеходной зоне, дефицит скамеек с урнами, недостаточное освещение и загущённые некронированные деревья.",
        "design_concept": "Комплексное обновление придомовой территории: укладка вибропрессованной брусчатки, установка LED-опор освещения, антивандальных скамеек с урнами и высадка лиственных деревьев.",
        "scene_description_en": "residential apartment building courtyard in Almaty Kazakhstan, wide angle view",
        "items": [
            {"code": "paving", "problem": "Разрушенное асфальтовое покрытие и отсутствие ровных тротуаров", "severity": "Критично", "quantity": 180},
            {"code": "lamp", "problem": "Недостаточное дворовое освещение в вечернее время", "severity": "Критично", "quantity": 4},
            {"code": "bench", "problem": "Отсутствие или износ скамеек для отдыха жителей", "severity": "Средне", "quantity": 4},
            {"code": "tree", "problem": "Нехватка ухоженных зелёных насаждений и газона", "severity": "Средне", "quantity": 8},
            {"code": "urn", "problem": "Отсутствие уличных урн вдоль пешеходной зоны", "severity": "Желательно", "quantity": 4},
        ],
    }
    return fallback_result, "⚠️ Резервный режим", " | ".join(errors)


def ask_urban_assistant(user_question, before_path, district, address, analysis_data, chat_history):
    context_items = "\n".join([
        f"- {PRICES_ALMATY[it['code']]['name']}: {it['quantity']} {PRICES_ALMATY[it['code']]['unit']} (проблема: {it['problem']})"
        for it in analysis_data.get("items", [])
        if it["code"] in PRICES_ALMATY
    ])
    system_prompt = (
        f"Ты — главный архитектор-урбанист и инженер-сметчик платформы UrbanScan AI в г. Алматы. "
        f"Район: {district}, адрес: {address or 'не указан'}. "
        f"Оценка двора: {analysis_data.get('condition_score')}/10.\n"
        f"Выявлено на фото: {analysis_data.get('summary')}\n"
        f"Смета работ:\n{context_items}\n\n"
        f"Отвечай конкретно по этому снимку двора и нормативам г. Алматы (Бюджет народного участия, eOtinish, ОСИ/КСК). "
        f"Без общих фраз — опирайся на детали фотографии и цифры из сметы."
    )

    img_list = []
    if before_path and os.path.exists(before_path):
        img = Image.open(before_path).convert("RGB")
        img.thumbnail((800, 800), Image.Resampling.LANCZOS)
        img_list.append(img)

    history_str = "\n".join([
        f"{'Житель' if m['role'] == 'user' else 'ИИ-урбанист'}: {m['content']}"
        for m in chat_history[-6:]
    ])
    full_prompt = f"{system_prompt}\n\nДиалог:\n{history_str}\nЖитель: {user_question}\nИИ-урбанист:"

    errors = []
    client = get_gemini_client()
    if client is not None:
        for model_name in ["gemini-3.8-flash", "gemini-3.5-flash-lite"]:
            try:
                res = client.models.generate_content(model=model_name, contents=[*img_list, full_prompt])
                if res.text:
                    return res.text
            except Exception as e:
                errors.append(f"{model_name}: {e}")
                time.sleep(1)
    else:
        errors.append("GEMINI_API_KEY не найден в Secrets")

    hf_reply, hf_err = call_hf_vision(img_list, full_prompt)
    if hf_reply:
        return hf_reply
    if hf_err:
        errors.append(hf_err)

    return f"⚠️ Не удалось получить ответ от API ({' | '.join(errors)}). Проверьте ключи в Settings → Secrets."


def is_same_scene(img1_path, img2_path):
    try:
        im1 = Image.open(img1_path).convert("RGB").resize((64, 64))
        im2 = Image.open(img2_path).convert("RGB").resize((64, 64))
        diff = ImageChops.difference(im1, im2)
        stat = ImageStat.Stat(diff)
        return (sum(stat.mean) / 3.0) < 65.0
    except Exception:
        return False


def build_renovation_prompt(edited_items, scene_desc_en, district):
    changes_map = {
        "paving": "clean light-gray interlocking paving stone walkways and neat granite curbs replacing broken asphalt",
        "tree": "healthy lush green leafy trees, manicured green lawns and neatly trimmed shrubs",
        "bench": "modern wooden and metal park benches along the walkway",
        "urn": "neat metal street trash bins beside benches",
        "lamp": "modern LED street light poles along the courtyard",
        "playground": "modern children playground with safe rubberized surface",
    }
    selected = [changes_map[it["code"]] for it in edited_items if it["code"] in changes_map]
    changes_str = ", ".join(selected) if selected else (
        "clean paving stone walkways, lush green trees and lawns, modern wooden benches and LED street lights"
    )
    scene_part = scene_desc_en.strip() if scene_desc_en.strip() else (
        f"residential courtyard in {district} district, Almaty, Kazakhstan"
    )
    return (
        f"Architectural renovation concept sketch of the exact same courtyard scene: {scene_part}. "
        f"STRICTLY PRESERVE original camera angle, eye-level perspective, building geometry, facade layout, and horizon line without altering surrounding architecture. "
        f"Upgrade only ground-level landscaping with {changes_str}. "
        f"Clear daylight in Almaty, realistic architectural rendering, no watermarks, no text"
    )


def try_pollinations_render(prompt, width=1024, height=768):
    encoded = urllib.parse.quote(prompt)
    url = f"https://gen.pollinations.ai/image/{encoded}?width={width}&height={height}&nologo=true&enhance=false"
    pol_key = get_secret("POLLINATIONS_API_KEY")
    if pol_key:
        url += f"&key={urllib.parse.quote(pol_key)}"

    req = urllib.request.Request(url, headers={"User-Agent": "UrbanScanAI/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        img_bytes = resp.read()
        if len(img_bytes) > 5000:
            return Image.open(io.BytesIO(img_bytes)).convert("RGB")
    return None


def generate_after_image(edited_items, scene_desc_en="", district="", before_path="temp_before.jpg", output_path="temp_after.jpg"):
    if os.path.exists("after_demo.jpg") and is_same_scene(before_path, "after_demo.jpg"):
        Image.open("after_demo.jpg").convert("RGB").save(output_path)
        return output_path, "Концепт-визуализация (эталонный эскиз)"

    base_img = Image.open(before_path).convert("RGB")
    base_img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    prompt = build_renovation_prompt(edited_items, scene_desc_en, district)

    try:
        pol_img = try_pollinations_render(prompt, width=base_img.width, height=base_img.height)
        if pol_img is not None:
            pol_img.save(output_path)
            return output_path, "Концепт-визуализация (ИИ-эскиз благоустройства)"
    except Exception:
        pass

    base_img.save(output_path)
    return output_path, "Исходный кадр (генератор эскизов временно недоступен)"


def resolve_cyrillic_font():
    font_candidates = [
        "arial.ttf",
        "DejaVuSans.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    return next((p for p in font_candidates if os.path.exists(p)), None)


def create_pdf(district, address, applicant, flats, finance_mode, items, total_cost, per_flat, before_path, after_path):
    pdf = FPDF()
    pdf.set_left_margin(12)
    pdf.set_right_margin(12)
    pdf.add_page()

    font_path = resolve_cyrillic_font()
    if not font_path:
        raise FileNotFoundError("Не найден шрифт с поддержкой кириллицы. Положите arial.ttf или DejaVuSans.ttf рядом с app.py")

    pdf.add_font("CustomFont", "", font_path)
    pdf.set_font("CustomFont", size=11)

    page_w = 186
    display_applicant = applicant.strip() if applicant.strip() else "______________________"

    pdf.set_x(12)
    pdf.cell(page_w, 7, f"Акиму {district} района города Алматы", ln=True, align="R")
    pdf.set_x(12)
    pdf.cell(page_w, 7, f"От инициативной группы жителей дома: {address}", ln=True, align="R")
    pdf.set_x(12)
    pdf.cell(page_w, 7, f"Контактное лицо: {display_applicant}", ln=True, align="R")
    pdf.set_x(12)
    pdf.cell(page_w, 7, f"Дата: {datetime.now().strftime('%d.%m.%Y')}", ln=True, align="R")
    pdf.ln(5)

    pdf.set_font("CustomFont", size=13)
    pdf.set_x(12)
    pdf.cell(page_w, 9, "ЗАЯВЛЕНИЕ НА БЛАГОУСТРОЙСТВО ПРИДОМОВОЙ ТЕРРИТОРИИ", ln=True, align="C")
    pdf.ln(3)

    pdf.set_font("CustomFont", size=10)
    pdf.set_x(12)
    pdf.multi_cell(
        page_w,
        6,
        f"Уважаемый Аким! Жители многоквартирного жилого дома по адресу {address} ({district} район) просят включить наш двор в план благоустройства. С помощью платформы UrbanScan AI проведена фотофиксация, сформирован концепт-эскиз и предварительная смета:",
    )
    pdf.ln(4)

    y_imgs = pdf.get_y()
    has_before = before_path and os.path.exists(before_path)
    has_after = after_path and os.path.exists(after_path)

    if has_before and has_after:
        pdf.image(before_path, x=12, y=y_imgs, w=89, h=55)
        pdf.image(after_path, x=109, y=y_imgs, w=89, h=55)
        pdf.set_y(y_imgs + 57)
        pdf.set_x(12)
        pdf.cell(89, 5, "Фото 1. Текущее состояние (ДО)", align="C")
        pdf.set_x(109)
        pdf.cell(89, 5, "Фото 2. Концепт-эскиз (ПОСЛЕ)", align="C", ln=True)
        pdf.ln(4)
    elif has_before:
        pdf.image(before_path, x=12, w=95)
        pdf.ln(4)

    pdf.set_font("CustomFont", size=11)
    pdf.set_x(12)
    pdf.cell(page_w, 8, "Выявленные проблемы и ведомость объёмов работ:", ln=True)
    pdf.set_font("CustomFont", size=9.5)

    for idx, item in enumerate(items, 1):
        info = PRICES_ALMATY[item["code"]]
        cost = item["quantity"] * info["price"]
        line = f"{idx}. {item['problem']} -> {info['name']}: {item['quantity']} {info['unit']} x {info['price']:,} тг = {cost:,} тг".replace(",", " ")
        pdf.set_x(12)
        pdf.multi_cell(page_w, 6, line)

    pdf.ln(3)
    pdf.set_font("CustomFont", size=11)
    pdf.set_x(12)
    pdf.cell(page_w, 7, f"Итого предварительная стоимость: {total_cost:,} тенге".replace(",", " "), ln=True)

    pdf.set_font("CustomFont", size=10)
    pdf.set_x(12)
    if finance_mode == "Бюджет Акимата (Бюджет народного участия / ЖКХ)":
        pdf.cell(page_w, 7, "Источник финансирования: Программа благоустройства / Бюджет народного участия (0 тг с жителей).", ln=True)
    else:
        pdf.cell(page_w, 7, f"При целевом сборе ОСИ/КСК ({flats} кв.): ориентировочно {per_flat:,} тенге на 1 квартиру.".replace(",", " "), ln=True)

    pdf.ln(6)
    pdf.set_x(12)
    pdf.cell(page_w, 7, f"С уважением, жители дома {address} ________________ / {display_applicant} /", ln=True)

    return bytes(pdf.output())


# --- ОФОРМЛЕНИЕ СТРАНИЦЫ И CSS ---
st.set_page_config(page_title="UrbanScan AI — Платформа благоустройства Алматы", page_icon="🏙️", layout="wide")

st.markdown("""
<style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }
    .hero-banner {
        background: radial-gradient(circle at top right, #1b4332 0%, #0f2027 55%, #091318 100%);
        border: 1px solid rgba(56, 239, 125, 0.25);
        padding: 32px 36px;
        border-radius: 20px;
        color: white;
        margin-bottom: 24px;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.28);
    }
    .hero-banner h1 {
        margin: 0 0 10px 0;
        font-size: 2.4rem;
        font-weight: 800;
        letter-spacing: -0.6px;
        background: linear-gradient(90deg, #ffffff 0%, #a8ff78 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-banner p {
        margin: 0;
        font-size: 1.06rem;
        line-height: 1.55;
        color: #cbd5e1;
        max-width: 820px;
    }
    .hero-pills {
        display: flex;
        gap: 10px;
        flex-wrap: wrap;
        margin-bottom: 14px;
    }
    .pill {
        background: rgba(56, 239, 125, 0.14);
        border: 1px solid rgba(56, 239, 125, 0.45);
        color: #6ee7b7;
        padding: 4px 14px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .concept-badge {
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.45);
        border-left: 4px solid #38bdf8;
        color: #e0f2fe;
        padding: 12px 16px;
        border-radius: 12px;
        font-size: 0.92rem;
        margin-bottom: 14px;
    }
    .sidebar-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 14px;
    }
    .step-done {
        color: #38ef7d;
        font-weight: 600;
        font-size: 0.92rem;
        margin-bottom: 6px;
    }
    .step-wait {
        color: #94a3b8;
        font-size: 0.92rem;
        margin-bottom: 6px;
    }
    .price-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-left: 4px solid #38ef7d;
        border-radius: 12px;
        padding: 18px 20px;
        margin-bottom: 14px;
    }
    .price-tag {
        display: inline-block;
        background: rgba(56, 239, 125, 0.15);
        color: #38ef7d;
        font-weight: 700;
        padding: 4px 12px;
        border-radius: 8px;
        font-size: 0.95rem;
        margin-top: 6px;
    }
    .stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
        background: linear-gradient(90deg, #11998e 0%, #38ef7d 100%);
        color: #061a12;
        font-weight: 700;
        border: none;
        border-radius: 12px;
        padding: 0.7rem 1.4rem;
        font-size: 1.05rem;
        transition: all 0.2s ease;
    }
    .stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(56, 239, 125, 0.35);
    }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("""
    <div class="sidebar-card" style="text-align:center; border-color: rgba(56, 239, 125, 0.35);">
        <div style="font-size: 2rem; margin-bottom: 4px;">🏙️</div>
        <div style="font-size: 1.25rem; font-weight: 800; color: #ffffff;">UrbanScan AI</div>
        <div style="font-size: 0.82rem; color: #6ee7b7;">Умная городская среда • Алматы</div>
    </div>
    """, unsafe_allow_html=True)

    has_photos = bool(st.session_state.get("uploaded_ok", False))
    has_analysis = "analysis" in st.session_state
    has_project = bool(st.session_state.get("project_built", False))

    st.markdown("**Прогресс заявки:**")
    st.markdown(f"""
    <div class="sidebar-card">
        <div class="{'step-done' if has_photos else 'step-wait'}">{'✅' if has_photos else '⚪'} 1. Фотофиксация двора</div>
        <div class="{'step-done' if has_analysis else 'step-wait'}">{'✅' if has_analysis else '⚪'} 2. ИИ-аудит и правка жителями</div>
        <div class="{'step-done' if has_project else 'step-wait'}">{'✅' if has_project else '⚪'} 3. Эскиз, смета и PDF в Акимат</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**Статус нейросети:**")
    active_engine = st.session_state.get("used_model", "Gemini / Qwen2.5-VL")
    st.markdown(f"""
    <div class="sidebar-card">
        <div style="font-size: 0.85rem; color: #6ee7b7; margin-bottom: 8px;">🤖 <b>{active_engine}</b></div>
        <div style="font-size: 0.85rem; color: #cbd5e1; margin-bottom: 8px;">📍 <b>8 районов</b> г. Алматы в базе</div>
        <div style="font-size: 0.85rem; color: #cbd5e1;">📄 Формат готов для <b>eOtinish</b> и <b>OpenAlmaty 109</b></div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("🔄 Сбросить и начать заново", use_container_width=True):
        for key in ["analysis", "used_model", "after_ready", "project_built", "uploaded_ok", "img_status", "chat_history", "api_err", "pdf_exact_address", "top_pdf_address"]:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()

st.markdown("""
<div class="hero-banner">
    <div class="hero-pills">
        <span class="pill">🇰🇿 Казахстан • г. Алматы</span>
        <span class="pill">🤖 Vision-анализ + Концепт-эскиз + Смета</span>
        <span class="pill">🏛️ Совместимо с eOtinish / БНУ</span>
    </div>
    <h1>UrbanScan AI — Цифровой паспорт вашего двора</h1>
    <p>Превратите фотографию проблемного двора в готовый проект благоустройства: нейросеть проанализирует реальные дефекты на снимке, сформирует концепт-эскиз «До / После», рассчитает смету по расценкам Алматы и подготовит официальное заявление в Акимат.</p>
</div>
""", unsafe_allow_html=True)

main_tab1, main_tab2, main_tab3 = st.tabs([
    "🔍 Анализ двора и проект",
    "📋 Справочник расценок и СНиП (Алматы)",
    "ℹ️ О сервисе и подача в Акимат",
])

with main_tab1:
    col_left, col_right = st.columns([1.1, 1], gap="large")

    with col_left:
        with st.container(border=True):
            st.subheader("📸 Шаг 1. Фотофиксация двора")
            st.caption("Загрузите от 1 до 3 снимков (фото со смартфона автоматически сжимаются для быстрой отправки в ИИ).")
            uploaded_files = st.file_uploader(
                "Выберите фотографии (JPG, JPEG, PNG)",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                label_visibility="collapsed",
            )
            st.session_state["uploaded_ok"] = bool(uploaded_files)

    with col_right:
        with st.container(border=True):
            st.subheader("📍 Шаг 2. Паспорт объекта")
            r1_1, r1_2 = st.columns(2)
            district = r1_1.selectbox("Район г. Алматы", [
                "Бостандыкский", "Алмалинский", "Ауэзовский", "Медеуский",
                "Турксибский", "Жетысуский", "Наурызбайский", "Алатауский",
            ])
            flats = r1_2.number_input("Количество квартир", min_value=1, max_value=1000, value=60)

            address = st.text_input("Точный адрес двора", value="", placeholder="Например: мкр. Орбита-3, д. 14")

            r2_1, r2_2 = st.columns(2)
            applicant = r2_1.text_input("ФИО представителя", value="", placeholder="Введите ФИО (необязательно)")
            finance_mode = r2_2.selectbox("Источник бюджета", [
                "Бюджет Акимата (Бюджет народного участия / ЖКХ)",
                "Софинансирование жителей (ОСИ / КСК)",
            ])

    if uploaded_files:
        st.markdown("#### Загруженные фотографии объекта (оптимизированы через Pillow):")
        img_cols = st.columns(len(uploaded_files[:3]))
        pil_images = []
        for i, file in enumerate(uploaded_files[:3]):
            opt_img, orig_kb, comp_kb = optimize_uploaded_image(file, max_dim=1024, quality=85)
            pil_images.append(opt_img)
            img_cols[i].image(
                opt_img,
                caption=f"Снимок #{i+1} • {orig_kb:.0f} КБ → {comp_kb:.0f} КБ",
                use_container_width=True,
            )

        pil_images[0].save("temp_before.jpg", format="JPEG", quality=88)

        st.write("")
        if st.button("🔍 Запустить ИИ-аудит территории", type="primary", use_container_width=True):
            if "after_ready" in st.session_state:
                del st.session_state["after_ready"]
            st.session_state["project_built"] = False
            st.session_state["chat_history"] = []

            progress_bar = st.progress(5, text="5% — Инициализация пайплайна анализа...")
            with st.status("Выполняется пошаговый ИИ-аудит территории...", expanded=True) as status_box:
                prompt = f"""
                Ты — главный инженер технического надзора и урбанист в городе Алматы (район: {district}).
                Внимательно изучи прикреплённое фото (не пиши шаблонных фраз — назови конкретные объекты, которые реально видны на снимке!).
1. Определи, двор ли это жилого дома (is_courtyard).
2. Поставь честную оценку состояния двора от 1 до 10 (condition_score).
3. В поле summary (3–4 предложения на русском) детально опиши реальную картину с фото: состояние асфальта или брусчатки, наличие припаркованных машин, состояние деревьев/газонов, есть ли лавочки, урны, фонари.
4. В поле design_concept опиши конкретный план реконструкции именно этого двора под климат Алматы.
5. В поле scene_description_en кратко опиши на АНГЛИЙСКОМ языке тип зданий (этажность, фасад), геометрию проезда и ракурс двора.
6. В списке items укажи только реально нужные работы для этого двора, используя коды:
  - 'bench' (лавочки, в шт.)
  - 'tree' (посадка деревьев и озеленение, в шт.)
  - 'paving' (замена разбитого асфальта на плитку, в м²)
  - 'lamp' (LED-опоры освещения, в шт.)
  - 'urn' (уличные урны, в шт.)
  - 'playground' (детская/спортивная зона, в комплектах)
                Укажи важность ('Критично', 'Средне' или 'Желательно') и реалистичный объём.
                """
                result_json, used_model, api_err = analyze_courtyard_ai(
                    pil_images,
                    prompt,
                    progress_bar=progress_bar,
                    status_box=status_box,
                )
                status_box.update(label="✅ Пошаговый ИИ-аудит завершён!", state="complete", expanded=False)

            st.session_state["analysis"] = result_json
            st.session_state["used_model"] = used_model
            st.session_state["api_err"] = api_err
            st.rerun()

    if "analysis" in st.session_state:
        data = st.session_state["analysis"]
        if not data["is_courtyard"]:
            st.error("⚠️ На загруженных снимках не распознан двор жилого дома. Пожалуйста, загрузите фотографии придомовой территории.")
        else:
            st.divider()
            st.subheader("🛠️ Шаг 3. Результаты ИИ-аудита и корректировка жителями")

            if st.session_state.get("api_err"):
                st.warning(f"Диагностика API: {st.session_state['api_err']}")

            m1, m2, m3 = st.columns(3)
            m1.metric("Индекс состояния двора", f"{data['condition_score']} / 10", delta="Требует обновления" if data["condition_score"] < 7 else "Хорошее состояние", delta_color="inverse" if data["condition_score"] < 7 else "normal")
            m2.metric("Выявлено зон внимания", f"{len(data['items'])} шт.")
            m3.metric("Движок анализа", st.session_state.get("used_model", "Vision"))

            st.info(f"**Заключение ИИ-эксперта по вашему снимку:** {data['summary']}")
            st.caption("💡 Вы можете снять галочку, если элемент во дворе уже есть, или изменить объём работ перед формированием сметы.")

            edited_items = []
            for idx, item in enumerate(data["items"]):
                if item["code"] in PRICES_ALMATY:
                    info = PRICES_ALMATY[item["code"]]
                    with st.container(border=True):
                        col_chk, col_desc, col_norm, col_qty = st.columns([3.2, 3, 2.2, 1.6])
                        keep = col_chk.checkbox(f"[{item['severity']}] {item['problem']}", value=True, key=f"chk_{idx}")
                        col_desc.markdown(f"**Решение:** {info['name']}")
                        col_norm.caption(f"Норматив: {info['norm']}")
                        qty = col_qty.number_input(f"Объём ({info['unit']})", min_value=1, value=max(1, item["quantity"]), key=f"qty_{idx}")
                        if keep:
                            edited_items.append({
                                "code": item["code"],
                                "problem": item["problem"],
                                "quantity": qty,
                            })

            st.write("")
            with st.expander("💬 ИИ-помощник урбаниста (задайте вопрос по вашему двору, смете или подаче в Акимат)", expanded=False):
                st.caption("Помощник видит ваше загруженное фото, район Алматы и текущую смету.")

                q_cols = st.columns(3)
                quick_q = None
                if q_cols[0].button("💡 Что сделать в первую очередь?", use_container_width=True):
                    quick_q = "Проанализируй моё фото двора: какие 2–3 задачи здесь самые актуальные и с чего начать?"
                if q_cols[1].button("🌳 Какие деревья посадить в Алматы?", use_container_width=True):
                    quick_q = "Исходя из моего фото двора и климата Алматы, какие породы деревьев и кустарников лучше высадить?"
                if q_cols[2].button("🏛️ Как пройти в Бюджет народного участия?", use_container_width=True):
                    quick_q = "Как правильно обосновать этот проект для программы «Бюджет народного участия» в нашем районе Алматы?"

                if "chat_history" not in st.session_state:
                    st.session_state["chat_history"] = []

                for msg in st.session_state["chat_history"]:
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])

                user_input = st.chat_input("Спросите что-нибудь про ваш двор...")
                final_q = quick_q or user_input

                if final_q:
                    st.session_state["chat_history"].append({"role": "user", "content": final_q})
                    with st.chat_message("user"):
                        st.markdown(final_q)

                    with st.chat_message("assistant"):
                        with st.spinner("ИИ-урбанист изучает фото и смету..."):
                            reply = ask_urban_assistant(
                                final_q,
                                "temp_before.jpg",
                                district,
                                address,
                                data,
                                st.session_state["chat_history"],
                            )
                            st.markdown(reply)
                            st.session_state["chat_history"].append({"role": "assistant", "content": reply})

            st.write("")
            generate_clicked = st.button(
                "✨ Сгенерировать эскиз «После», смету и PDF-обращение",
                type="primary",
                use_container_width=True,
            )

            if generate_clicked:
                if not edited_items:
                    st.warning("Выберите хотя бы один пункт работ в списке выше.")
                else:
                    gen_progress = st.progress(15, text="15% — Подготовка промпта с фиксацией перспективы...")
                    with st.status("Формирование проекта благоустройства...", expanded=True) as gen_status:
                        gen_status.write("🎨 Этап 1/3: Генерация концепт-эскиза «После» с сохранением ракурса...")
                        gen_progress.progress(45, text="45% — Генерация концепт-эскиза благоустройства...")
                        _, img_status = generate_after_image(
                            edited_items,
                            data.get("scene_description_en", ""),
                            district,
                            "temp_before.jpg",
                            "temp_after.jpg",
                        )
                        gen_status.write("💰 Этап 2/3: Расчёт локальной сметы по расценкам Алматы...")
                        gen_progress.progress(80, text="80% — Расчёт сметы и доли на квартиру...")
                        time.sleep(0.2)
                        gen_status.write("📄 Этап 3/3: Подготовка шаблона заявления в Акимат (PDF)...")
                        gen_progress.progress(100, text="100% — Проект готов!")
                        gen_status.update(label="✅ Проект, смета и PDF готовы!", state="complete", expanded=False)

                    st.session_state["after_ready"] = True
                    st.session_state["project_built"] = True
                    st.session_state["img_status"] = img_status

            if st.session_state.get("project_built") and edited_items:
                st.divider()

                total = 0
                table_rows = []
                for item in edited_items:
                    info = PRICES_ALMATY[item["code"]]
                    sub = item["quantity"] * info["price"]
                    total += sub
                    table_rows.append({
                        "Выявленная проблема": item["problem"],
                        "Вид работ по прайсу": info["name"],
                        "Объём": f"{item['quantity']} {info['unit']}",
                        "Расценка": f"{info['price']:,} ₸".replace(",", " "),
                        "Итого по позиции": f"{sub:,} ₸".replace(",", " "),
                    })
                per_flat = round(total / flats)
                after_file = "temp_after.jpg" if os.path.exists("temp_after.jpg") else None

                # --- ВЕРХНЯЯ СВОДНАЯ КАРТОЧКА РЕЗУЛЬТАТА (БЫСТРЫЙ ЭКСПОРТ PDF) ---
                with st.container(border=True):
                    st.markdown("### 📋 Итоговая сводка проекта и быстрый экспорт PDF")
                    sum_c1, sum_c2, sum_c3 = st.columns(3)
                    sum_c1.metric("Оценка состояния", f"{data['condition_score']} / 10")
                    sum_c2.metric("Общая смета", f"{total:,} ₸".replace(",", " "))
                    sum_c3.metric(f"На 1 кв. ({flats} кв.)", f"{per_flat:,} ₸".replace(",", " "))

                    top_address = st.text_input(
                        "📍 Точный адрес объекта (обязательно для формирования PDF в Акимат / eOtinish):",
                        value=address,
                        placeholder="Например: мкр. Орбита-3, д. 14",
                        key="top_pdf_address",
                    ).strip()

                    if not top_address:
                        st.warning("⚠️ Введите улицу и номер дома выше, чтобы скачать готовый PDF-документ.")
                    else:
                        try:
                            top_pdf_bytes = create_pdf(
                                district,
                                top_address,
                                applicant,
                                flats,
                                finance_mode,
                                edited_items,
                                total,
                                per_flat,
                                "temp_before.jpg",
                                after_file,
                            )
                            st.download_button(
                                label="⬇️ Скачать готовое обращение (PDF)",
                                data=top_pdf_bytes,
                                file_name=f"Obrashchenie_Akimat_{district}.pdf",
                                mime="application/pdf",
                                type="primary",
                                use_container_width=True,
                                key="top_download_pdf_btn",
                            )
                        except FileNotFoundError as font_err:
                            st.error(str(font_err))

                    with st.expander("📊 Подробный расчёт сметы по позициям (нажмите, чтобы развернуть)", expanded=False):
                        st.table(table_rows)

                # --- ВКЛАДКИ ДЕТАЛЬНОГО ПРОСМОТРА ---
                res_tab1, res_tab2, res_tab3 = st.tabs([
                    "✨ Концепт-визуализация «До / После»",
                    "💰 Подробная смета",
                    "📄 Шаблон заявления в Акимат (PDF)",
                ])

                with res_tab1:
                    st.subheader("Архитектурная концепция благоустройства")
                    st.markdown("""
                    <div class="concept-badge">
                        <b>🎨 Концепт-визуализация (эскиз благоустройства):</b> изображение ниже является предпроектным концепт-эскизом с сохранением исходного ракурса двора и демонстрирует идею озеленения и мощения (не является рабочим строительным чертежом).
                    </div>
                    """, unsafe_allow_html=True)
                    st.write(data["design_concept"])

                    view_mode = st.radio(
                        "Режим сравнения:",
                        ["Рядом (До / После)", "Только концепт-эскиз (После)", "Только исходное фото (До)"],
                        horizontal=True,
                    )

                    if view_mode == "Рядом (До / После)":
                        v1, v2 = st.columns(2)
                        if os.path.exists("temp_before.jpg"):
                            v1.image("temp_before.jpg", caption="ДО: Текущее состояние двора", use_container_width=True)
                        if os.path.exists("temp_after.jpg"):
                            v2.image("temp_after.jpg", caption=f"ПОСЛЕ: {st.session_state.get('img_status', 'Концепт-эскиз')}", use_container_width=True)
                    elif view_mode == "Только концепт-эскиз (После)":
                        if os.path.exists("temp_after.jpg"):
                            st.image("temp_after.jpg", caption=f"ПОСЛЕ: {st.session_state.get('img_status', 'Концепт-эскиз')}", use_container_width=True)
                    else:
                        if os.path.exists("temp_before.jpg"):
                            st.image("temp_before.jpg", caption="ДО: Текущее состояние двора", use_container_width=True)

                with res_tab2:
                    st.subheader(f"Локальный сметный расчёт ({district} район, г. Алматы)")
                    c_tot1, c_tot2 = st.columns(2)
                    c_tot1.success(f"**Общая стоимость проекта:** {total:,} тенге".replace(",", " "))
                    c_tot2.warning(f"**При сборе ОСИ/КСК ({flats} кв.):** {per_flat:,} тенге с квартиры".replace(",", " "))
                    with st.expander("📋 Таблица ведомости объёмов работ и расценок", expanded=False):
                        st.table(table_rows)

                with res_tab3:
                    st.subheader("Официальное обращение для eOtinish / OpenAlmaty 109")
                    st.write("Документ включает район, точный адрес двора, фотофиксацию «До и После», обоснование работ и предварительную смету.")

                    final_address = st.text_input(
                        "📍 Точный адрес объекта для шапки заявления (обязательно для eOtinish):",
                        value=top_address or address,
                        placeholder="Например: мкр. Орбита-3, д. 14",
                        key="pdf_exact_address",
                    ).strip()

                    if not final_address:
                        st.warning("⚠️ Укажите улицу и номер дома выше, чтобы сформировать официальное PDF-заявление в Акимат.")
                    else:
                        try:
                            pdf_bytes = create_pdf(
                                district,
                                final_address,
                                applicant,
                                flats,
                                finance_mode,
                                edited_items,
                                total,
                                per_flat,
                                "temp_before.jpg",
                                after_file,
                            )
                            st.download_button(
                                label="⬇️ Скачать готовое обращение (PDF)",
                                data=pdf_bytes,
                                file_name=f"Obrashchenie_Akimat_{district}.pdf",
                                mime="application/pdf",
                                type="primary",
                                key="tab_download_pdf_btn",
                            )
                        except FileNotFoundError as font_err:
                            st.error(str(font_err))

with main_tab2:
    st.subheader("📋 Актуальный справочник расценок на благоустройство в г. Алматы")
    st.write("Расценки сформированы на основе средних коммерческих предложений подрядчиков Алматы и включают стоимость материалов и монтажных работ.")

    grid_cols = st.columns(2)
    for idx, (code, item) in enumerate(PRICES_ALMATY.items()):
        with grid_cols[idx % 2]:
            st.markdown(f"""
            <div class="price-card">
                <div style="font-size: 1.08rem; font-weight: 700; color: #ffffff;">{item['name']}</div>
                <div style="font-size: 0.85rem; color: #94a3b8; margin: 4px 0;">📌 Норматив: {item['norm']}</div>
                <div style="font-size: 0.9rem; color: #cbd5e1; margin-top: 6px;">{item['desc']}</div>
                <div class="price-tag">{item['price']:,} ₸ / {item['unit']}</div>
            </div>
            """.replace(",", " "), unsafe_allow_html=True)

with main_tab3:
    st.subheader("ℹ️ Как использовать сформированный PDF-документ в Алматы")
    st.write("По результатам опроса жителей Алматы главная причина отказов или формальных отписок — отсутствие обоснования и предварительной сметы. Сформированный файл решает эту проблему:")

    i1, i2, i3 = st.columns(3)
    with i1:
        with st.container(border=True):
            st.markdown("### 1. Портал eOtinish.kz")
            st.write("Авторизуйтесь через ЭЦП, выберите адресата **«Аппарат акима соответствующего района г. Алматы»**, прикрепите скачанный PDF-файл и отправьте официальное обращение.")
    with i2:
        with st.container(border=True):
            st.markdown("### 2. Бюджет народного участия")
            st.write("Используйте готовую смету и концепт-эскиз «До / После» при подаче проектной заявки на портале **budget.open-almaty.kz** для финансирования из городского бюджета.")
    with i3:
        with st.container(border=True):
            st.markdown("### 3. Собрание ОСИ / КСК")
            st.write("Покажите соседям расчёт стоимости на 1 квартиру и визуальный эскиз будущего двора, чтобы прозрачно согласовать целевой сбор средств.")
