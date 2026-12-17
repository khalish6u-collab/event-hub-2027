import json
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

DATA_FILE = "events-2027.json"
BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
FALLBACK_MODELS = [
    "gemini-flash-latest",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
]


def normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:50] or "event-2027"


def load_data() -> dict:
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_data(data: dict) -> None:
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def extract_json_payload(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1)
    return json.loads(cleaned)


def discover_flash_models(api_key: str) -> list:
    url = f"{BASE_URL}/models?key={api_key}"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        print(f"Info: Gagal menyemak senarai model ({exc}), guna senarai sandaran.")
        return FALLBACK_MODELS

    found = []
    for m in body.get("models", []):
        methods = m.get("supportedGenerationMethods", [])
        if "generateContent" not in methods:
            continue
        short_name = m.get("name", "").replace("models/", "").strip()
        low = short_name.lower()
        if (
            "gemini" in low
            and "flash" in low
            and not any(x in low for x in ("tts", "image", "audio", "live", "embedding", "vision"))
        ):
            found.append(short_name)

    if not found:
        return FALLBACK_MODELS

    def sort_key(model_name: str):
        low = model_name.lower()
        is_latest = 0 if low == "gemini-flash-latest" else 1
        is_lite = 1 if "lite" in low else 0
        is_preview = 1 if ("preview" in low or "exp" in low) else 0
        ver_match = re.search(r"gemini-(\d+(?:\.\d+)?)-flash", low)
        ver = float(ver_match.group(1)) if ver_match else 0.0
        return (is_latest, is_lite, is_preview, -ver, model_name)

    found.sort(key=sort_key)
    return found[:5]


def call_gemini_search(api_key: str, existing_events: list) -> dict:
    existing_summary = [
        {
            "id": e["id"],
            "title": e["title"],
            "startDate": e["startDate"],
            "endDate": e["endDate"],
            "region": e["region"],
            "status": e.get("status", "Dijangka"),
        }
        for e in existing_events
    ]

    prompt = f"""
Anda ialah pembantu penyelidik kalendar acara rasmi Malaysia.
Gunakan carian web terkini untuk menyemak:
1. Sebarang acara BARU tahun 2027 bertaraf NEGERI atau ANTARABANGSA di Langkawi (Kedah) atau Perlis yang belum ada dalam senarai sedia ada.
2. Sebarang pengesahan tarikh RASMI bagi acara sedia ada berstatus "Dijangka" untuk tahun 2027.

Syarat ketat:
- HANYA acara dalam tahun 2027 (format tarikh YYYY-MM-DD, mesti bermula dengan "2027-").
- HANYA lokasi di "Langkawi" atau "Perlis".
- HANYA peringkat "Antarabangsa" atau "Negeri" (abaikan acara kecil peringkat kampung/komuniti setempat).
- JANGAN reka acara. Hanya pulangkan acara yang disahkan daripada sumber rasmi atau media yang boleh dipercayai.
- Jika tiada acara baru atau tiada kemas kini tarikh rasmi, pulangkan tatasusunan kosong.

Senarai sedia ada:
{json.dumps(existing_summary, ensure_ascii=False)}

Pulangkan HANYA JSON sah tanpa teks tambahan mengikut struktur tepat ini:
{{
  "new_events": [
    {{
      "title": "Nama rasmi acara 2027",
      "startDate": "2027-MM-DD",
      "endDate": "2027-MM-DD",
      "region": "Langkawi atau Perlis",
      "level": "Antarabangsa atau Negeri",
      "category": "Sukan / Sukan Air / Kebudayaan / Pelancongan / Agro & Makanan / Pameran & Aeroangkasa / Rasmi",
      "venue": "Nama tempat penuh",
      "status": "Disahkan atau Dijangka",
      "description": "Ringkasan padat 1-2 ayat dalam Bahasa Melayu",
      "source": "Nama penganjur atau laman sumber"
    }}
  ],
  "date_updates": [
    {{
      "id": "id acara sedia ada",
      "startDate": "2027-MM-DD",
      "endDate": "2027-MM-DD",
      "venue": "Tempat terkini jika berubah atau sama",
      "status": "Disahkan"
    }}
  ]
}}
""".strip()

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "tools": [{"google_search": {}}],
        "generationConfig": {"temperature": 0.1},
    }

    models_to_try = discover_flash_models(api_key)
    last_error = None

    for model_name in models_to_try:
        api_url = f"{BASE_URL}/models/{model_name}:generateContent?key={api_key}"
        req = urllib.request.Request(
            api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            candidates = body.get("candidates", [])
            if not candidates:
                print(f"Model digunakan: {model_name} (tiada calon jawapan).")
                return {"new_events": [], "date_updates": []}
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "\n".join(p.get("text", "") for p in parts if "text" in p)
            parsed = extract_json_payload(text)
            print(f"Model digunakan: {model_name}")
            return parsed
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")
            last_error = f"{model_name} -> HTTP {exc.code}: {err_body[:300]}"
            print(f"Cuba model seterusnya kerana gagal ({last_error})")
            continue
        except (urllib.error.URLError, json.JSONDecodeError, KeyError, TimeoutError) as exc:
            last_error = f"{model_name} -> {exc}"
            print(f"Cuba model seterusnya kerana ralat ({last_error})")
            continue

    raise RuntimeError(f"Semua model gagal dihubungi. Ralat terakhir: {last_error}")


def is_valid_2027_date(date_str: str) -> bool:
    if not isinstance(date_str, str) or not re.match(r"^2027-\d{2}-\d{2}$", date_str):
        return False
    try:
        datetime.strptime(date_str, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def main() -> int:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip().strip('"').strip("'")
    if not api_key:
        print("RALAT: GEMINI_API_KEY tidak ditemui dalam GitHub Secrets.", file=sys.stderr)
        return 1

    data = load_data()
    events = data.get("events", [])
    now = datetime.now(timezone.utc)
    now_iso = now.strftime("%Y-%m-%dT%H:%M:%SZ")

    for ev in events:
        if ev.get("isNew") and ev.get("syncedAt"):
            try:
                synced_dt = datetime.fromisoformat(ev["syncedAt"].replace("Z", "+00:00"))
                if now - synced_dt > timedelta(days=7):
                    ev["isNew"] = False
            except ValueError:
                pass

    try:
        result = call_gemini_search(api_key, events)
    except Exception as exc:
        print(f"RALAT SYNC: {exc}", file=sys.stderr)
        return 1

    existing_ids = {e["id"] for e in events}
    existing_keys = {(normalize_text(e["title"]), e["startDate"][:7]) for e in events}

    added_count = 0
    updated_count = 0

    events_by_id = {e["id"]: e for e in events}
    for upd in result.get("date_updates", []):
        ev_id = upd.get("id")
        start = upd.get("startDate", "")
        end = upd.get("endDate", start)
        if ev_id in events_by_id and is_valid_2027_date(start) and is_valid_2027_date(end):
            target = events_by_id[ev_id]
            changed = (
                target["startDate"] != start
                or target["endDate"] != end
                or target.get("status") != upd.get("status", target.get("status"))
            )
            if changed:
                target["startDate"] = start
                target["endDate"] = end if end >= start else start
                if upd.get("venue"):
                    target["venue"] = upd["venue"].strip()
                target["status"] = upd.get("status", "Disahkan")
                target["syncedAt"] = now_iso
                updated_count += 1

    for item in result.get("new_events", []):
        title = str(item.get("title", "")).strip()
        start = str(item.get("startDate", "")).strip()
        end = str(item.get("endDate", start)).strip() or start
        region = str(item.get("region", "")).strip()
        level = str(item.get("level", "")).strip()

        if not title or not is_valid_2027_date(start) or not is_valid_2027_date(end):
            continue
        if region not in ("Langkawi", "Perlis") or level not in ("Antarabangsa", "Negeri"):
            continue
        if end < start:
            end = start

        dedup_key = (normalize_text(title), start[:7])
        if dedup_key in existing_keys:
            continue

        base_id = f"{slugify(title)}-2027"
        new_id = base_id
        counter = 2
        while new_id in existing_ids:
            new_id = f"{base_id}-{counter}"
            counter += 1

        events.append(
            {
                "id": new_id,
                "title": title,
                "startDate": start,
                "endDate": end,
                "region": region,
                "level": level,
                "category": str(item.get("category", "Pelancongan")).strip() or "Pelancongan",
                "venue": str(item.get("venue", region)).strip() or region,
                "status": item.get("status") if item.get("status") in ("Disahkan", "Dijangka") else "Dijangka",
                "description": str(item.get("description", "")).strip(),
                "source": str(item.get("source", "Carian Web Auto-Sync")).strip(),
                "isNew": True,
                "syncedAt": now_iso,
            }
        )
        existing_ids.add(new_id)
        existing_keys.add(dedup_key)
        added_count += 1

    events.sort(key=lambda e: (e["startDate"], e["title"]))
    data["events"] = events
    data["lastSynced"] = now_iso
    save_data(data)

    print(f"Sync selesai: +{added_count} acara baru, {updated_count} tarikh dikemas kini.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
