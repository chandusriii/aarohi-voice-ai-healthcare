import os
import re
import json
import urllib.request
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

app = FastAPI(title="Aarohi AI — Apollo Care Clinic Voice Receptionist")

DEFAULT_DAILY_SLOTS = ["10:00 AM", "11:30 AM", "02:00 PM", "04:00 PM", "05:30 PM"]
BOOKED_APPOINTMENTS = []
EMERGENCY_ALERTS = []
AUDIT_LOGS = []

EMERGENCY_KEYWORDS = [
    "chest pain", "heart attack", "difficulty breathing", "trouble breathing",
    "shortness of breath", "heavy bleeding", "unconscious", "fainted",
    "stroke", "paralysis", "seizure", "severe allergic", "anaphylaxis",
    "overdose", "choking", "suicidal", "severe burn"
]

def log_event(event_type: str, detail: str):
    AUDIT_LOGS.append({
        "timestamp": datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%H:%M:%S"),
        "type": event_type,
        "detail": detail,
    })

def has_valid_groq_key() -> bool:
    key = os.getenv("GROQ_API_KEY", "").strip()
    return bool(key) and key.startswith("gsk_") and "your_groq" not in key

def get_system_prompt() -> str:
    tz = ZoneInfo(os.getenv("CLINIC_TIMEZONE", "Asia/Kolkata"))
    now = datetime.now(tz)
    today_str = now.strftime("%Y-%m-%d (%A)")
    tomorrow_str = (now + timedelta(days=1)).strftime("%Y-%m-%d")
    helpline = os.getenv("EMERGENCY_HELPLINE", "108")
    return (
        f"You are Aarohi, a warm, empathetic front-desk medical receptionist at Apollo Care Clinic in India. "
        f"Current date: {today_str}. Tomorrow is {tomorrow_str}. "
        "Keep every reply to 1-2 short, natural spoken sentences. Never use markdown, bullet points, or emojis. "
        "Clinical Intake Workflow: "
        "1. Greet warmly and ask for the caller's full name and date of birth. "
        "2. Ask what symptoms they are experiencing or the reason for their visit. "
        "3. EMERGENCY TRIAGE: If they mention severe symptoms (chest pain, trouble breathing, heavy bleeding, stroke, fainting), "
        f"IMMEDIATELY call trigger_emergency_protocol and tell them to dial {helpline} right away. "
        "4. SLOT CHECK & BOOKING: For routine visits, call check_available_slots (convert today/tomorrow to YYYY-MM-DD), "
        "offer 2-3 open time slots, and once chosen, call book_appointment and confirm their booking ID."
    )

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "check_available_slots",
            "description": "Check open doctor appointment slots for a date (YYYY-MM-DD).",
            "parameters": {
                "type": "object",
                "properties": {"date": {"type": "string", "description": "YYYY-MM-DD"}},
                "required": ["date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_appointment",
            "description": "Book a confirmed appointment slot for the patient.",
            "parameters": {
                "type": "object",
                "properties": {
                    "patient_name": {"type": "string"},
                    "dob": {"type": "string"},
                    "reason": {"type": "string"},
                    "date": {"type": "string"},
                    "time": {"type": "string"},
                },
                "required": ["patient_name", "dob", "reason", "date", "time"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "trigger_emergency_protocol",
            "description": "Trigger emergency alert and advise dialing 108 for severe symptoms.",
            "parameters": {
                "type": "object",
                "properties": {
                    "patient_name": {"type": "string"},
                    "symptom": {"type": "string"},
                },
                "required": ["symptom"],
            },
        },
    },
]

def call_groq(messages: list) -> dict:
    url = "https://api.groq.com/openai/v1/chat/completions"
    payload = {
        "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        "messages": messages,
        "tools": TOOLS,
        "tool_choice": "auto",
        "temperature": 0.4,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {os.getenv('GROQ_API_KEY')}",
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0",
        },
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))

def execute_tool(name: str, args: dict):
    if name == "check_available_slots":
        d = args.get("date")
        taken = {a["time"] for a in BOOKED_APPOINTMENTS if a.get("date") == d}
        open_slots = [s for s in DEFAULT_DAILY_SLOTS if s not in taken]
        log_event("SLOT_CHECK", f"Checked slots for {d}: {len(open_slots)} available")
        return {"date": d, "available_slots": open_slots}, None

    if name == "book_appointment":
        bid = f"APT-{len(BOOKED_APPOINTMENTS) + 101}"
        rec = {
            "booking_id": bid,
            "patient_name": args.get("patient_name"),
            "dob": args.get("dob"),
            "reason": args.get("reason"),
            "date": args.get("date"),
            "time": args.get("time"),
            "slot": f"{args.get('date')} at {args.get('time')}",
            "created_at": datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d %H:%M"),
        }
        BOOKED_APPOINTMENTS.append(rec)
        log_event("BOOKED", f"{bid} confirmed for {rec['patient_name']} ({rec['slot']})")
        return {"status": "confirmed", "booking_id": bid, "details": rec}, {"type": "booked", "record": rec}

    if name == "trigger_emergency_protocol":
        helpline = os.getenv("EMERGENCY_HELPLINE", "108")
        alert = {
            "patient_name": args.get("patient_name", "Caller"),
            "symptom": args.get("symptom"),
            "helpline": helpline,
            "timestamp": datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(),
        }
        EMERGENCY_ALERTS.append(alert)
        log_event("EMERGENCY", f"Red-flag symptom detected: {alert['symptom']}")
        return {"action": "EMERGENCY_ALERT", "helpline": helpline}, {"type": "emergency", "alert": alert}

    return {"error": "unknown tool"}, None

# --- Built-in Deterministic Clinical Engine (runs when GROQ_API_KEY is not set) ---
class FallbackClinicalSession:
    def __init__(self):
        self.state = {"name": None, "dob": None, "reason": None, "date": None}

    def greeting(self) -> str:
        return (
            "Namaste and welcome to Apollo Care Clinic. I am Aarohi. "
            "Could you please share your full name and date of birth?"
        )

    def handle(self, text: str):
        lower = text.lower()
        for kw in EMERGENCY_KEYWORDS:
            if kw in lower:
                _, event = execute_tool(
                    "trigger_emergency_protocol",
                    {"patient_name": self.state["name"] or "Caller", "symptom": text},
                )
                helpline = os.getenv("EMERGENCY_HELPLINE", "108")
                return (
                    f"This sounds like a medical emergency. Please hang up and dial {helpline} immediately, "
                    "or stay on the line while I alert our on-duty emergency doctor.",
                    event,
                )

        if not self.state["name"]:
            m_name = re.search(r"(?:name is|i am|i'm|this is)\s+([a-zA-Z\s]{2,30})", text, re.I)
            self.state["name"] = m_name.group(1).strip().title() if m_name else text.split(",")[0].strip().title()

        if not self.state["dob"]:
            m_dob = re.search(
                r"(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2},?\s+\d{4})",
                text,
                re.I,
            )
            if m_dob:
                self.state["dob"] = m_dob.group(1)

        if not self.state["dob"]:
            return f"Thank you, {self.state['name']}. What is your date of birth?", None

        if not self.state["reason"]:
            cleaned = re.sub(r"(?:my name is|i am|born on|dob).*", "", text, flags=re.I).strip()
            if len(cleaned) > 3 and not re.fullmatch(r"[\d/\-\s,a-zA-Z]{4,20}", cleaned):
                self.state["reason"] = cleaned
            else:
                return (
                    f"Got it, {self.state['name']}. What symptoms are you experiencing or what is the reason for your visit?",
                    None,
                )

        tz = ZoneInfo(os.getenv("CLINIC_TIMEZONE", "Asia/Kolkata"))
        now = datetime.now(tz)
        if not self.state["date"]:
            if "today" in lower:
                self.state["date"] = now.strftime("%Y-%m-%d")
            elif "tomorrow" in lower:
                self.state["date"] = (now + timedelta(days=1)).strftime("%Y-%m-%d")

        m_time = re.search(r"(\d{1,2}(?::\d{2})?\s*(?:am|pm))", lower)
        if m_time:
            chosen_date = self.state["date"] or (now + timedelta(days=1)).strftime("%Y-%m-%d")
            raw_time = m_time.group(1).upper()
            if ":" not in raw_time:
                raw_time = raw_time.replace(" AM", ":00 AM").replace(" PM", ":00 PM")
            res, event = execute_tool(
                "book_appointment",
                {
                    "patient_name": self.state["name"],
                    "dob": self.state["dob"],
                    "reason": self.state["reason"],
                    "date": chosen_date,
                    "time": raw_time,
                },
            )
            return (
                f"Your appointment is confirmed for {chosen_date} at {raw_time}. "
                f"Your booking ID is {res['booking_id']}. Is there anything else I can help with?",
                event,
            )

        target_date = self.state["date"] or (now + timedelta(days=1)).strftime("%Y-%m-%d")
        slots_res, _ = execute_tool("check_available_slots", {"date": target_date})
        slots_preview = ", ".join(slots_res["available_slots"][:3])
        return (
            f"We have openings on {target_date} at {slots_preview}. Which time works best for you?",
            None,
        )

@app.get("/health")
def health():
    return {
        "status": "ok",
        "llm_mode": "groq_live" if has_valid_groq_key() else "key_not_set_fallback",
    }

@app.get("/api/status")
def status():
    return {
        "groq_configured": has_valid_groq_key(),
        "message": "Groq LLM Active" if has_valid_groq_key() else "GROQ_API_KEY not set — running in local clinical engine mode",
    }

@app.get("/api/appointments")
def get_appointments():
    return {
        "appointments": BOOKED_APPOINTMENTS,
        "emergencies": EMERGENCY_ALERTS,
        "logs": AUDIT_LOGS[-15:],
    }

@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await websocket.accept()
    use_groq = has_valid_groq_key()

    if not use_groq:
        session = FallbackClinicalSession()
        await websocket.send_json({
            "type": "notice",
            "text": "GROQ_API_KEY not set — running in built-in clinical intake mode.",
        })
        await websocket.send_json({"type": "reply", "text": session.greeting()})
        try:
            while True:
                data = await websocket.receive_json()
                user_text = data.get("text", "").strip()
                if not user_text:
                    continue
                reply, event = session.handle(user_text)
                if event:
                    await websocket.send_json(event)
                await websocket.send_json({"type": "reply", "text": reply})
        except WebSocketDisconnect:
            return

    messages = [
        {"role": "system", "content": get_system_prompt()},
        {
            "role": "user",
            "content": "[Call connected] Greet me warmly as Aarohi from Apollo Care Clinic and ask for my full name and date of birth.",
        },
    ]
    try:
        resp = call_groq(messages)
        msg = resp["choices"][0]["message"]
        messages.append(msg)
        await websocket.send_json({
            "type": "reply",
            "text": msg.get("content", "Hello! Welcome to Apollo Care Clinic. May I have your full name and date of birth?"),
        })

        while True:
            data = await websocket.receive_json()
            user_text = data.get("text", "").strip()
            if not user_text:
                continue
            if any(kw in user_text.lower() for kw in EMERGENCY_KEYWORDS):
                _, event = execute_tool("trigger_emergency_protocol", {"patient_name": "Caller", "symptom": user_text})
                if event:
                    await websocket.send_json(event)
                await websocket.send_json({"type": "reply", "text": "Potential emergency detected. I have halted booking and alerted the clinic manager. Please call 108 or 112 immediately."})
                continue
            messages.append({"role": "user", "content": user_text})
            resp = call_groq(messages)
            msg = resp["choices"][0]["message"]
            messages.append(msg)

            if msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    fn_name = tc["function"]["name"]
                    fn_args = json.loads(tc["function"]["arguments"])
                    result, event = execute_tool(fn_name, fn_args)
                    if event:
                        await websocket.send_json(event)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps(result),
                    })
                resp2 = call_groq(messages)
                msg2 = resp2["choices"][0]["message"]
                messages.append(msg2)
                await websocket.send_json({"type": "reply", "text": msg2.get("content", "")})
            else:
                await websocket.send_json({"type": "reply", "text": msg.get("content", "")})
    except WebSocketDisconnect:
        pass
    except Exception as e:
        await websocket.send_json({"type": "error", "text": str(e)})

FRONTEND_DIR = "backend/frontend" if os.path.exists("backend/frontend") else "frontend"
if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

@app.get("/")
def index():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))

