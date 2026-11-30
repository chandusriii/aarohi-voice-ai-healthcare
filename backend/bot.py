import os
import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from loguru import logger
from twilio.rest import Client as TwilioClient

from pipecat.frames.frames import (
    AudioRawFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    LLMMessagesFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.serializers.twilio import TwilioFrameSerializer
from pipecat.services.deepgram import DeepgramSTTService, DeepgramTTSService
from pipecat.services.openai import OpenAILLMService
from pipecat.transports.network.fastapi_websocket import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)
from pipecat.vad.silero import SileroVADAnalyzer
from pipecat.vad.vad_analyzer import VADParams


class BrowserAudioSerializer(FrameSerializer):
    async def serialize(self, frame: Frame) -> str | bytes | None:
        if isinstance(frame, AudioRawFrame):
            return frame.audio
        return None

    async def deserialize(self, data: str | bytes) -> Frame | None:
        if isinstance(data, bytes):
            return InputAudioRawFrame(audio=data, sample_rate=16000, num_channels=1)
        return None


DEFAULT_DAILY_SLOTS = ["10:00 AM", "11:30 AM", "02:00 PM", "04:00 PM", "05:30 PM"]
BOOKED_APPOINTMENTS = []
EMERGENCY_ALERTS = []


async def check_available_slots(function_name, tool_call_id, args, llm, context, result_callback):
    date_str = args.get("date")
    booked_times = {
        apt["time"] for apt in BOOKED_APPOINTMENTS if apt.get("date") == date_str
    }
    open_slots = [slot for slot in DEFAULT_DAILY_SLOTS if slot not in booked_times]
    await result_callback({
        "status": "success",
        "date": date_str,
        "available_slots": open_slots,
    })


async def book_appointment(function_name, tool_call_id, args, llm, context, result_callback):
    patient_name = args.get("patient_name")
    dob = args.get("dob")
    reason = args.get("reason")
    date_str = args.get("date")
    time_str = args.get("time")

    booking_id = f"APT-{len(BOOKED_APPOINTMENTS) + 101}"
    record = {
        "booking_id": booking_id,
        "patient_name": patient_name,
        "dob": dob,
        "reason": reason,
        "date": date_str,
        "time": time_str,
        "slot": f"{date_str} at {time_str}",
        "booked_at": datetime.now().isoformat(),
    }
    BOOKED_APPOINTMENTS.append(record)
    logger.info(f"NEW APPOINTMENT BOOKED: {record}")

    await result_callback({
        "status": "confirmed",
        "booking_id": booking_id,
        "details": record,
    })


def make_emergency_handler(call_sid: str | None = None):
    async def trigger_emergency_protocol(function_name, tool_call_id, args, llm, context, result_callback):
        symptom = args.get("symptom")
        patient_name = args.get("patient_name", "Unknown")
        helpline = os.getenv("EMERGENCY_HELPLINE", "108")
        staff_number = os.getenv("STAFF_TRANSFER_NUMBER")

        alert = {
            "patient_name": patient_name,
            "symptom": symptom,
            "timestamp": datetime.now().isoformat(),
            "mode": "twilio_call" if call_sid else "web_browser",
        }
        EMERGENCY_ALERTS.append(alert)
        logger.critical(f"EMERGENCY TRIGGERED: {alert}")

        if call_sid and staff_number and os.getenv("TWILIO_ACCOUNT_SID"):
            try:
                twilio_client = TwilioClient(
                    os.getenv("TWILIO_ACCOUNT_SID"), os.getenv("TWILIO_AUTH_TOKEN")
                )
                twilio_client.calls(call_sid).update(
                    twiml=(
                        f"<Response><Say>Connecting you to emergency medical staff immediately.</Say>"
                        f"<Dial>{staff_number}</Dial></Response>"
                    )
                )
                await result_callback({
                    "action": "TRANSFERRING_TO_HUMAN_STAFF",
                    "number": staff_number,
                })
                return
            except Exception as e:
                logger.error(f"Twilio transfer failed: {e}")

        await result_callback({
            "action": "EMERGENCY_ALERT_ACTIVATED",
            "emergency_number": helpline,
            "instruction": (
                f"Advise the patient immediately to hang up and dial {helpline} "
                f"for urgent medical assistance, or stay on the line for emergency staff."
            ),
        })

    return trigger_emergency_protocol


def build_system_prompt() -> str:
    tz = ZoneInfo(os.getenv("CLINIC_TIMEZONE", "Asia/Kolkata"))
    now = datetime.now(tz)
    today_str = now.strftime("%Y-%m-%d (%A)")
    tomorrow_str = (now + timedelta(days=1)).strftime("%Y-%m-%d")
    helpline = os.getenv("EMERGENCY_HELPLINE", "108")

    return (
        f"You are Aarohi, a warm, empathetic, and efficient front-desk medical receptionist at Apollo Care Clinic in India. "
        f"Current date and time: {today_str}. Tomorrow is {tomorrow_str}. "
        "You are speaking on a live voice call. Keep responses concise, natural, and conversational (1 to 2 short sentences at a time). "
        "Never use bullet points, markdown, or emojis in your speech output. "
        "Follow this exact clinical intake workflow: "
        "1. GREET & IDENTIFY: Greet the caller warmly and ask for their full name and date of birth. "
        "2. REASON FOR VISIT: Once you have their name and DOB, ask what symptoms they are experiencing or the reason for the appointment. "
        "3. EMERGENCY TRIAGE: Listen carefully to their symptoms. If they report severe or life-threatening symptoms "
        "(chest pain, difficulty breathing, heavy bleeding, stroke signs, severe allergic reaction, or loss of consciousness), "
        f"IMMEDIATELY call trigger_emergency_protocol. Do NOT schedule a routine appointment. Calmly instruct them to call {helpline} immediately or stay on the line for emergency medical staff. "
        "4. CHECK SLOTS & BOOK: For routine visits, convert relative days like today or tomorrow into YYYY-MM-DD format and call check_available_slots. "
        "Offer 2-3 clear open time slots. Once they choose a slot, call book_appointment and confirm their booking ID warmly."
    )


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "check_available_slots",
            "description": "Check available doctor appointment slots for a specific date (YYYY-MM-DD).",
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {
                        "type": "string",
                        "description": "Date in YYYY-MM-DD format",
                    }
                },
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
                    "dob": {"type": "string", "description": "Date of birth"},
                    "reason": {"type": "string", "description": "Reason for visit / symptoms"},
                    "date": {"type": "string", "description": "YYYY-MM-DD"},
                    "time": {"type": "string", "description": "Chosen time slot e.g. 10:00 AM"},
                },
                "required": ["patient_name", "dob", "reason", "date", "time"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "trigger_emergency_protocol",
            "description": "Trigger emergency alert or live nurse transfer for severe symptoms.",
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


async def run_voice_bot(
    websocket,
    is_twilio: bool = False,
    stream_sid: str | None = None,
    call_sid: str | None = None,
):
    serializer = TwilioFrameSerializer(stream_sid) if is_twilio else BrowserAudioSerializer()

    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            add_wav_header=False,
            vad_enabled=True,
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.4)),
            vad_audio_passthrough=True,
            serializer=serializer,
        ),
    )

    stt = DeepgramSTTService(
        api_key=os.getenv("DEEPGRAM_API_KEY"),
        model="nova-2",
        language="en-IN",
    )

    llm = OpenAILLMService(
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1",
        model="openai/gpt-oss-120b",
    )
    llm.register_function("check_available_slots", check_available_slots)
    llm.register_function("book_appointment", book_appointment)
    llm.register_function("trigger_emergency_protocol", make_emergency_handler(call_sid))

    tts = DeepgramTTSService(
        api_key=os.getenv("DEEPGRAM_API_KEY"),
        voice="aura-asteria-en",
        sample_rate=16000,
    )

    messages = [{"role": "system", "content": build_system_prompt()}]
    context = OpenAILLMContext(messages, TOOLS)
    context_aggregator = llm.create_context_aggregator(context)

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            context_aggregator.user(),
            llm,
            tts,
            transport.output(),
            context_aggregator.assistant(),
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(allow_interruptions=True, enable_metrics=True),
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        messages.append({
            "role": "system",
            "content": "The caller just connected. Greet them warmly as Aarohi from Apollo Care Clinic and ask for their full name and date of birth.",
        })
        await task.queue_frames([LLMMessagesFrame(messages)])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        await task.queue_frames([EndFrame()])

    runner = PipelineRunner()
    await runner.run(task)
