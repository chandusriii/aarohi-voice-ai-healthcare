# Aarohi AI — Voice OS for Indian Healthcare

A real-time, voice-first clinic front-desk receptionist and emergency triage prototype built for Indian outpatient clinics.

## What This Prototype Demonstrates (Module 1)
- Live Clinical Intake: Greets callers naturally, collects full name and date of birth, and captures symptoms.
- Sub-Second Emergency Red-Flag Triage: Detects critical symptoms (chest pain, difficulty breathing, heavy bleeding, stroke signs) and immediately escalates to India's 108 emergency helpline + live staff alert.
- Real-Time Slot Checking & Booking: Checks open clinic slots and books confirmed appointments with live dashboard updates.
- Zero-Key Resilience: Starts and runs completely out of the box without requiring .env or paid API keys via a built-in deterministic clinical engine, and upgrades automatically to Groq LLM (openai/gpt-oss-120b) when GROQ_API_KEY is provided.

## Product Roadmap (Full Healthcare Voice Suite)
1. Multilingual Voice (20+ Indian Languages): Seamless mid-call code-switching across Telugu, Hindi, Tamil, Kannada, Marathi, Bengali, and English.
2. Automated Insurance & Billing Verification: Pre-visit policy ID capture, context-aware turn detection for long IDs, and payer claim status verification.
3. Ambient Clinical Scribe: Live speaker-diarized doctor-patient conversation capture that structures symptoms, Indian drug brand/generic names, and dosages into EHR-ready medical notes.

## Quick Start (Docker Compose)

1. Start the application (no .env file required):
   docker compose up --build

2. Open the live app:
   Visit http://localhost:3000 in Chrome or Edge.

3. (Optional) To enable live LLM tool-calling, copy .env.example to .env and add your GROQ_API_KEY.
