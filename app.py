"""
MediBotPro - Flask backend  (v3 — fully merged)

New in this version:
  • detect_language()     — Unicode-based detection for 7 Indian scripts
  • /suggest_medicines    — RAG-grounded structured medicine suggestions
  • /nearby_hospitals     — filter, travel time, WhatsApp share, beds, website
  • /ambulance_sos        — SOS broadcast URL builder
  • /first_aid_tip        — instant keyword-matched first-aid steps
  • Multi-language chains — builds separate RAG chain per supported language
"""

import os, json, base64, random, logging, math, urllib.parse
import requests as http_requests

from flask import Flask, render_template, jsonify, request, Response, session, stream_with_context
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from langchain_pinecone import PineconeVectorStore
from langchain_openai import ChatOpenAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv
from openai import OpenAI

from src.helper import download_hugging_face_embeddings
from src.prompt import (
    LANGUAGE_PROMPTS, SCRIPT_UNICODE_RANGES, MARATHI_MARKER_WORDS,
    HEALTH_TIPS, EMERGENCY_KEYWORDS, EMERGENCY_RESPONSE,
    DOCTOR_MAPPING, FOLLOWUP_PROMPT, MEDICINE_SUGGESTION_PROMPT,
)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Env ───────────────────────────────────────────────────────────────────────
load_dotenv()
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
OPENAI_API_KEY   = os.getenv("OPENAI_API_KEY", "")
SECRET_KEY       = os.getenv("SECRET_KEY", os.urandom(32).hex())
os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
os.environ["OPENAI_API_KEY"]   = OPENAI_API_KEY

TEXT_MODEL   = "openai/gpt-3.5-turbo"
VISION_MODEL = "openai/gpt-4o-mini"
INDEX_NAME   = "medibot"

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = SECRET_KEY

limiter = Limiter(
    get_remote_address, app=app,
    default_limits=["200 per day", "60 per hour"],
    storage_uri="memory://"
)

# ── AI models + vector store ──────────────────────────────────────────────────
logger.info("Loading HuggingFace embeddings ...")
embeddings = download_hugging_face_embeddings()

logger.info("Connecting to Pinecone index '%s' ...", INDEX_NAME)
docsearch = PineconeVectorStore.from_existing_index(index_name=INDEX_NAME, embedding=embeddings)
retriever = docsearch.as_retriever(search_type="similarity", search_kwargs={"k": 6})

llm = ChatOpenAI(
    model=TEXT_MODEL, temperature=0.4, max_tokens=600,
    api_key=OPENAI_API_KEY,
    base_url="https://openrouter.ai/api/v1",
    streaming=True,
)
llm_sync = ChatOpenAI(
    model=TEXT_MODEL, temperature=0.3, max_tokens=400,
    api_key=OPENAI_API_KEY,
    base_url="https://openrouter.ai/api/v1",
    streaming=False,
)
vision_client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=OPENAI_API_KEY)


# ── Build one RAG chain per supported language ────────────────────────────────
def build_chain(lang: str):
    prompt_text = LANGUAGE_PROMPTS.get(lang, LANGUAGE_PROMPTS["english"])
    template = ChatPromptTemplate.from_messages([
        ("system", prompt_text),
        MessagesPlaceholder("chat_history", optional=True),
        ("human", "{input}"),
    ])
    qa   = create_stuff_documents_chain(llm, template)
    return create_retrieval_chain(retriever, qa)


LANG_CHAINS = {lang: build_chain(lang) for lang in LANGUAGE_PROMPTS}


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_chat_history():
    history = []
    for turn in session.get("chat_history", []):
        history.append(HumanMessage(content=turn["human"]))
        history.append(AIMessage(content=turn["ai"]))
    return history


def save_turn(human: str, ai: str):
    turns = session.get("chat_history", [])
    turns.append({"human": human, "ai": ai})
    session["chat_history"] = turns[-6:]
    ctx = session.get("patient_context", [])
    stop = {"what", "when", "where", "which", "about", "does", "have", "this", "that"}
    ctx.extend(w for w in human.lower().split() if len(w) > 4 and w not in stop)
    session["patient_context"] = list(dict.fromkeys(ctx))[-15:]


def check_emergency(msg: str) -> bool:
    return any(kw in msg.lower() for kw in EMERGENCY_KEYWORDS)


def get_doctor_recommendation(msg: str):
    msg_lower = msg.lower()
    for keyword, (specialist, icon, color) in DOCTOR_MAPPING.items():
        if keyword in msg_lower:
            return {"specialist": specialist, "icon": icon, "color": color}
    return None


def detect_language(msg: str) -> str:
    """
    Detect language from Unicode script ranges.
    Distinguishes Hindi vs Marathi via vocabulary markers.
    Falls back to 'english' if no Indian script detected.
    """
    script_counts = {lang: 0 for lang in SCRIPT_UNICODE_RANGES}
    for char in msg:
        for script, (lo, hi) in SCRIPT_UNICODE_RANGES.items():
            if lo <= char <= hi:
                script_counts[script] += 1
                break

    dominant = max(script_counts, key=script_counts.get)
    if script_counts[dominant] == 0:
        return "english"

    if dominant == "devanagari":
        # Distinguish Marathi from Hindi by vocabulary
        words = set(msg.split())
        if words & MARATHI_MARKER_WORDS:
            return "marathi"
        return "hindi"

    SCRIPT_TO_LANG = {
        "tamil":     "tamil",
        "telugu":    "telugu",
        "kannada":   "kannada",
        "bengali":   "bengali",
        "gujarati":  "english",   # no Gujarat prompt yet → fall back to English
        "punjabi":   "english",
        "malayalam": "english",
        "odia":      "english",
    }
    return SCRIPT_TO_LANG.get(dominant, "english")


def extract_sources(docs) -> list:
    sources = []
    for doc in docs:
        meta   = doc.metadata or {}
        source = meta.get("source", "")
        page   = meta.get("page", "")
        topic  = meta.get("topic", "")
        if source:
            label = os.path.basename(source)
            if page != "":
                label += f" p.{int(page)+1}"
            if topic and topic != "general":
                label += f" [{topic}]"
            if label not in sources:
                sources.append(label)
    return sources


def get_confidence(msg: str) -> dict:
    try:
        results = docsearch.similarity_search_with_relevance_scores(msg, k=3)
        if not results:
            return {"score": 0.0, "label": "Low", "color": "danger"}
        avg = round(sum(s for _, s in results) / len(results), 2)
        if avg >= 0.65:
            return {"score": avg, "label": "High",   "color": "success"}
        elif avg >= 0.45:
            return {"score": avg, "label": "Medium", "color": "warning"}
        else:
            return {"score": avg, "label": "Low",    "color": "danger"}
    except Exception:
        return {"score": 0.0, "label": "Unknown", "color": "secondary"}


def generate_followups(question: str, answer: str) -> list:
    try:
        prompt = FOLLOWUP_PROMPT.format(question=question, answer=answer[:400])
        result = llm_sync.invoke(prompt)
        text   = result.content.strip().replace("```json", "").replace("```", "").strip()
        return json.loads(text)
    except Exception:
        return []


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


# ── First-aid lookup table ────────────────────────────────────────────────────
FIRST_AID_TIPS = {
    "chest pain": (
        "chest pain / possible heart attack",
        ["Sit or lie down — do not exert yourself",
         "Loosen tight clothing around chest and neck",
         "Chew one aspirin (325 mg) if not allergic and available",
         "Do NOT drive yourself — call 108 / 112 immediately",
         "If unconscious and not breathing: start CPR (30 compressions, 2 breaths)"]
    ),
    "heart attack": (
        "possible heart attack",
        ["Keep the person calm and seated or lying down",
         "Chew aspirin (325 mg) if available and not allergic",
         "Loosen clothing; monitor breathing",
         "Call 112 / 108 immediately — do not wait",
         "If cardiac arrest: begin CPR until ambulance arrives"]
    ),
    "not breathing": (
        "breathing emergency / respiratory arrest",
        ["Tilt head back, lift chin to open airway",
         "Look, listen, feel for breath (10 seconds)",
         "Give 2 rescue breaths if trained",
         "Start chest compressions: 30 pumps at 100–120/min",
         "Continue CPR until emergency services arrive"]
    ),
    "seizure": (
        "seizure / convulsion",
        ["Move sharp or hard objects away from the person",
         "Lay person on their side (recovery position)",
         "Do NOT restrain them or put anything in their mouth",
         "Time the seizure — call 112 if it lasts more than 5 minutes",
         "Stay calm and stay with them until fully conscious"]
    ),
    "stroke": (
        "possible stroke — act FAST",
        ["Face: Ask them to smile — is one side drooping?",
         "Arms: Ask to raise both arms — does one drift down?",
         "Speech: Ask to repeat a sentence — is it slurred?",
         "Time: Call 112 IMMEDIATELY — every minute of delay matters",
         "Note the exact time symptoms started"]
    ),
    "severe bleeding": (
        "severe bleeding / haemorrhage",
        ["Apply firm direct pressure with a clean cloth or bandage",
         "Do NOT remove the cloth — add more on top if soaked",
         "Elevate the injured limb above heart level if possible",
         "Apply a tourniquet above wound only if life-threatening",
         "Call 112 immediately and keep the person warm and still"]
    ),
    "unconscious": (
        "unconscious person",
        ["Tap shoulders firmly and shout — check for response",
         "Call 112 immediately",
         "Check for breathing — tilt head back, lift chin",
         "If breathing: place in recovery position (on side)",
         "If not breathing: begin CPR — 30 compressions to 2 breaths"]
    ),
    "overdose": (
        "suspected overdose / poisoning",
        ["Do NOT induce vomiting",
         "Keep the person awake and on their side",
         "Bring the medicine/substance container to the hospital",
         "Call 112 or Poison Helpline: 1800-116-117 (India toll-free)",
         "Monitor breathing closely until help arrives"]
    ),
    "anaphylaxis": (
        "severe allergic reaction / anaphylaxis",
        ["Inject epinephrine (EpiPen) into outer thigh if available",
         "Call 112 immediately",
         "Lay person flat and raise legs (unless breathing is difficult)",
         "A second EpiPen dose may be needed after 5–15 minutes",
         "Do NOT rely on antihistamines — epinephrine is first-line only"]
    ),
    "suicidal": (
        "mental health crisis",
        ["Stay calm and stay with the person — do not leave them alone",
         "Listen without judgment — do not dismiss their feelings",
         "Remove access to potential means of harm if safe to do so",
         "Call iCall (India): 9152987821 or Vandrevala Foundation: 1860-2662-345",
         "Call 112 if there is immediate danger to life"]
    ),
}

# Conditions too serious for medicine suggestions — redirect to specialist only
SERIOUS_CONDITIONS = {
    "cancer", "tumor", "hiv", "aids", "tuberculosis", "tb", "epilepsy",
    "heart failure", "cardiac arrest", "kidney failure", "renal failure",
    "liver failure", "hepatitis", "cirrhosis", "leukaemia", "lymphoma",
    "multiple sclerosis", "parkinson", "alzheimer", "schizophrenia",
    "bipolar", "psychosis",
}


# ════════════════════════════════════════════════════════════════════════════
# Routes
# ════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template("chat.html")


@app.route("/health")
def health():
    pinecone_ok = "ok"
    try:
        docsearch.similarity_search("test", k=1)
    except Exception as e:
        pinecone_ok = f"error: {str(e)[:60]}"
    return jsonify({
        "status":          "ok" if pinecone_ok == "ok" else "degraded",
        "pinecone":        pinecone_ok,
        "llm":             "ok",
        "model":           TEXT_MODEL,
        "index":           INDEX_NAME,
        "patient_context": session.get("patient_context", []),
    })


# ── /suggest_medicines ────────────────────────────────────────────────────────
@app.route("/suggest_medicines", methods=["POST"])
@limiter.limit("15 per minute")
def suggest_medicines():
    """
    POST JSON: { query: str }
    Returns structured medicine suggestions grounded in RAG context.
    Strict safety: no dosages, always requires doctor consultation.
    Serious/chronic conditions return specialist-only advice.
    """
    try:
        data  = request.get_json(force=True) or {}
        query = data.get("query", "").strip()

        if not query:
            return jsonify({"error": "Empty query"}), 400

        # Block emergency queries
        if check_emergency(query):
            return jsonify({
                "error": "Emergency detected — please call 112 or 108 immediately.",
                "emergency": True
            }), 400

        # Block serious conditions — return specialist redirect only
        query_lower = query.lower()
        for serious in SERIOUS_CONDITIONS:
            if serious in query_lower:
                return jsonify({
                    "serious": True,
                    "condition": serious,
                    "message": (
                        f"Medicine suggestions are not provided for '{serious}' as this condition "
                        f"requires specialist management. Please consult a specialist immediately. "
                        f"Self-medication for this condition can be life-threatening."
                    )
                })

        # Retrieve medical context via RAG
        docs = docsearch.similarity_search(query, k=5)
        context = "\n\n".join(d.page_content for d in docs)

        # Build medicine suggestion prompt
        prompt = MEDICINE_SUGGESTION_PROMPT.format(query=query, context=context[:3000])

        result = llm_sync.invoke(prompt)
        raw    = result.content.strip().replace("```json", "").replace("```", "").strip()

        # Parse JSON response
        try:
            medicines = json.loads(raw)
        except json.JSONDecodeError:
            # Try to extract JSON object from response
            import re
            match = re.search(r'\{.*\}', raw, re.DOTALL)
            if match:
                medicines = json.loads(match.group())
            else:
                return jsonify({"error": "Could not parse medicine data. Please try again."}), 500

        return jsonify(medicines)

    except Exception as exc:
        logger.exception("Error in /suggest_medicines")
        return jsonify({"error": str(exc)}), 500


# ── /nearby_hospitals ─────────────────────────────────────────────────────────
@app.route("/nearby_hospitals", methods=["POST"])
@limiter.limit("15 per minute")
def nearby_hospitals():
    """
    POST JSON: { lat, lon, radius_km (default 5, max 20), filter (default "all") }
    filter: "all" | "hospital" | "clinic" | "pharmacy" | "emergency"
    Uses OpenStreetMap Overpass API — no API key required.
    """
    try:
        data      = request.get_json(force=True) or {}
        lat       = float(data.get("lat", 0))
        lon       = float(data.get("lon", 0))
        radius_km = min(int(data.get("radius_km", 5)), 20)
        filt      = data.get("filter", "all")

        if not (-90 <= lat <= 90) or not (-180 <= lon <= 180):
            return jsonify({"error": "Invalid coordinates"}), 400

        radius_m = radius_km * 1000

        if filt == "hospital":
            amenity_regex = "hospital"
        elif filt == "clinic":
            amenity_regex = "clinic|doctors"
        elif filt == "pharmacy":
            amenity_regex = "pharmacy"
        else:
            amenity_regex = "hospital|clinic|doctors|pharmacy"

        overpass_query = f"""
        [out:json][timeout:12];
        (
          node["amenity"~"{amenity_regex}"]["name"](around:{radius_m},{lat},{lon});
          way["amenity"~"{amenity_regex}"]["name"](around:{radius_m},{lat},{lon});
        );
        out center tags;
        """

        resp = http_requests.post(
            "https://overpass-api.de/api/interpreter",
            data={"data": overpass_query},
            timeout=14,
            headers={"User-Agent": "MediBotPro/3.0 (medical assistant app)"}
        )
        resp.raise_for_status()
        osm_data = resp.json()

        hospitals = []
        for element in osm_data.get("elements", []):
            tags = element.get("tags", {})
            if element["type"] == "node":
                el_lat, el_lon = element.get("lat"), element.get("lon")
            else:
                center = element.get("center", {})
                el_lat, el_lon = center.get("lat"), center.get("lon")
            if el_lat is None or el_lon is None:
                continue

            name      = tags.get("name") or tags.get("name:en") or "Unnamed Facility"
            amenity   = tags.get("amenity", "hospital")
            phone     = (tags.get("phone") or tags.get("contact:phone") or tags.get("contact:mobile") or "")
            address   = ", ".join(filter(None, [
                tags.get("addr:housenumber", ""), tags.get("addr:street", ""),
                tags.get("addr:suburb", ""),      tags.get("addr:city", ""),
            ])) or tags.get("addr:full", "")
            emergency = tags.get("emergency", "")
            website   = tags.get("website") or tags.get("contact:website") or ""
            beds      = tags.get("beds") or tags.get("capacity:beds") or ""
            opening   = tags.get("opening_hours", "")

            if filt == "emergency" and emergency != "yes":
                continue

            dist_km   = haversine_km(lat, lon, el_lat, el_lon)
            walk_min  = round((dist_km / 5.0)  * 60)
            drive_min = round((dist_km / 30.0) * 60)

            if amenity == "hospital":
                icon, type_label, color = "bi-hospital-fill", "Hospital", "danger"
            elif amenity in ("clinic", "doctors"):
                icon, type_label, color = "bi-bandaid-fill", "Clinic / Doctor", "warning"
            elif amenity == "pharmacy":
                icon, type_label, color = "bi-capsule", "Pharmacy", "success"
            else:
                icon, type_label, color = "bi-plus-circle-fill", "Medical Facility", "secondary"

            maps_url = f"https://www.google.com/maps/search/?api=1&query={el_lat},{el_lon}"
            wa_msg   = (f"EMERGENCY: I need help. Nearest hospital: *{name}* "
                        f"({dist_km} km away). Directions: {maps_url} "
                        f"My location: https://maps.google.com/?q={lat},{lon}")

            hospitals.append({
                "name": name, "type": type_label, "icon": icon, "color": color,
                "lat": round(el_lat, 6), "lon": round(el_lon, 6),
                "dist_km": round(dist_km, 2), "walk_min": walk_min, "drive_min": drive_min,
                "phone": phone, "address": address, "emergency": emergency == "yes",
                "website": website, "beds": beds, "opening_hours": opening,
                "maps_url": maps_url,
                "whatsapp_url": "https://wa.me/?text=" + urllib.parse.quote(wa_msg),
            })

        hospitals.sort(key=lambda h: h["dist_km"])
        return jsonify({
            "hospitals": hospitals[:10], "user_lat": lat, "user_lon": lon,
            "radius_km": radius_km, "filter": filt, "count": len(hospitals[:10]),
        })

    except http_requests.Timeout:
        return jsonify({"error": "Hospital search timed out. Please try again."}), 504
    except http_requests.RequestException as exc:
        logger.exception("Overpass API error")
        return jsonify({"error": f"Could not reach map service: {str(exc)[:80]}"}), 502
    except Exception as exc:
        logger.exception("Error in /nearby_hospitals")
        return jsonify({"error": str(exc)}), 500


# ── /ambulance_sos ────────────────────────────────────────────────────────────
@app.route("/ambulance_sos", methods=["POST"])
@limiter.limit("5 per minute")
def ambulance_sos():
    try:
        data     = request.get_json(force=True) or {}
        lat      = float(data.get("lat", 0))
        lon      = float(data.get("lon", 0))
        name     = (data.get("name") or "Patient").strip()[:60] or "Patient"
        maps_url = f"https://www.google.com/maps?q={lat},{lon}"
        msg = (f"🚨 MEDICAL EMERGENCY — Please help!\nName: {name}\n"
               f"Location: {maps_url}\nCall 112 (India) or 108 (Ambulance)")
        return jsonify({
            "maps_url":      maps_url,
            "whatsapp_url":  "https://wa.me/?text=" + urllib.parse.quote(msg),
            "sms_url":       "sms:108?body=" + urllib.parse.quote(f"AMBULANCE NEEDED: {maps_url}"),
            "coords":        {"lat": lat, "lon": lon},
            "emergency_nos": {"india": "112", "ambulance": "108", "intl": "911"},
        })
    except Exception as exc:
        logger.exception("Error in /ambulance_sos")
        return jsonify({"error": str(exc)}), 500


# ── /first_aid_tip ────────────────────────────────────────────────────────────
@app.route("/first_aid_tip", methods=["POST"])
@limiter.limit("20 per minute")
def first_aid_tip():
    try:
        data    = request.get_json(force=True) or {}
        keyword = data.get("keyword", "").lower().strip()
        matched = next((k for k in FIRST_AID_TIPS if k in keyword or keyword in k), None)
        if matched:
            label, steps = FIRST_AID_TIPS[matched]
            return jsonify({"found": True, "label": label, "steps": steps})
        return jsonify({"found": False, "steps": []})
    except Exception as exc:
        logger.exception("Error in /first_aid_tip")
        return jsonify({"error": str(exc)}), 500


# ── /get (non-streaming) ──────────────────────────────────────────────────────
@app.route("/get", methods=["POST"])
@limiter.limit("30 per minute")
def chat():
    try:
        msg = request.form.get("msg", "").strip()
        if not msg:
            return jsonify({"error": "Empty message"}), 400

        if check_emergency(msg):
            return jsonify({
                "answer":     EMERGENCY_RESPONSE,
                "sources":    [],
                "emergency":  True,
                "confidence": {"score": 1.0, "label": "Emergency", "color": "danger"},
                "doctor":     {"specialist": "Emergency Medicine",
                               "icon": "bi-hospital-fill", "color": "danger"},
                "followups":  [],
            })

        lang       = detect_language(msg)
        confidence = get_confidence(msg)
        doctor     = get_doctor_recommendation(msg)
        history    = get_chat_history()
        chain      = LANG_CHAINS.get(lang, LANG_CHAINS["english"])

        result    = chain.invoke({"input": msg, "chat_history": history})
        answer    = result.get("answer", "")
        sources   = extract_sources(result.get("context", []))
        followups = generate_followups(msg, answer)
        save_turn(msg, answer)

        return jsonify({
            "answer": answer, "sources": sources, "emergency": False,
            "confidence": confidence, "doctor": doctor,
            "language": lang, "followups": followups,
        })
    except Exception as exc:
        logger.exception("Error in /get")
        return jsonify({"error": str(exc)}), 500


# ── /stream (SSE) ─────────────────────────────────────────────────────────────
@app.route("/stream", methods=["POST"])
@limiter.limit("30 per minute")
def stream_chat():
    msg = request.form.get("msg", "").strip()
    if not msg:
        return jsonify({"error": "Empty message"}), 400

    if check_emergency(msg):
        def _emer():
            yield f"data: {json.dumps({'emergency': True, 'answer': EMERGENCY_RESPONSE})}\n\n"
            yield "data: [DONE]\n\n"
        return Response(stream_with_context(_emer()), mimetype="text/event-stream",
                        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    lang       = detect_language(msg)
    confidence = get_confidence(msg)
    doctor     = get_doctor_recommendation(msg)
    history    = get_chat_history()
    chain      = LANG_CHAINS.get(lang, LANG_CHAINS["english"])

    def generate():
        full_answer = []
        try:
            yield f"data: {json.dumps({'meta': {'confidence': confidence, 'doctor': doctor, 'language': lang}})}\n\n"
            for chunk in chain.stream({"input": msg, "chat_history": history}):
                if "answer" in chunk and chunk["answer"]:
                    token = chunk["answer"]
                    full_answer.append(token)
                    yield f"data: {json.dumps({'token': token})}\n\n"
                if "context" in chunk:
                    yield f"data: {json.dumps({'sources': extract_sources(chunk['context'])})}\n\n"
            complete  = "".join(full_answer)
            save_turn(msg, complete)
            followups = generate_followups(msg, complete)
            yield f"data: {json.dumps({'followups': followups})}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:
            logger.exception("Error in /stream")
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"
            yield "data: [DONE]\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ── /upload_image ─────────────────────────────────────────────────────────────
@app.route("/upload_image", methods=["POST"])
@limiter.limit("10 per minute")
def upload_image():
    try:
        file     = request.files.get("image")
        question = (request.form.get("question") or "").strip()
        mode     = request.form.get("mode", "general")
        if not file:
            return jsonify({"error": "No image provided"}), 400
        content = file.read()
        if not content:
            return jsonify({"error": "Empty image file"}), 400

        data_url = f"data:{file.mimetype or 'image/png'};base64,{base64.b64encode(content).decode()}"

        if mode == "report":
            prompt_text = (
                "You are a medical report analyzer. Analyze this medical report/test result and provide:\n"
                "1. REPORT TYPE: What kind of report is this?\n"
                "2. KEY FINDINGS: List the main values/findings\n"
                "3. NORMAL/ABNORMAL: Which values are outside normal range?\n"
                "4. PLAIN ENGLISH: Explain in simple language a patient would understand\n"
                "5. NEXT STEP: What should the patient do?\n\n"
                "Always end with: 'Please consult your doctor for proper interpretation.'\n"
            )
            if question:
                prompt_text += f"Patient question: {question}"
        else:
            prompt_text = question or "Describe this medical image. Identify any visible conditions or abnormalities."

        completion = vision_client.chat.completions.create(
            model=VISION_MODEL,
            messages=[{"role": "user", "content": [
                {"type": "text",      "text": prompt_text},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]}],
            max_tokens=800, temperature=0.3,
        )
        return jsonify({"answer": completion.choices[0].message.content, "mode": mode})
    except Exception as exc:
        logger.exception("Error in /upload_image")
        return jsonify({"error": str(exc)}), 500


@app.route("/feedback", methods=["POST"])
def feedback():
    try:
        data = request.get_json(force=True) or {}
        logger.info("Feedback: %s | %.80s", data.get("rating"), data.get("message", ""))
        return jsonify({"ok": True})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/health_tip")
def health_tip():
    return jsonify({"tip": random.choice(HEALTH_TIPS)})


@app.route("/clear_memory", methods=["POST"])
def clear_memory():
    session.pop("chat_history", None)
    session.pop("patient_context", None)
    return jsonify({"ok": True})


@app.route("/export_chat")
def export_chat():
    turns = session.get("chat_history", [])
    lines = ["MediBot Pro - Conversation Export\n", "=" * 40 + "\n"]
    for t in turns:
        lines.append(f"\nYou:     {t['human']}\n")
        lines.append(f"MediBot: {t['ai']}\n")
    return Response("".join(lines), mimetype="text/plain",
                    headers={"Content-Disposition": "attachment; filename=medibot_chat.txt"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
