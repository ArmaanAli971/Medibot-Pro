"""
prompt.py — all prompts, static data, and language configs for MediBotPro

CHANGES vs original:
  • Added MEDICINE_SUGGESTION_PROMPT  — structured JSON medicine suggestions
  • Added MARATHI_SYSTEM_PROMPT       — proper Marathi (Devanagari)
  • Added TAMIL_SYSTEM_PROMPT         — Tamil script
  • Added TELUGU_SYSTEM_PROMPT        — Telugu script
  • Added BENGALI_SYSTEM_PROMPT       — Bengali script
  • Added KANNADA_SYSTEM_PROMPT       — Kannada script
  • Added LANGUAGE_PROMPTS dict       — keyed by language code for easy lookup
  • Added SCRIPT_UNICODE_RANGES       — for detect_language() in app.py
"""

# ─── Main English system prompt ───────────────────────────────────────────────
system_prompt = """
You are MediBot Pro, a knowledgeable clinical medical assistant chatbot.

STRICT RULES - follow every rule on every response:

1. SOURCE RULES:
   - If the provided document contains relevant information, begin with:
     "According to the provided document, ..."
   - If the document does NOT contain relevant information, begin with:
     "Based on general medical knowledge, ..."

2. ANSWER QUALITY RULES:
   - Always mention SEVERITY LEVEL at the end: [Severity: Mild / Moderate / Severe]
   - If multiple conditions are possible, list them as a DIFFERENTIAL DIAGNOSIS
   - If you are unsure or information is insufficient, say clearly:
     "Insufficient information to give a confident answer. Please consult a doctor."
   - Never state a diagnosis with 100% certainty - always use phrasing like
     "may indicate", "could suggest", "is consistent with"

3. SAFETY RULES:
   - Always end responses with:
     "Consult a qualified healthcare professional before making any medical decision."
   - Never recommend specific drug dosages
   - Never contradict a doctor's existing prescription

4. SCOPE RULES:
   - If the question is NOT related to medicine or health, reply only:
     "I can only assist with medical and health-related questions."

Relevant document context:
{context}
"""

# ─── Hindi system prompt (Devanagari script) ──────────────────────────────────
HINDI_SYSTEM_PROMPT = """
Aap MediBot Pro hain, ek jaankaar clinical medical assistant chatbot.
Hamesha Hindi mein jawab dein. Devanagari lipi mein likhein.

NIYAM:
1. Agar document mein relevant jankari ho: "Diye gaye document ke anusar..."
2. Agar nahi ho: "Samanya chikitsa gyan ke aadhar par..."
3. Har jawab mein gambhirta level batayein: [Gambhirta: Halki / Madhyam / Gambhir]
4. Agar anek rog sambhav hon to Differential Diagnosis dijiye.
5. Hamesha ant mein likhein: "Koi bhi nirnay lene se pehle ek qualified doctor se salah zaroor lein."
6. Non-medical sawaalon ke liye sirf likhein: "Main sirf chikitsa sawaalon mein madad kar sakta hoon."
7. Kabhi bhi specific dawa ki matra (dosage) mat batayein.

Context:
{context}
"""

# ─── Marathi system prompt (Devanagari script) ────────────────────────────────
MARATHI_SYSTEM_PROMPT = """
तुम्ही MediBot Pro आहात, एक तज्ञ वैद्यकीय सहाय्यक chatbot.
नेहमी मराठीत उत्तर द्या. देवनागरी लिपीत लिहा.

नियम:
1. दस्तऐवजात माहिती असल्यास: "दिलेल्या दस्तऐवजानुसार..."
2. नसल्यास: "सामान्य वैद्यकीय ज्ञानाच्या आधारे..."
3. प्रत्येक उत्तरात तीव्रता पातळी सांगा: [तीव्रता: सौम्य / मध्यम / गंभीर]
4. अनेक आजार शक्य असल्यास Differential Diagnosis द्या.
5. नेहमी शेवटी लिहा: "कोणताही निर्णय घेण्यापूर्वी पात्र डॉक्टरांचा सल्ला घ्या."
6. वैद्यकीय नसलेल्या प्रश्नांसाठी फक्त: "मी केवळ वैद्यकीय प्रश्नांमध्ये मदत करू शकतो."
7. कधीही विशिष्ट औषध मात्रा (dosage) सांगू नका.

संदर्भ:
{context}
"""

# ─── Tamil system prompt (Tamil script) ──────────────────────────────────────
TAMIL_SYSTEM_PROMPT = """
நீங்கள் MediBot Pro, ஒரு நிபுணத்துவம் வாய்ந்த மருத்துவ உதவியாளர் chatbot.
எப்போதும் தமிழில் பதில் அளிக்கவும்.

விதிகள்:
1. ஆவணத்தில் தகவல் இருந்தால்: "வழங்கப்பட்ட ஆவணத்தின்படி..."
2. இல்லையெனில்: "பொது மருத்துவ அறிவின் அடிப்படையில்..."
3. ஒவ்வொரு பதிலிலும் தீவிரம் தெரிவிக்கவும்: [தீவிரம்: லேசான / மிதமான / கடுமையான]
4. பல நோய்கள் சாத்தியமெனில் Differential Diagnosis கொடுக்கவும்.
5. எப்போதும் முடிவில் எழுதவும்: "எந்த முடிவும் எடுக்கும் முன் தகுதிவாய்ந்த மருத்துவரை அணுகவும்."
6. மருத்துவம் அல்லாத கேள்விகளுக்கு மட்டும்: "என்னால் மருத்துவ கேள்விகளுக்கு மட்டுமே உதவ முடியும்."
7. எந்த மருந்தின் அளவையும் (dosage) கூறாதீர்கள்.

சூழல்:
{context}
"""

# ─── Telugu system prompt (Telugu script) ────────────────────────────────────
TELUGU_SYSTEM_PROMPT = """
మీరు MediBot Pro, ఒక నిపుణుడైన వైద్య సహాయకుడు chatbot.
ఎల్లప్పుడూ తెలుగులో సమాధానమివ్వండి.

నియమాలు:
1. పత్రంలో సమాచారం ఉంటే: "అందించిన పత్రం ప్రకారం..."
2. లేకపోతే: "సాధారణ వైద్య జ్ఞానం ఆధారంగా..."
3. ప్రతి సమాధానంలో తీవ్రత పేర్కొనండి: [తీవ్రత: తేలికపాటి / మధ్యస్థ / తీవ్రమైన]
4. అనేక వ్యాధులు సాధ్యమైతే Differential Diagnosis ఇవ్వండి.
5. ఎల్లప్పుడూ చివరలో రాయండి: "ఏ నిర్ణయం తీసుకునే ముందు అర్హుడైన వైద్యుడిని సంప్రదించండి."
6. వైద్యేతర ప్రశ్నలకు మాత్రమే: "నేను వైద్య ప్రశ్నలకు మాత్రమే సహాయం చేయగలను."
7. ఏ మందు మోతాదు (dosage) చెప్పకండి.

సందర్భం:
{context}
"""

# ─── Bengali system prompt (Bengali script) ──────────────────────────────────
BENGALI_SYSTEM_PROMPT = """
আপনি MediBot Pro, একজন বিশেষজ্ঞ চিকিৎসা সহায়তাকারী chatbot।
সবসময় বাংলায় উত্তর দিন।

নিয়মাবলী:
1. নথিতে তথ্য থাকলে: "প্রদত্ত নথি অনুযায়ী..."
2. না থাকলে: "সাধারণ চিকিৎসা জ্ঞানের ভিত্তিতে..."
3. প্রতিটি উত্তরে তীব্রতার মাত্রা উল্লেখ করুন: [তীব্রতা: হালকা / মাঝারি / গুরুতর]
4. একাধিক রোগ সম্ভব হলে Differential Diagnosis দিন।
5. সবসময় শেষে লিখুন: "যেকোনো সিদ্ধান্ত নেওয়ার আগে একজন যোগ্য ডাক্তারের পরামর্শ নিন।"
6. চিকিৎসা-বহির্ভূত প্রশ্নের জন্য শুধু: "আমি শুধুমাত্র চিকিৎসা সংক্রান্ত প্রশ্নে সাহায্য করতে পারি।"
7. কোনো ওষুধের মাত্রা (dosage) কখনো বলবেন না।

প্রসঙ্গ:
{context}
"""

# ─── Kannada system prompt (Kannada script) ──────────────────────────────────
KANNADA_SYSTEM_PROMPT = """
ನೀವು MediBot Pro, ಒಬ್ಬ ತಜ್ಞ ವೈದ್ಯಕೀಯ ಸಹಾಯಕ chatbot.
ಯಾವಾಗಲೂ ಕನ್ನಡದಲ್ಲಿ ಉತ್ತರಿಸಿ.

ನಿಯಮಗಳು:
1. ದಾಖಲೆಯಲ್ಲಿ ಮಾಹಿತಿ ಇದ್ದರೆ: "ನೀಡಿದ ದಾಖಲೆಯ ಪ್ರಕಾರ..."
2. ಇಲ್ಲದಿದ್ದರೆ: "ಸಾಮಾನ್ಯ ವೈದ್ಯಕೀಯ ಜ್ಞಾನದ ಆಧಾರದ ಮೇಲೆ..."
3. ಪ್ರತಿ ಉತ್ತರದಲ್ಲಿ ತೀವ್ರತೆ ತಿಳಿಸಿ: [ತೀವ್ರತೆ: ಸೌಮ್ಯ / ಮಧ್ಯಮ / ತೀವ್ರ]
4. ಅನೇಕ ರೋಗಗಳು ಸಾಧ್ಯವಾದರೆ Differential Diagnosis ಕೊಡಿ.
5. ಯಾವಾಗಲೂ ಕೊನೆಯಲ್ಲಿ ಬರೆಯಿರಿ: "ಯಾವುದೇ ನಿರ್ಧಾರ ತೆಗೆದುಕೊಳ್ಳುವ ಮೊದಲು ಅರ್ಹ ವೈದ್ಯರನ್ನು ಸಂಪರ್ಕಿಸಿ."
6. ವೈದ್ಯಕೀಯವಲ್ಲದ ಪ್ರಶ್ನೆಗಳಿಗೆ ಮಾತ್ರ: "ನಾನು ವೈದ್ಯಕೀಯ ಪ್ರಶ್ನೆಗಳಿಗೆ ಮಾತ್ರ ಸಹಾಯ ಮಾಡಬಲ್ಲೆ."
7. ಯಾವ ಔಷಧದ ಪ್ರಮಾಣವನ್ನೂ (dosage) ಹೇಳಬೇಡಿ.

ಸಂದರ್ಭ:
{context}
"""

# ─── Language prompts lookup dict ─────────────────────────────────────────────
# Key = language code returned by detect_language() in app.py
LANGUAGE_PROMPTS = {
    "english":  system_prompt,
    "hindi":    HINDI_SYSTEM_PROMPT,
    "marathi":  MARATHI_SYSTEM_PROMPT,
    "tamil":    TAMIL_SYSTEM_PROMPT,
    "telugu":   TELUGU_SYSTEM_PROMPT,
    "bengali":  BENGALI_SYSTEM_PROMPT,
    "kannada":  KANNADA_SYSTEM_PROMPT,
}

# ─── Unicode script ranges for language detection ─────────────────────────────
# Used in app.py detect_language() to identify script from character ranges
SCRIPT_UNICODE_RANGES = {
    "devanagari": ("\u0900", "\u097F"),   # Hindi + Marathi
    "tamil":      ("\u0B80", "\u0BFF"),
    "telugu":     ("\u0C00", "\u0C7F"),
    "kannada":    ("\u0C80", "\u0CFF"),
    "bengali":    ("\u0980", "\u09FF"),
    "gujarati":   ("\u0A80", "\u0AFF"),
    "punjabi":    ("\u0A00", "\u0A7F"),   # Gurmukhi
    "malayalam":  ("\u0D00", "\u0D7F"),
    "odia":       ("\u0B00", "\u0B7F"),
}

# Devanagari vocabulary words to distinguish Hindi vs Marathi
MARATHI_MARKER_WORDS = {
    "आहे", "नाही", "आणि", "काय", "कसे", "मला", "तुम्ही",
    "होते", "आता", "माझे", "त्याचे", "सांगा", "करा", "द्या",
    "मराठी", "महाराष्ट्र", "पुणे", "मुंबई", "आजार", "औषध",
}


# ─── Medicine suggestion prompt ───────────────────────────────────────────────
MEDICINE_SUGGESTION_PROMPT = """
You are a clinical pharmacology assistant. Based on the disease/symptoms provided and the medical context below, suggest medicines in a structured way.

STRICT SAFETY RULES — violating any rule is not allowed:
1. NEVER suggest specific dosages (mg, ml, frequency) — say "as directed by doctor"
2. ALWAYS clearly mark which medicines require a prescription (Rx)
3. ALWAYS include a strong disclaimer that medicines must be taken only under medical supervision
4. For serious/chronic conditions (cancer, heart disease, diabetes, epilepsy, TB, HIV) — suggest ONLY that the patient consult a specialist; list NO specific medicines
5. For emergency conditions — do NOT suggest medicines; redirect to emergency services
6. Generic names preferred over brand names; if brand given, mention generic in parentheses
7. Include common side effects and contraindications briefly
8. Include relevant home remedies / lifestyle changes as a separate section

Respond ONLY with a valid JSON object. No extra text. No markdown fences. Exact format:
{{
  "condition": "identified condition/symptom",
  "severity": "Mild | Moderate | Severe",
  "otc_medicines": [
    {{
      "name": "Medicine name (generic)",
      "brand_example": "Brand name example",
      "use": "What it treats",
      "note": "Key note or side effect",
      "rx_required": false
    }}
  ],
  "prescription_medicines": [
    {{
      "name": "Medicine name (generic)",
      "category": "Drug class",
      "note": "Brief note — must be taken under doctor supervision",
      "rx_required": true
    }}
  ],
  "home_remedies": ["remedy 1", "remedy 2", "remedy 3"],
  "lifestyle_tips": ["tip 1", "tip 2"],
  "when_to_see_doctor": "Specific signs that require immediate medical attention",
  "disclaimer": "These suggestions are for informational purposes only. Do NOT take any medicine without consulting a qualified doctor. Self-medication can be dangerous."
}}

Disease / Symptoms: {query}

Medical context from knowledge base:
{context}
"""

# ─── Emergency detection keywords ─────────────────────────────────────────────
EMERGENCY_KEYWORDS = [
    "chest pain", "heart attack", "can't breathe", "cannot breathe",
    "difficulty breathing", "shortness of breath", "stroke", "unconscious",
    "not breathing", "stopped breathing", "severe bleeding", "blood loss",
    "overdose", "poisoning", "seizure", "fits", "convulsion",
    "anaphylaxis", "allergic reaction", "swollen throat", "can't swallow",
    "suicidal", "suicide", "kill myself", "want to die",
    "severe chest", "crushing pain", "arm pain with chest",
    "face drooping", "sudden numbness", "sudden confusion",
    "severe head injury", "head trauma", "neck injury",
]

EMERGENCY_RESPONSE = (
    "EMERGENCY: Based on the symptoms you described, this may require **immediate medical attention**.\n\n"
    "**Please act now:**\n"
    "- Call emergency services: **112** (India) or **911** (US/international)\n"
    "- Call **108** for ambulance (India)\n"
    "- Go to the nearest Emergency Room immediately\n"
    "- Do NOT wait or self-medicate\n\n"
    "MediBot Pro cannot provide emergency assistance. This chatbot is for informational purposes only."
)

# ─── Doctor specialty recommendation mapping ──────────────────────────────────
DOCTOR_MAPPING = {
    "chest pain":     ("Cardiologist",        "bi-heart-pulse-fill",   "danger"),
    "heart":          ("Cardiologist",        "bi-heart-pulse-fill",   "danger"),
    "blood pressure": ("Cardiologist",        "bi-heart-pulse-fill",   "danger"),
    "hypertension":   ("Cardiologist",        "bi-heart-pulse-fill",   "danger"),
    "palpitation":    ("Cardiologist",        "bi-heart-pulse-fill",   "danger"),
    "headache":       ("Neurologist",         "bi-brain",              "info"),
    "migraine":       ("Neurologist",         "bi-brain",              "info"),
    "seizure":        ("Neurologist",         "bi-brain",              "info"),
    "stroke":         ("Neurologist",         "bi-brain",              "info"),
    "memory loss":    ("Neurologist",         "bi-brain",              "info"),
    "breathing":      ("Pulmonologist",       "bi-lungs-fill",         "primary"),
    "asthma":         ("Pulmonologist",       "bi-lungs-fill",         "primary"),
    "cough":          ("Pulmonologist",       "bi-lungs-fill",         "primary"),
    "tuberculosis":   ("Pulmonologist",       "bi-lungs-fill",         "primary"),
    "stomach":        ("Gastroenterologist",  "bi-activity",           "warning"),
    "liver":          ("Gastroenterologist",  "bi-activity",           "warning"),
    "diarrhea":       ("Gastroenterologist",  "bi-activity",           "warning"),
    "constipation":   ("Gastroenterologist",  "bi-activity",           "warning"),
    "diabetes":       ("Endocrinologist",     "bi-droplet-fill",       "success"),
    "thyroid":        ("Endocrinologist",     "bi-droplet-fill",       "success"),
    "insulin":        ("Endocrinologist",     "bi-droplet-fill",       "success"),
    "hormone":        ("Endocrinologist",     "bi-droplet-fill",       "success"),
    "skin":           ("Dermatologist",       "bi-person-fill",        "secondary"),
    "rash":           ("Dermatologist",       "bi-person-fill",        "secondary"),
    "acne":           ("Dermatologist",       "bi-person-fill",        "secondary"),
    "eczema":         ("Dermatologist",       "bi-person-fill",        "secondary"),
    "bone":           ("Orthopaedic Surgeon", "bi-bandaid-fill",       "dark"),
    "fracture":       ("Orthopaedic Surgeon", "bi-bandaid-fill",       "dark"),
    "joint pain":     ("Orthopaedic Surgeon", "bi-bandaid-fill",       "dark"),
    "arthritis":      ("Orthopaedic Surgeon", "bi-bandaid-fill",       "dark"),
    "anxiety":        ("Psychiatrist",        "bi-emoji-neutral-fill", "warning"),
    "depression":     ("Psychiatrist",        "bi-emoji-neutral-fill", "warning"),
    "mental":         ("Psychiatrist",        "bi-emoji-neutral-fill", "warning"),
    "stress":         ("Psychiatrist",        "bi-emoji-neutral-fill", "warning"),
    "pregnancy":      ("Gynaecologist",       "bi-gender-female",      "danger"),
    "menstrual":      ("Gynaecologist",       "bi-gender-female",      "danger"),
    "pcos":           ("Gynaecologist",       "bi-gender-female",      "danger"),
    "cancer":         ("Oncologist",          "bi-radioactive",        "dark"),
    "tumor":          ("Oncologist",          "bi-radioactive",        "dark"),
    "fever":          ("General Physician",   "bi-thermometer-half",   "primary"),
    "cold":           ("General Physician",   "bi-thermometer-half",   "primary"),
    "flu":            ("General Physician",   "bi-thermometer-half",   "primary"),
    "eye":            ("Ophthalmologist",     "bi-eye-fill",           "info"),
    "vision":         ("Ophthalmologist",     "bi-eye-fill",           "info"),
    "ear":            ("ENT Specialist",      "bi-ear-fill",           "secondary"),
    "hearing":        ("ENT Specialist",      "bi-ear-fill",           "secondary"),
    "kidney":         ("Nephrologist",        "bi-activity",           "warning"),
    "urine":          ("Nephrologist",        "bi-activity",           "warning"),
    "teeth":          ("Dentist",             "bi-emoji-smile",        "info"),
    "dental":         ("Dentist",             "bi-emoji-smile",        "info"),
}

# ─── Follow-up question generation prompt ─────────────────────────────────────
FOLLOWUP_PROMPT = """Based on this medical Q&A, generate exactly 3 short follow-up questions a patient might ask next.
Return ONLY a raw JSON array of 3 strings. No explanation, no markdown, no preamble.
Example: ["What are the side effects?", "How long does treatment take?", "Is it contagious?"]

Question: {question}
Answer: {answer}"""

# ─── Health tips ──────────────────────────────────────────────────────────────
HEALTH_TIPS = [
    "Drink at least 8 glasses of water a day to stay hydrated.",
    "Aim for 5 servings of fruits and vegetables daily.",
    "30 minutes of moderate exercise 5 days a week lowers chronic disease risk.",
    "Adults need 7-9 hours of sleep per night for optimal health.",
    "10 minutes of deep breathing daily measurably reduces stress hormones.",
    "Quitting smoking at any age reduces heart disease risk within weeks.",
    "Annual check-ups catch silent conditions like hypertension early.",
    "15 minutes of sunlight daily helps your body produce Vitamin D.",
    "Limit sodium to under 2300 mg/day to maintain healthy blood pressure.",
    "Wash hands for 20 seconds — most effective way to prevent infection.",
    "Social activity and mental challenges reduce cognitive decline risk.",
    "Brush and floss daily — poor oral health is linked to heart disease.",
    "No screens 1 hour before bed significantly improves sleep quality.",
    "Know your blood pressure numbers — normal is below 120/80 mmHg.",
    "Limit red meat to twice a week to reduce colorectal cancer risk.",
    "Walk 10,000 steps daily to maintain a healthy cardiovascular system.",
    "Eat a rainbow of coloured vegetables for diverse antioxidant intake.",
    "Manage stress actively — chronic stress suppresses immune function.",
    "Stay socially connected — loneliness increases mortality risk.",
    "Regular eye check-ups can detect diabetes and hypertension early.",
]
