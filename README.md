# MediBot Pro 🏥
### End-to-End Medical RAG Chatbot — Complete Setup Guide

> **Stack:** Python · Flask · LangChain · Pinecone · OpenRouter (GPT-3.5 / GPT-4o-mini) · HuggingFace Embeddings

---

## 📋 Table of Contents

1. [What This Project Does](#1-what-this-project-does)
2. [Architecture Overview](#2-architecture-overview)
3. [Prerequisites — What You Need Before Starting](#3-prerequisites)
4. [Getting Your API Keys](#4-getting-your-api-keys)
5. [Project Setup — Step by Step](#5-project-setup)
6. [Running the App](#6-running-the-app)
7. [Using MediBot Pro](#7-using-medibot-pro)
8. [File Structure Explained](#8-file-structure)
9. [Troubleshooting](#9-troubleshooting)
10. [Deploying to Production](#10-deploying-to-production)
11. [Bug Fixes Applied](#11-bug-fixes-applied)
12. [New Features Added](#12-new-features-added)

---

## 1. What This Project Does

MediBot Pro is a **medical question-answering chatbot** that:

- Reads a medical PDF book and stores it as searchable vector embeddings in Pinecone
- When you ask a medical question, it finds the most relevant chunks from the PDF
- Feeds those chunks to GPT-3.5-Turbo (via OpenRouter) to generate a grounded answer
- Also supports **image upload** — send a medical image (X-ray, rash, pill, etc.) and ask GPT-4o-mini to analyse it
- Remembers your last 6 messages (conversation memory)
- Streams the response token-by-token so you don't wait for the full answer
- Shows which page of the PDF the answer came from (source citations)

---

## 2. Architecture Overview

```
  You (Browser)
      │
      ▼
  Flask App (app.py)
      │
      ├──► Pinecone Vector DB ──► retrieve top-6 relevant PDF chunks
      │         ▲
      │         │ (one-time setup)
      │    store_index.py ──► HuggingFace Embeddings ──► Medical_book.pdf
      │
      ├──► OpenRouter API ──► GPT-3.5-Turbo  (text answers)
      │
      └──► OpenRouter API ──► GPT-4o-mini    (image analysis)
```

**Key services used:**

| Service | What it does | Cost |
|---------|-------------|------|
| **Pinecone** | Stores and searches your PDF as vectors | Free tier available |
| **OpenRouter** | Routes API calls to OpenAI models | Pay-per-token (very cheap) |
| **HuggingFace** | Generates embeddings (runs locally) | Free, no key needed |

---

## 3. Prerequisites

Before you start, make sure you have these installed on your computer:

### Python 3.10 or 3.11

Check your version:
```bash
python --version
```
If you don't have Python, download it from: **https://www.python.org/downloads/**

> ⚠️ During installation on Windows, tick the box **"Add Python to PATH"** before clicking Install.

### Git (optional but recommended)

Download from: **https://git-scm.com/downloads**

### A text editor

Use **VS Code** (free): **https://code.visualstudio.com/**

---

## 4. Getting Your API Keys

You need **two** API keys. Here is exactly how to get each one.

---

### 4.1 — Pinecone API Key

Pinecone is the vector database that stores your PDF content as searchable embeddings.

**Step 1 — Go to the Pinecone website**

Open your browser and go to:
```
https://app.pinecone.io
```

**Step 2 — Create a free account**

- Click **"Sign Up Free"**
- You can sign up with Google, GitHub, or email
- The free "Starter" plan is completely sufficient for this project

**Step 3 — Verify your email**

Check your inbox and click the verification link Pinecone sends you.

**Step 4 — Get your API key**

After logging in:
1. On the left sidebar, click **"API Keys"**
2. You will see a key already created called **"default"**
3. Click the **copy icon** next to it

Your key looks like this:
```
your_api_key
```

> 💡 Keep this key private. Never paste it into a public GitHub repository.

**Step 5 — Note your region**

In the same API Keys section, you'll see your **Environment** listed (e.g., `us-east-1` on AWS). Most new accounts default to AWS us-east-1. The code already uses this — no change needed unless your account shows a different region.

---

### 4.2 — OpenRouter API Key

OpenRouter gives you a single API endpoint to access many AI models including GPT-3.5-Turbo and GPT-4o-mini. It is cheaper and more flexible than going directly to OpenAI.

**Step 1 — Go to OpenRouter**

Open your browser and go to:
```
https://openrouter.ai
```

**Step 2 — Create an account**

- Click **"Sign In"** in the top right
- Sign up with Google or email

**Step 3 — Add credits (required for model access)**

1. After logging in, click your profile icon (top right) → **"Credits"**
2. Click **"Add Credits"**
3. Add a minimum of **$5** — this will last a very long time at the usage rates of this chatbot
   - GPT-3.5-Turbo costs approximately $0.0005 per message
   - GPT-4o-mini costs approximately $0.001 per image analysis

**Step 4 — Get your API key**

1. Click your profile icon (top right) → **"API Keys"**
2. Click **"Create Key"**
3. Give it a name like `medibot-key`
4. Click **"Create"**
5. **Copy the key immediately** — it is only shown once!

Your key looks like this:
```
your_api_key

```

> ⚠️ OpenRouter keys start with `sk-or-v1-`. If you accidentally use a real OpenAI key here, it will not work with OpenRouter's base URL.

---

## 5. Project Setup

Now let's set up the project on your computer. Follow every step in order.

### Step 1 — Get the project files

**Option A — Download the zip (easiest)**

Download `MediBotPro.zip` from the provided link, then extract it. You will get a folder called `MediBotPro`.

**Option B — Clone from GitHub**
```bash
git clone https://github.com/yash-santosh-dhumal/End-to-End-Medical-ChatBot.git
cd End-to-End-Medical-ChatBot
```

Open a terminal (PowerShell on Windows, Terminal on Mac/Linux) and navigate into the project folder:

```bash
cd MediBotPro
```

---

### Step 2 — Create a virtual environment

A virtual environment keeps this project's dependencies separate from other Python projects on your machine.

**Windows (PowerShell):**
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

If you see an error about script execution policy on Windows, run this first:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```
Then try activating again.

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

You know it worked when you see `(venv)` at the start of your terminal prompt:
```
(venv) C:\Users\Armaan\MediBotPro>
```

---

### Step 3 — Install all dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> ⏳ This will take **5–15 minutes** on first run. It downloads PyTorch, sentence-transformers, LangChain, and other large packages. Let it finish completely without closing the terminal.

You should see many packages downloading and finally:
```
Successfully installed ...
```

---

### Step 4 — Create your `.env` file

The `.env` file stores your secret API keys. It must never be uploaded to GitHub.

**Copy the example file:**

Windows:
```powershell
copy .env.example .env
```

Mac/Linux:
```bash
cp .env.example .env
```

**Open `.env` in a text editor** (VS Code, Notepad, etc.) and fill in your real values:

```
PINECONE_API_KEY=pcsk_6abc12_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
OPENAI_API_KEY=sk-or-v1-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
SECRET_KEY=medibot_super_secret_key_change_this_to_anything_long_and_random
```

Replace the placeholder values with:
- `PINECONE_API_KEY` → your Pinecone key from Step 4.1
- `OPENAI_API_KEY` → your **OpenRouter** key from Step 4.2 (the variable is named OPENAI_API_KEY but it holds your OpenRouter key — this is intentional by design)
- `SECRET_KEY` → any long random string you make up yourself (used for Flask session encryption)

Save the file.

---

### Step 5 — Check your Pinecone region (if needed)

Log in to https://app.pinecone.io. The index will be created in **AWS us-east-1** by default.

If your Pinecone account shows a different region, open `store_index.py` and update this section:

```python
spec=ServerlessSpec(
    cloud="aws",        # change to "gcp" if your account is on GCP
    region="us-east-1"  # change to match your account's region
)
```

Most new accounts default to AWS us-east-1, so you likely don't need to change this.

---

### Step 6 — Index the medical PDF into Pinecone (ONE TIME ONLY)

This step reads `Data/Medical_book.pdf`, splits it into chunks, generates embeddings for each chunk, and uploads them all to your Pinecone index. You only need to do this once.

```bash
python store_index.py
```

Expected output:
```
Loading PDFs from Data/ …
  → 1843 chunks ready
Downloading embeddings model …
Index 'medibot' already exists — skipping creation.
Upserting document vectors …
Done! Vector store ready.
```

This step downloads the embedding model (about 90 MB) on the first run, then uploads all vectors to Pinecone. It takes **3–8 minutes** depending on your internet speed.

> ✅ After this completes, log in to https://app.pinecone.io, click your index named **medibot**, and confirm the vector count shows ~1800 or more vectors.

> ⚠️ Do NOT run `store_index.py` a second time unless you have added new PDFs to the `Data/` folder. Running it again uploads duplicate vectors.

---

## 6. Running the App

Make sure your virtual environment is still activated (you should see `(venv)` in your terminal). Then run:

```bash
python app.py
```

You should see output like:
```
INFO  Loading HuggingFace embeddings …
INFO  Connecting to Pinecone index 'medibot' …
 * Running on http://0.0.0.0:5000
 * Running on http://127.0.0.1:5000
```

Open your browser and go to:
```
http://localhost:5000
```

**MediBot Pro is now running!** 🎉

To stop the server, press `Ctrl + C` in the terminal.

---

## 7. Using MediBot Pro

### Asking text questions

Type any medical question in the chat box and press **Enter** or click **Send**.

Example questions to try:
- *What is acromegaly and how is it treated?*
- *What are the early symptoms of diabetes?*
- *How does hypertension affect the kidneys?*
- *What are common causes of chest pain?*
- *When should a fever be considered an emergency?*

The bot will:
1. Search the medical PDF for the most relevant sections
2. Send those sections along with your question to GPT-3.5-Turbo
3. Return a grounded answer
4. Show source citations below the answer (e.g., `Medical_book.pdf (p. 42)`)

### Using image analysis

Click **"Image Analysis (GPT-4o-mini Vision)"** at the bottom of the chat to expand the image panel:
1. Click **Choose File** and select a medical image (JPG, PNG, etc.)
2. Type a question about the image, for example: *"What type of rash is shown here?"* or *"Can you identify any abnormalities in this X-ray?"*
3. Click **Analyse**

GPT-4o-mini will analyse the image in the context of your question and respond.

### Streaming toggle

The **Stream** switch in the composer bar controls whether responses appear word-by-word (streaming, default) or all at once after the full response is ready. Streaming feels more responsive.

### Voice input

Click the **microphone icon** on the right side of the text box to dictate your question. Speak clearly, then the transcription will appear in the text box. Press Enter to send. Works in Google Chrome and Microsoft Edge only.

### Dark mode

Click the **moon icon** in the header to switch to dark mode. Your preference is automatically saved in your browser and remembered on future visits.

### Export conversation

Click the **download icon** in the header to save your entire conversation history as a plain text file (`medibot_chat.txt`).

### Clear memory

Click the **red trash icon** in the header to clear the chat display and reset the server-side conversation memory. The bot will forget all previous messages and start fresh.

### Quick suggestion chips

Click any of the coloured suggestion chips in the welcome card to instantly send a pre-written question. These are just for convenience.

---

## 8. File Structure

```
MediBotPro/
│
├── app.py                  ← Main Flask application. All API routes live here.
│                             Start reading here to understand how the backend works.
│
├── store_index.py          ← ONE-TIME script. Reads PDFs, creates embeddings,
│                             uploads to Pinecone. Run once before starting the app.
│
├── setup.py                ← Tells Python this folder is a package (required for
│                             "from src.helper import ..." imports to work).
│
├── requirements.txt        ← All Python packages this project needs.
│                             Install with: pip install -r requirements.txt
│
├── .env.example            ← Template showing what keys you need. Copy to .env.
│
├── .env                    ← Your actual secret API keys. NEVER commit this to
│                             GitHub. It is already listed in .gitignore.
│
├── .gitignore              ← Tells Git which files to ignore (includes .env,
│                             venv/, __pycache__/, etc.)
│
├── template.py             ← Utility that creates the empty file structure.
│                             You do not need to run this — files already exist.
│
├── Data/
│   └── Medical_book.pdf    ← The knowledge base PDF. Add more PDFs here if needed,
│                             then re-run store_index.py to index the new content.
│
├── src/
│   ├── __init__.py         ← Makes src/ a Python package (file can be empty).
│   ├── helper.py           ← Three functions: load_pdf(), text_split(), and
│   │                          download_hugging_face_embeddings()
│   └── prompt.py           ← System prompt that instructs the LLM how to behave,
│                             plus a list of health tips shown on page load.
│
├── templates/
│   └── chat.html           ← The entire chat UI in a single file. Includes
│                             HTML structure, Bootstrap 5, and all JavaScript
│                             for streaming, voice input, image upload, etc.
│
├── static/
│   └── style.css           ← Custom CSS styles: glassmorphism design, chat bubbles,
│                             dark mode variables, animations, responsive layout.
│
└── research/
    └── trials.ipynb        ← Jupyter notebook used during development/experimentation.
                              Not needed to run the app.
```

### How the code flows when you send a message

```
1. You type a question in the browser
2. chat.html sends POST /stream with your message as form data
3. app.py receives the message
4. The LangChain retriever queries Pinecone for the top-6 most relevant PDF chunks
5. Those chunks + your message + conversation history are sent to GPT-3.5-Turbo
   via the OpenRouter API
6. The response streams back chunk by chunk as Server-Sent Events (SSE)
7. chat.html receives each token and appends it to the bot bubble in real-time
8. Once complete, source citations are shown below the answer
9. The full Q+A turn is saved to the Flask session for context in the next message
```

---

## 9. Troubleshooting

### ModuleNotFoundError: No module named 'src'

You are running the script from the wrong directory. Navigate into the project folder first:
```bash
cd MediBotPro
python app.py
```

### AuthenticationError: Incorrect API key provided

Your OpenRouter key in `.env` is wrong, expired, or missing. Check:
1. Open `.env` in a text editor
2. Confirm `OPENAI_API_KEY` starts with `sk-or-v1-`
3. Make sure there are no spaces around the `=` sign
   - Correct: `OPENAI_API_KEY=sk-or-v1-abc123`
   - Wrong: `OPENAI_API_KEY = sk-or-v1-abc123`
4. Confirm you copied the full key (they are about 70 characters long)

### PINECONE_API_KEY is None / Pinecone connection fails

1. Confirm your `.env` file exists (not just `.env.example`)
2. Confirm the Pinecone key is correct — log in to https://app.pinecone.io → API Keys
3. Confirm there are no extra spaces or quote marks in the `.env` file

### Pinecone: Index already exists error on store_index.py

This bug is fixed in MediBotPro — the script now checks before creating. If you still see it, you may have old cached code. Make sure you are using the MediBotPro version of `store_index.py`, not the original.

### venv\Scripts\Activate.ps1 cannot be loaded / scripts disabled

Run this in PowerShell (no need for administrator):
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```
Then try activating again.

### pip install fails with errors about torch or sentence-transformers

Try installing PyTorch separately first, then the rest:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install sentence-transformers
pip install -r requirements.txt
```

### The app starts but the bot always says "I don't know"

The Pinecone index may be empty. Verify:
1. Log in to https://app.pinecone.io
2. Click the `medibot` index
3. Check that the vector count is greater than 0

If it shows 0 vectors, re-run the indexing step:
```bash
python store_index.py
```

### Image upload returns an OpenRouter error

Confirm your OpenRouter account has credits. Image analysis uses GPT-4o-mini which requires a funded account (it cannot use the free trial balance). Check your credits at https://openrouter.ai → profile icon → Credits.

### Voice input microphone does nothing

Voice input uses the browser's Web Speech API, which only works in:
- Google Chrome
- Microsoft Edge

It does not work in Firefox or Safari. Switch to Chrome if voice input is needed.

### Chat interface style looks broken (unstyled text only)

Make sure Flask is serving the static file correctly. Open your browser's developer tools (F12 → Console) and look for a 404 error on `style.css`. If present, confirm the file exists at `static/style.css` inside your project folder.

---

## 10. Deploying to Production

### Option A — Render (recommended for beginners, free tier available)

1. Create a free account at https://render.com
2. Push your project to GitHub. Make sure `.env` is in `.gitignore` (it already is)
3. On Render: click **New** → **Web Service** → connect your GitHub repository
4. Set these values in Render's settings:
   - **Runtime:** Python 3
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app --workers 2 --timeout 120`
5. Under **Environment** → **Add Environment Variable**, add:
   - `PINECONE_API_KEY` with your Pinecone key
   - `OPENAI_API_KEY` with your OpenRouter key
   - `SECRET_KEY` with any long random string

Add `gunicorn` to `requirements.txt` before deploying:
```
gunicorn>=21.0.0
```

### Option B — Railway

Go to https://railway.app → New Project → Deploy from GitHub Repository → connect your repo → set the same three environment variables in the Railway dashboard → deploy. Railway auto-detects Python projects.

### Option C — Docker

Create a `Dockerfile` in the project root:

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY . .

RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 5000

CMD ["gunicorn", "app:app", "--bind", "0.0.0.0:5000", "--workers", "2", "--timeout", "120"]
```

Build and run locally to test:
```bash
docker build -t medibot .
docker run -p 5000:5000 --env-file .env medibot
```

### Production security checklist

Before going live, confirm:
- `debug=False` in `app.py` — already set in MediBotPro
- `SECRET_KEY` is a long, random string — at least 32 characters
- `.env` file is NOT in your GitHub repository
- HTTPS is enabled — Render and Railway handle this automatically
- Rate limiting is active — already configured in MediBotPro

---

## 11. Bug Fixes Applied

These bugs existed in the original repository and have been fixed in MediBotPro:

| # | File | Bug | Fix Applied |
|---|------|-----|-------------|
| 1 | `app.py` | `OPENAI_API_KEY = os.getenv('GEMINI_API_KEY')` — reads wrong environment variable, so the API key is always `None` and every request fails | Changed to `os.getenv('OPENAI_API_KEY')` |
| 2 | `store_index.py` | `pc.create_index()` is called unconditionally every time the script runs — throws a fatal exception on the second run because the index already exists | Added guard: check `if INDEX_NAME not in existing` before creating |
| 3 | `setup.py` | Typo: `install_reuires` instead of `install_requires` — Python silently ignores the misspelling, so the package is never properly registered | Fixed the spelling to `install_requires` |
| 4 | `src/helper.py` | `HuggingFaceEmbeddings` imported from `langchain_community.embeddings` which is deprecated and will be removed in a future LangChain release | Migrated import to `langchain_huggingface` |
| 5 | `chat.html` | CSS linked as `href="static/style.css"` (a relative path) — the stylesheet loads correctly on `/` but returns a 404 on any other route | Changed to `/static/style.css` (absolute path from root) |
| 6 | `requirements.txt` | Missing `langchain-huggingface` and `flask-limiter`; no version pins — can cause random breakage when packages release updates | Added all missing packages with minimum version pins |

---

## 12. New Features Added

| Feature | Description | How to Use |
|---------|-------------|------------|
| **Streaming responses** | Bot tokens appear word-by-word via Server-Sent Events — no waiting for the full response | Enabled by default. Toggle the "Stream" switch in the composer to turn off. |
| **Conversation memory** | The bot remembers your last 6 messages as context for follow-up questions | Just keep chatting — memory is automatic. |
| **Source citations** | Every answer shows which page and file the information came from | Shown automatically under each bot message. |
| **Markdown rendering** | Bot responses render bold text, bullet lists, numbered lists, and code blocks properly | Automatic — powered by marked.js. |
| **Voice input** | Speak your question instead of typing it | Click the microphone icon in the text box. Chrome/Edge only. |
| **Image analysis** | Upload a medical image and ask GPT-4o-mini a question about it | Expand "Image Analysis" panel at the bottom of the composer. |
| **Feedback buttons** | Rate each bot response as helpful or not helpful | Click 👍 or 👎 below any bot message. |
| **Health tip of the day** | A random evidence-based health fact shown at the top on every page load | Automatic — shown in the yellow tip bar. |
| **Export conversation** | Download your entire chat history as a plain text file | Click the download icon in the header. |
| **Clear memory** | Reset chat and server-side session memory | Click the red trash icon in the header. |
| **Rate limiting** | Prevents abuse — 30 chat requests per minute, 10 image requests per minute per IP | Automatic — users see an error if they exceed the limit. |
| **Dark mode** | Full dark theme with proper colour variables | Click the moon icon in the header. Your choice is saved. |
| **Medical disclaimer** | Auto-shown reminder that the bot is informational only | Shown as a toast on every page load, dismissable. |

---

## ⚠️ Medical Disclaimer

MediBot Pro is for **informational and educational purposes only**. It does not provide medical advice, diagnosis, or treatment. The information provided by this chatbot should not be used as a substitute for professional medical advice. Always consult a qualified healthcare professional for any medical decisions.

---

## 📄 License

MIT License — see `LICENSE` file for details.

Original project by [Yash Dhumal](https://github.com/yash-santosh-dhumal/End-to-End-Medical-ChatBot).  
Enhanced version built for production use.
