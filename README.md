# PetVision AI 🐾

**AI-powered veterinary health visualization using Stable Diffusion**

PetVision AI generates realistic, educational animal health images using structured prompt engineering and Stable Diffusion. It compares naive vs. structured prompts to demonstrate the impact of prompt engineering on AI-generated veterinary imagery.

---

## 🏗️ Architecture

```
petvision-ai/
├── app.py                    # FastAPI root orchestrator
├── backend/
│   ├── agent.py              # PetPromptAgent — structured prompt builder
│   ├── engine.py             # ImageEngine — Stable Diffusion via HF API
│   ├── evaluator.py          # Metrics + failure analysis engine
│   └── requirements.txt      # Python dependencies
├── frontend/
│   ├── index.html            # Premium glassmorphism dashboard
│   ├── styles.css            # Full design system (dark mode)
│   └── app.js                # Client-side logic
├── outputs/                  # Generated images (auto-created)
├── .env                      # HF_TOKEN configuration
├── Procfile                  # Deployment config
└── README.md                 # This file
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r backend/requirements.txt
```

### 2. Configure API Token (Optional)

Get a free token from [HuggingFace](https://huggingface.co/settings/tokens) and add it to `.env`:

```
HF_TOKEN=hf_your_token_here
```

> **Note:** The app works in **demo mode** without a token — all prompt logic, evaluation, and failure analysis will still run. Only image generation requires an API token.

### 3. Run the Server

```bash
uvicorn app:app --reload --port 8000
```

### 4. Open the Dashboard

Navigate to [http://localhost:8000](http://localhost:8000)

---

## 🧠 Core Features

### 🧩 Agent Layer (Prompt Engineering)
- Converts simple inputs (animal, breed, condition, environment) into detailed structured prompts
- Generates matching negative prompts to suppress AI artifacts
- Creates naive baseline prompts for comparison
- Supports severity scaling (1-5) for condition visibility

### 🎨 Engine Layer (Image Generation)
- Uses **Stable Diffusion XL** via HuggingFace Inference API
- Generates 1-5 images per request
- Graceful demo mode with styled placeholder images
- Automatic output saving with timestamps

### 📊 Evaluator Layer (Metrics)
- **Prompt Alignment Score** — keyword coverage analysis
- **Consistency Score** — uniformity across generated images
- **Diversity Score** — variation measurement
- **Visual Quality Score** — resolution and prompt depth proxy
- **Failure Analysis** — detects missing conditions, anatomy risks, prompt depth issues

### ⚖️ Comparison Engine
- Side-by-side naive vs. structured prompt results
- Quantitative metrics: alignment gain, word count, quality expectations
- Qualitative analysis: realism, accuracy, clarity, condition visibility

---

## 🌐 API Endpoints

| Endpoint | Method | Description |
|:---|:---|:---|
| `/` | GET | Serves the frontend dashboard |
| `/api/generate` | POST | Generate images with structured prompts |
| `/api/compare` | POST | Side-by-side naive vs structured comparison |
| `/api/preview-prompt` | POST | Real-time prompt preview (no generation) |
| `/api/health` | GET | Health check + engine status |

---

## ⚕️ Ethics & Safety

- All images are labeled: **"AI-generated illustration for educational purposes only"**
- Disclaimer: **"Not a substitute for professional veterinary advice"**
- Negative prompts actively suppress exaggerated injuries and gore
- Severity slider caps at "clearly visible" — never graphic

---

## 🤖 AI Tool Transparency

### AI-Assisted Components
- **ChatGPT/Claude** → System architecture design, prompt engineering templates, evaluation heuristics
- **GitHub Copilot** → Code suggestions and autocompletion
- **HuggingFace Diffusers** → Stable Diffusion inference for image generation

### Manually Written Components
- Backend module architecture (agent/engine/evaluator separation)
- Frontend UI design and interaction logic
- Evaluation scoring algorithms and failure analysis heuristics
- API endpoint design and request/response schemas

---

## ⚙️ Deployment

### Heroku / Railway
```
web: uvicorn app:app --host=0.0.0.0 --port=8000
```

### Environment Variables
| Variable | Required | Description |
|:---|:---|:---|
| `HF_TOKEN` | Optional | HuggingFace API token for live image generation |

---

## 📋 Tech Stack

- **Backend:** Python, FastAPI, Uvicorn
- **AI Engine:** HuggingFace Inference API, Stable Diffusion XL
- **Frontend:** Vanilla HTML/CSS/JS, Inter font
- **Design:** Glassmorphism, dark mode, animated score rings

---

*Built with ❤️ for veterinary education and AI transparency.*
