import os
import io
import json
from typing import Optional

from fastapi import FastAPI, File, UploadFile, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image
import torch
from torchvision import transforms
import requests

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
KB_PATH = os.path.join(BASE_DIR, "kb", "treatments.json")
STATIC_DIR = os.path.join(BASE_DIR, "static")
BEST_CKPT = os.path.join(MODELS_DIR, "best.pt")
CLASSES_PATH = os.path.join(MODELS_DIR, "classes.json")

app = FastAPI(title="Sugarcane Disease/Pest Inference API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static UI mounted under /ui to avoid shadowing /api routes
app.mount("/ui", StaticFiles(directory=STATIC_DIR, html=True), name="static")

# Load KB
if os.path.exists(KB_PATH):
    with open(KB_PATH, "r", encoding="utf-8") as f:
        TREATMENTS = json.load(f)
    _KB_MTIME = os.path.getmtime(KB_PATH)
else:
    TREATMENTS = {}
    _KB_MTIME = 0.0


def _load_kb_if_changed():
    global TREATMENTS, _KB_MTIME
    try:
        mtime = os.path.getmtime(KB_PATH)
    except OSError:
        return
    if mtime != _KB_MTIME:
        try:
            with open(KB_PATH, "r", encoding="utf-8") as f:
                TREATMENTS = json.load(f)
            _KB_MTIME = mtime
        except Exception:
            pass

# Inference utilities
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_model = None
_class_names = None
_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _load_classes():
    global _class_names
    if os.path.exists(CLASSES_PATH):
        with open(CLASSES_PATH, "r", encoding="utf-8") as f:
            _class_names = json.load(f)
    else:
        _class_names = None


def _load_model():
    global _model
    if not os.path.exists(BEST_CKPT):
        _model = None
        return
    ckpt = torch.load(BEST_CKPT, map_location=_device)
    # Expecting checkpoint to include class_count and state_dict
    class_count = ckpt.get("class_count")
    from torchvision.models import efficientnet_b0
    m = efficientnet_b0(weights=None)
    in_features = m.classifier[1].in_features
    import torch.nn as nn
    m.classifier[1] = nn.Linear(in_features, class_count)
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    m.to(_device)
    _model = m


def _gradcam_severity(model, x, target_idx: int) -> float:
    """Compute a simple Grad-CAM map on EfficientNet-B0 last conv block and
    estimate affected area percent as a severity proxy (0-100).
    """
    # Find target layer: last Conv in features
    target_layer = None
    for m in reversed(list(model.features.modules())):
        # pick first conv2d from the end
        if hasattr(m, 'weight') and m.__class__.__name__.lower().startswith('conv'):
            target_layer = m
            break
    if target_layer is None:
        return 0.0

    activations = []
    gradients = []

    def fwd_hook(_, __, output):
        activations.append(output.detach())

    def bwd_hook(_, grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    model.zero_grad()
    logits = model(x)
    score = logits[:, target_idx].sum()
    score.backward()

    h1.remove(); h2.remove()
    if not activations or not gradients:
        return 0.0
    A = activations[-1]  # [B, C, H, W]
    G = gradients[-1]    # [B, C, H, W]
    weights = G.mean(dim=(2, 3), keepdim=True)
    cam = (weights * A).sum(dim=1, keepdim=True)
    cam = torch.relu(cam)
    # Normalize CAM to [0,1]
    cam -= cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    # Resize to input size 224x224 for consistent area computation
    cam_up = torch.nn.functional.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)
    cam_np = cam_up.squeeze().cpu().numpy()
    # Threshold at 0.35 to get salient area
    import numpy as np
    mask = (cam_np >= 0.35).astype(np.uint8)
    affected = mask.sum()
    total = mask.size
    percent = float(affected) / float(total) * 100.0
    # Clamp
    return max(0.0, min(100.0, percent))


def _severity_level(percent: float) -> str:
    if percent < 15:
        return "Mild"
    if percent < 40:
        return "Moderate"
    return "Severe"


@app.get("/api/health")
def health():
    _load_kb_if_changed()
    return {"status": "ok", "device": str(_device), "model_loaded": os.path.exists(BEST_CKPT)}


@app.get("/")
def root():
    return {"message": "Service running", "ui": "/ui", "health": "/api/health"}


class ChatRequest(BaseModel):
    message: str
    label: Optional[str] = None
    lang: Optional[str] = "en"  # en, hi, kn, ta
    history: Optional[list] = []  # conversation history


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    global _model, _class_names
    _load_kb_if_changed()
    # Ensure model and classes loaded
    if _model is None:
        _load_classes()
        _load_model()
    if _model is None or not _class_names:
        return JSONResponse(status_code=503, content={
            "error": "Model not trained yet. Please run training to generate models/best.pt and models/classes.json"
        })

    try:
        content = await file.read()
        img = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception:
        return JSONResponse(status_code=400, content={"error": "Invalid image"})

    x = _transform(img).unsqueeze(0).to(_device)
    with torch.no_grad():
        logits = _model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    idx = int(probs.argmax())
    label = _class_names[idx]
    confidence = float(probs[idx])

    # CAM-based severity estimation (requires gradients -> redo forward without no_grad)
    try:
        _model.zero_grad()
        x_req_grad = x.detach().clone().requires_grad_(True)
        severity_percent = _gradcam_severity(_model, x_req_grad, idx)
    except Exception:
        severity_percent = 0.0
    severity_level = _severity_level(severity_percent)

    recs = TREATMENTS.get(label, {})

    return {
        "label": label,
        "confidence": round(confidence, 4),
        "severity_percent": round(severity_percent, 1),
        "severity_level": severity_level,
        "recommendations": recs,
    }


@app.get("/api/recommendations")
def recommendations(label: str = Query(...)):
    _load_kb_if_changed()
    return TREATMENTS.get(label, {})


@app.post("/api/chat")
def chat(req: ChatRequest):
    _load_kb_if_changed()
    text = (req.message or "").strip().lower()
    label = req.label if (req.label and req.label in TREATMENTS) else None
    
    # Knowledge base for common questions
    faq_responses = {
        "dosage": {
            "keywords": ["dose", "dosage", "how much", "quantity", "ml", "g/l", "amount"],
            "response": "For {disease}, the recommended dosages are: {chemicals}. Always follow the product label and local regulations. Apply during early morning or evening for best results."
        },
        "timing": {
            "keywords": ["when", "time", "timing", "schedule", "best time"],
            "response": "Apply treatments early morning (6-8 AM) or late evening (4-6 PM) when temperatures are cooler. Avoid spraying during hot midday or before rain. For {disease}, start treatment as soon as symptoms appear."
        },
        "safety": {
            "keywords": ["safe", "safety", "protect", "ppe", "precaution", "danger", "harmful"],
            "response": "Safety first! Always wear protective equipment: gloves, mask, long sleeves, and boots. Don't eat, drink, or smoke while handling chemicals. Wash hands thoroughly after application. Keep children and animals away from treated areas for 24 hours."
        },
        "rain": {
            "keywords": ["rain", "raining", "wet", "water", "weather"],
            "response": "Avoid spraying if rain is expected within 4-6 hours. Rain can wash away the treatment before it's absorbed. If it rains after application, wait 2-3 days and reapply if symptoms persist. Check weather forecast before spraying."
        },
        "organic": {
            "keywords": ["organic", "natural", "bio", "neem", "trichoderma", "chemical-free"],
            "response": "For {disease}, organic options include: {organic}. These are safer for the environment and have no chemical residues. Apply regularly as they work slower than chemical treatments."
        },
        "prevention": {
            "keywords": ["prevent", "prevention", "avoid", "stop", "protect"],
            "response": "Prevention tips for {disease}: {preventive}. Regular field inspection, proper drainage, and using disease-free planting material are key to preventing outbreaks."
        },
        "symptoms": {
            "keywords": ["symptom", "sign", "look like", "identify", "yellow", "spot", "rot"],
            "response": "Common symptoms of {disease} include discoloration, lesions, or wilting of leaves. Early detection is crucial. Upload a clear image of affected leaves for accurate diagnosis. Check both upper and lower leaf surfaces."
        },
        "spread": {
            "keywords": ["spread", "spreading", "contagious", "infect", "transmission"],
            "response": "{disease} can spread through infected planting material, water, wind, or insect vectors. Remove and destroy infected plants immediately. Maintain field hygiene and control vector populations to prevent spread."
        }
    }
    
    # Detect intent from question
    detected_intent = None
    for intent, data in faq_responses.items():
        if any(keyword in text for keyword in data["keywords"]):
            detected_intent = intent
            break
    
    # If no label (no prediction yet)
    if not label:
        if detected_intent in ["dosage", "organic"]:
            return {"reply": "Please upload a leaf image first so I can diagnose the disease and provide specific treatment recommendations."}
        elif detected_intent == "prevention":
            return {"reply": "General prevention tips: Use certified disease-free planting material, maintain proper field drainage, remove infected plants promptly, practice crop rotation, and monitor for pests regularly."}
        elif detected_intent == "safety":
            return faq_responses["safety"]
        else:
            return {"reply": "Hello! I'm your sugarcane crop assistant. Upload a leaf image to diagnose diseases, then ask me about treatments, dosages, timing, or safety precautions."}
    
    # Get treatment data for the detected disease
    t = TREATMENTS.get(label, {})
    organic = t.get("organic", [])
    chemical = t.get("chemical", [])
    preventive = t.get("preventive", [])
    
    # Build response based on intent
    if detected_intent and detected_intent in faq_responses:
        template = faq_responses[detected_intent]["response"]
        
        # Format chemicals with doses
        chem_list = []
        for c in chemical:
            chem_list.append(f"{c['name']} at {c.get('dose', 'recommended dose')}")
        chemicals_str = "; ".join(chem_list) if chem_list else "consult local agricultural extension"
        
        # Format organic options
        organic_str = "; ".join(organic) if organic else "consult organic farming guidelines"
        
        # Format preventive measures
        preventive_str = "; ".join(preventive) if preventive else "maintain good field hygiene"
        
        # Replace placeholders
        response = template.replace("{disease}", label)
        response = response.replace("{chemicals}", chemicals_str)
        response = response.replace("{organic}", organic_str)
        response = response.replace("{preventive}", preventive_str)
        
        return {"reply": response}
    
    # Default: provide complete treatment info
    response_parts = [f"For {label}:"]
    
    if organic:
        response_parts.append(f"Organic options: {'; '.join(organic)}.")
    
    if chemical:
        chem_details = []
        for c in chemical:
            detail = f"{c['name']} ({c.get('dose', 'as per label')})"
            if c.get('instructions'):
                detail += f" - {c['instructions']}"
            chem_details.append(detail)
        response_parts.append(f"Chemical treatments: {' | '.join(chem_details)}.")
    
    if preventive:
        response_parts.append(f"Prevention: {'; '.join(preventive)}.")
    
    response_parts.append("Ask me about dosage, timing, safety, or prevention for more specific advice!")
    
    return {"reply": " ".join(response_parts)}


@app.get("/api/test_gemini")
def test_gemini():
    """Test Gemini API connection"""
    try:
        api_key = "AIzaSyBLCyqqOt_KMSVKY9P0GdxCVhVOTGi2xyA"
        url = f"https://generativelanguage.googleapis.com/v1/models/gemini-pro:generateContent?key={api_key}"
        
        payload = {
            "contents": [{
                "role": "user",
                "parts": [{"text": "Say 'Hello, I am working!' in one sentence."}]
            }]
        }
        
        response = requests.post(url, json=payload, timeout=10)
        return {
            "status_code": response.status_code,
            "response": response.json() if response.status_code == 200 else response.text
        }
    except Exception as e:
        return {"error": str(e)}


@app.get("/api/kb")
def kb():
    """Return entire treatments KB to allow frontend to render buy links and instructions for all diseases."""
    _load_kb_if_changed()
    return {"labels": list(TREATMENTS.keys()), "treatments": TREATMENTS}


class Weather(BaseModel):
    rain_prob: Optional[float] = None  # 0-100
    wind_kph: Optional[float] = None
    temp_c: Optional[float] = None
    humidity: Optional[float] = None


class PlanRequest(BaseModel):
    label: str
    severity_level: Optional[str] = None  # Mild|Moderate|Severe
    severity_percent: Optional[float] = None
    weather: Optional[Weather] = None


@app.post("/api/plan")
def plan(req: PlanRequest):
    """
    Create a simple spray plan based on label, severity, and optional weather.
    Rules:
      - Mild: one spray now if needed + monitor at 10-14 days
      - Moderate: spray now + follow-up at 10 days
      - Severe: spray now + repeat at 7 days + sanitation
    Weather adjustments:
      - If rain_prob >= 50: delay first spray by 1-2 days if possible; note rain advisory
      - If wind_kph >= 20: avoid spraying; suggest early morning/lower wind window
    """
    _load_kb_if_changed()
    label = req.label
    if label not in TREATMENTS:
        return JSONResponse(status_code=404, content={"error": "Unknown label"})
    t = TREATMENTS[label]
    chems = t.get("chemical", [])
    sev = (req.severity_level or "").lower()
    steps = []

    # choose first recommended chemical as default
    primary = chems[0] if chems else None
    follow = chems[1] if len(chems) > 1 else primary

    # Determine schedule based on severity
    if sev == "severe":
        schedule = [
            {"day_offset": 0},
            {"day_offset": 7},
            {"day_offset": 14, "action": "Monitor & decide repeat based on symptoms"},
        ]
    elif sev == "moderate":
        schedule = [
            {"day_offset": 0},
            {"day_offset": 10, "action": "Follow-up if symptoms persist"},
        ]
    else:  # mild or unknown
        schedule = [
            {"day_offset": 0, "action": "Consider spray"},
            {"day_offset": 14, "action": "Monitor & preventive measures"},
        ]

    # Weather adjustments
    rain_note = None
    wind_note = None
    start_delay = 0
    if req.weather and req.weather.rain_prob is not None and req.weather.rain_prob >= 50:
        start_delay = 1
        rain_note = "High rain probability. Prefer spraying 24 hours before/after rain; consider delaying first spray by 1 day."
    if req.weather and req.weather.wind_kph is not None and req.weather.wind_kph >= 20:
        wind_note = "Windy conditions. Avoid spraying >20 kph wind; apply early morning or when wind calms."

    for i, item in enumerate(schedule):
        day = item.get("day_offset", 0)
        # shift first spray if rain
        if i == 0:
            day += start_delay
        product = primary if i == 0 else follow
        action = item.get("action") or "Spray"
        step = {
            "day_offset": day,
            "action": action,
            "product": product.get("name") if product else None,
            "dose": product.get("dose") if product else None,
            "instructions": product.get("instructions") if product else None,
            "links": {
                "search": product.get("buy") if product else None,
                "flipkart": product.get("buy_flipkart") if product else None,
                "amazon": product.get("buy_amazon") if product else None,
            } if product else {},
        }
        steps.append(step)

    notes = []
    if rain_note:
        notes.append(rain_note)
    if wind_note:
        notes.append(wind_note)
    # add preventive notes if present
    if t.get("preventive"):
        notes.append("Preventive: " + ", ".join(t["preventive"]))

    return {
        "label": label,
        "severity_level": req.severity_level,
        "severity_percent": req.severity_percent,
        "steps": steps,
        "notes": notes,
    }


class AutoPlanRequest(BaseModel):
    label: str
    severity_level: Optional[str] = None
    severity_percent: Optional[float] = None
    lat: float
    lon: float
    days: Optional[int] = 7
    api_key: Optional[str] = None  # optional override; else use env OPENWEATHER_API_KEY


def _fetch_weather_summary(lat: float, lon: float, api_key: str, days: int = 7):
    """Fetch 5-day/3-hour forecast and summarize by day: rain probability (any) and max wind.
    Returns list of dicts: [{day_offset, rain_prob, wind_kph}] up to 'days'."""
    try:
        url = "https://api.openweathermap.org/data/2.5/forecast"
        params = {"lat": lat, "lon": lon, "appid": api_key, "units": "metric"}
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        data = r.json()
    except Exception:
        return []

    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    buckets = {}
    for item in data.get("list", []):
        dt = datetime.fromtimestamp(item.get("dt", 0), timezone.utc)
        day_offset = (dt.date() - now.date()).days
        if day_offset < 0 or day_offset >= days:
            continue
        b = buckets.setdefault(day_offset, {"rain": 0, "cnt": 0, "wind": 0})
        # rain probability: treat precipitation presence or pop
        pop = item.get("pop", 0)  # 0-1
        rain_vol = (item.get("rain", {}) or {}).get("3h", 0)
        # count as rainy slot if pop>=0.5 or rain volume present
        rainy = 1 if (pop >= 0.5 or rain_vol > 0) else 0
        b["rain"] += rainy
        b["cnt"] += 1
        wind = item.get("wind", {}).get("speed", 0)  # m/s
        if wind is not None:
            b["wind"] = max(b["wind"], float(wind) * 3.6)  # to kph

    summary = []
    for d in range(0, min(days, 7)):
        b = buckets.get(d, {"rain": 0, "cnt": 0, "wind": 0})
        rain_prob = 0
        if b["cnt"] > 0:
            rain_prob = 100.0 * (b["rain"] / b["cnt"])  # percent of rainy slots that day
        summary.append({"day_offset": d, "rain_prob": round(rain_prob, 1), "wind_kph": round(b["wind"], 1)})
    return summary


@app.post("/api/plan_auto")
def plan_auto(req: AutoPlanRequest):
    """Auto-generate plan using OpenWeather forecast by lat/lon.
    Picks the earliest suitable day (low rain, low wind) for first spray, then schedules follow-ups per severity."""
    _load_kb_if_changed()
    api_key = req.api_key or os.environ.get("OPENWEATHER_API_KEY", "cb4869cd819828c00c54a86d408ac4ca")
    if not api_key:
        return JSONResponse(status_code=400, content={"error": "Missing OpenWeather API key. Set env OPENWEATHER_API_KEY or pass api_key."})
    forecast = _fetch_weather_summary(req.lat, req.lon, api_key, days=req.days or 7)
    # Fallback to manual planner if weather unavailable
    base_weather = None
    if forecast:
        # choose first day with rain_prob<50 and wind<20, else day 0
        chosen = next((d for d in forecast if d["rain_prob"] < 50 and d["wind_kph"] < 20), forecast[0])
        base_weather = Weather(rain_prob=chosen["rain_prob"], wind_kph=chosen["wind_kph"]).model_dump()
        # Build a regular plan with that weather; shift first step to chosen day
        plan_req = PlanRequest(label=req.label, severity_level=req.severity_level, severity_percent=req.severity_percent, weather=Weather(**base_weather))
        base = plan(plan_req)
        if isinstance(base, JSONResponse):
            return base
        data = base
        # shift first step to chosen day_offset
        if data.get("steps"):
            delta = chosen["day_offset"] - data["steps"][0]["day_offset"]
            for s in data["steps"]:
                s["day_offset"] = max(0, s["day_offset"] + delta)
        data["weather_day"] = chosen
        data["forecast"] = forecast
        return data
    else:
        # No forecast; return standard plan without adjustments
        base = plan(PlanRequest(label=req.label, severity_level=req.severity_level, severity_percent=req.severity_percent))
        return base
