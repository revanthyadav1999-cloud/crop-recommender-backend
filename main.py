from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
from enum import Enum
import httpx

app = FastAPI(title="Crop Recommender API", version="1.1.0")

# CORS: open for dev; restrict to your Vercel domain in prod
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # e.g., ["https://your-site.vercel.app"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- Models ----------
class SoilTexture(str, Enum):
    sand = "sand"
    sandy_loam = "sandy_loam"
    loam = "loam"
    silt_loam = "silt_loam"
    clay_loam = "clay_loam"
    clay = "clay"

class Features(BaseModel):
    nitrogen: float = Field(..., ge=0)
    phosphorus: float = Field(..., ge=0)
    potassium: float = Field(..., ge=0)
    ph: float = Field(..., ge=0, le=14)
    rainfall: Optional[float] = Field(None, ge=0, description="mm (7d sum or annual approx)")
    temperature: Optional[float] = Field(None, description="°C (7d mean or season avg)")
    soil_texture: SoilTexture
    irrigation_available: bool = False

class Prediction(BaseModel):
    crop: str
    confidence: float
    reasoning: str
    tips: List[str]
    fertilizer_hint: Dict[str, str]
    used_weather: Dict[str, float] | None = None

# ---------- Helpers ----------
OPEN_METEO_FORECAST = (
    "https://api.open-meteo.com/v1/forecast"
    "?latitude={lat}&longitude={lon}"
    "&daily=temperature_2m_mean,precipitation_sum"
    "&forecast_days=7&timezone=auto"
)

OPEN_METEO_GEOCODE = (
    "https://geocoding-api.open-meteo.com/v1/search?name={q}&count=5&language=en&format=json"
)

async def fetch_weather_7d(lat: float, lon: float) -> Dict[str, float]:
    """Return {'temperature_c': mean(7d), 'rainfall_mm': sum(7d)}."""
    url = OPEN_METEO_FORECAST.format(lat=lat, lon=lon)
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.get(url)
        r.raise_for_status()
        data = r.json()
    daily = data.get("daily", {})
    temps = daily.get("temperature_2m_mean") or []
    precs = daily.get("precipitation_sum") or []
    if not temps or not precs:
        # Fallback: 0 rain, 25C if unavailable
        return {"temperature_c": 25.0, "rainfall_mm": 0.0}
    mean_temp = sum(temps) / len(temps)
    sum_prec = sum(precs)
    return {"temperature_c": float(mean_temp), "rainfall_mm": float(sum_prec)}

async def geocode(q: str):
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.get(OPEN_METEO_GEOCODE.format(q=q))
        r.raise_for_status()
        return r.json()

# ---------- Routes ----------
@app.get("/")
def root():
    return {
        "service": "Crop Recommender API",
        "endpoints": ["/health", "/autoweather", "/geocode", "/predict", "/docs"],
    }

@app.get("/health")
def health():
    return {"ok": True}

@app.get("/autoweather")
async def autoweather(
    lat: float = Query(..., ge=-90, le=90),
    lon: float = Query(..., ge=-180, le=180),
):
    """Get 7-day mean temperature and total rainfall for a coordinate."""
    w = await fetch_weather_7d(lat, lon)
    return w

@app.get("/geocode")
async def geocode_place(q: str = Query(..., min_length=2)):
    """Optional: name → lat/lon suggestions."""
    data = await geocode(q)
    results = []
    for it in data.get("results", [])[:5]:
        results.append({
            "name": it.get("name"),
            "country": it.get("country"),
            "lat": it.get("latitude"),
            "lon": it.get("longitude"),
        })
    return {"results": results}

@app.post("/predict", response_model=Prediction)
async def predict(f: Features, lat: Optional[float] = None, lon: Optional[float] = None):
    """
    If rainfall/temperature are missing and lat/lon provided, we will auto-fetch 7d weather.
    """
    used_weather = None
    if (f.rainfall is None or f.temperature is None) and (lat is not None and lon is not None):
        w = await fetch_weather_7d(lat, lon)
        if f.temperature is None:
            f.temperature = w["temperature_c"]
        if f.rainfall is None:
            f.rainfall = w["rainfall_mm"]
        used_weather = w

    # Defaults if still missing (keeps endpoint resilient)
    if f.temperature is None:
        f.temperature = 25.0
    if f.rainfall is None:
        f.rainfall = 400.0

    # ---------- Simple rule-based logic (now considers soil texture + irrigation) ----------
    # Priority 1: pH extremes
    if f.ph < 5.5:
        crop = "Potato"
        reasoning = "Acidic soil favors tubers; potato tolerates lower pH."
    elif f.ph > 8.0 and f.nitrogen < 50:
        crop = "Chickpea"
        reasoning = "Legumes handle alkaline soils and can fix nitrogen when N is low."

    # Priority 2: water + soil texture
    elif f.rainfall >= 600 and f.temperature >= 22 and f.soil_texture in {"clay", "clay_loam"}:
        crop = "Rice"
        reasoning = "High rain/temperature with heavier soils supports paddy."
    elif f.temperature >= 25 and f.rainfall < 300 and f.soil_texture in {"sand", "sandy_loam"}:
        crop = "Pearl Millet"
        reasoning = "Hot and dry with sandy soils → drought-tolerant millets."

    # Priority 3: irrigation availability
    elif f.irrigation_available and 18 <= f.temperature <= 25 and 300 <= f.rainfall <= 700:
        crop = "Wheat"
        reasoning = "Moderate climate with irrigation support suits wheat."

    # Priority 4: generalist fallback
    else:
        # Texture-aware fallback
        if f.soil_texture in {"loam", "silt_loam", "clay_loam"}:
            crop = "Maize"
            reasoning = "Balanced loamy textures with moderate conditions suit maize."
        elif f.soil_texture in {"sand", "sandy_loam"}:
            crop = "Groundnut"
            reasoning = "Light, sandy soils favor groundnut; moderate inputs needed."
        else:
            crop = "Sorghum"
            reasoning = "Stress-tolerant cereal for variable soils and rainfall."

    fert = {
        "N": "Increase" if f.nitrogen < 60 else "Maintain",
        "P": "Increase" if f.phosphorus < 40 else "Maintain",
        "K": "Increase" if f.potassium < 40 else "Maintain",
    }

    tips = [
        "Add compost/green manure to boost organic matter.",
        "Use mulching to conserve moisture and suppress weeds.",
        "Drip irrigation + mulches maximize water-use efficiency.",
        "Annual soil test → adjust N-P-K and pH (lime/gypsum as needed).",
    ]

    # naive confidence proxy
    conf = 0.7 if used_weather else 0.6

    return Prediction(
        crop=crop,
        confidence=conf,
        reasoning=reasoning,
        tips=tips,
        fertilizer_hint=fert,
        used_weather=used_weather,
    )
