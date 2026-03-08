from flask import Flask, request, render_template, jsonify, session
from werkzeug.utils import secure_filename

import torch
import torch.nn as nn
from torchvision import models

import json
import os
import requests

from utils.chatbot_dic import skinbot_info
from utils.image_preprocess import preprocess

# -------------------- APP CONFIG --------------------
app = Flask(__name__)
app.secret_key = "skin_disease_secret_key"

app.config["UPLOAD_FOLDER"] = "static/uploads"
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5MB

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# -------------------- DEVICE --------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -------------------- LOAD CLASS LABELS --------------------
with open(
    r"C:\Users\ahame\OneDrive\Documents\chatbot\output\class_labels.json",
    "r"
) as f:
    CLASS_NAMES = json.load(f)

NUM_CLASSES = len(CLASS_NAMES)

# -------------------- LOAD MODEL --------------------
model = models.mobilenet_v2(weights=None)

model.classifier = nn.Sequential(
    nn.Linear(model.last_channel, 256),
    nn.ReLU(),
    nn.Dropout(p=0.5),
    nn.Linear(256, NUM_CLASSES)
)

model.load_state_dict(
    torch.load(
        r"C:\Users\ahame\OneDrive\Documents\chatbot\output\skin_disease_model2.pth",
        map_location=device
    )
)

model.to(device)
model.eval()

# -------------------- UTILS --------------------
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# ------------------- location ----------------
def is_location_request(message):
    keywords = [
        "nearby dermatologist",
        "dermatologist near me",
        "skin doctor near me",
        "nearby skin doctor",
        "doctor near my location"
    ]
    return any(k in message.lower() for k in keywords)

def find_dermatologists(lat, lng):

    overpass_url = "https://overpass.kumi.systems/api/interpreter"

    query = f"""
    [out:json][timeout:25];
    (
      node["healthcare"="doctor"](around:3000,{lat},{lng});
      node["amenity"="clinic"](around:3000,{lat},{lng});
      node["amenity"="hospital"](around:3000,{lat},{lng});
    );
    out tags center;
    """

    try:
        response = requests.post(
            overpass_url, 
            data={"data":query}, 
            timeout=60
            )

        # Debug output
        print("Response status:", response.status_code)
        print("Response text:", response.text[:200])

        if response.status_code != 200:
            return []

        if not response.text.strip():
            print("Empty response from Overpass")
            return []

        data = response.json()

    except Exception as e:
        print("Overpass API connection failed:", e)
        return []

    doctors = []

    for element in data.get("elements", []):

        name = element.get("tags", {}).get("name", "Unknown Hospital")

        lat = element.get("lat") or element.get("center", {}).get("lat")
        lon = element.get("lon") or element.get("center", {}).get("lon")

        if lat and lon:
            doctors.append({
                "name": name,
                "lat": lat,
                "lon": lon,
                "map_link": f"https://www.google.com/maps?q={lat},{lon}",
            })

    print("Doctors found:", doctors)

    return doctors


# -------------------- ROUTES --------------------

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":

        if "image" not in request.files:
            return render_template("index.html", error="No file uploaded")

        file = request.files["image"]

        if file.filename == "":
            return render_template("index.html", error="No selected file")

        if not allowed_file(file.filename):
            return render_template("index.html", error="Invalid file type")

        filename = secure_filename(file.filename)
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(save_path)

        # ---------- PREPROCESS ----------
        img_tensor = preprocess(save_path, device=device)

        # ---------- PREDICTION ----------
        with torch.no_grad():
            outputs = model(img_tensor)
            probs = torch.softmax(outputs, dim=1)

        confidence, predicted_idx = torch.max(probs, dim=1)
        confidence = confidence.item()
        predicted_idx = predicted_idx.item()

        # ---------- CONFIDENCE SAFETY ----------
        if predicted_idx >= NUM_CLASSES or confidence < 0.5:
            disease = "Unknown_Normal"
        else:
            disease = CLASS_NAMES[predicted_idx]

        session["disease"] = disease

        return render_template(
            "index.html",
            disease=disease,
            confidence=round(confidence * 100, 2),
            image_path="uploads/" + filename
        )

    return render_template("index.html")

# -------------------- CHATBOT ROUTE --------------------
@app.route("/chat", methods=["POST"])
def chat():
    user_msg = request.json.get("message", "").lower()
    disease = session.get("disease")

    if is_location_request(user_msg):
        session["awaiting_location_consent"] = True
        return jsonify({
            "reply": "📍 I can help you find nearby dermatologists. May I access your location?",
        })
    
    if session.get("awaiting_location_consent") and user_msg in ["yes", "ok", "okay", "sure"]:
        session.pop("awaiting_location_consent")
        return jsonify({
            "reply": "📍 Getting your location...",
            "action": "request_location"
        })

    if not disease:
        return jsonify({"reply": "Please upload a skin image first."})

    info = skinbot_info.get(disease, {})

    if "what" in user_msg or "about" in user_msg:
        description = info.get("description", [])
        reply = "".join(description)

    elif "care" in user_msg or "treatment" in user_msg:
        care = info.get("care", [])
        reply = "".join(care)

    elif "food" in user_msg:
        foods = info.get("foods", [])
        reply = "Recommended foods: " + "".join(foods)

    elif "avoid" in user_msg:
        avoids = info.get("avoids", [])
        reply = "Foods to avoid: " + "".join(avoids)

    elif "doctor" in user_msg:
        reply = "Consult a dermatologist if symptoms worsen."

    else:
        reply = "You can ask about symptoms, care, food, or nearby dermatologist."

    return jsonify({"reply": reply})


# ---------------map route ---------------
@app.route("/get_location", methods=["POST"])
def get_location():
    data = request.json or {}
    lat = data.get("lat")
    lng = data.get("lng")
    print("Latitude:", lat)
    print("Longitude:", lng)

    if not lat or not lng:
        return jsonify({"error": "Location not received"}), 400

    doctors = find_dermatologists(lat, lng)
    return jsonify(doctors)

# -------------------- RUN APP --------------------
if __name__ == "__main__":
    app.run(port=8000, debug=True)
