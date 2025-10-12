from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

app = Flask(__name__)
CORS(app)

# Load model and tokenizer
MODEL_PATH = "mental_model"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

# Labels from config.json
labels = [
    "Anxiety",
    "Bipolar",
    "Depression",
    "Normal",
    "Personality disorder",
    "Stress",
    "Suicidal"
]

# Advice for each category
advice_map = {
    "Anxiety": "It’s okay to feel worried sometimes. Try relaxation techniques like deep breathing or meditation. If anxiety affects daily life, consider speaking with a professional.",
    "Normal": "Your mental state appears balanced. Keep maintaining healthy routines like exercise, good sleep, and social connections.",
    "Depression": "Persistent sadness or loss of interest can be overwhelming. Reach out to a trusted person or counselor. Therapy and medical support can make a big difference.",
    "Suicidal": "If you are thinking about harming yourself, seek help immediately. Call your local emergency number or a suicide prevention hotline (India: +91-9152987821). You are not alone.",
    "Stress": "Stress is common, but unmanaged stress can harm health. Take breaks, organize tasks, and try relaxation activities. Seek counseling if it persists.",
    "Bipolar": "Mood swings can feel overwhelming. Regular routines, prescribed medication, and professional support are very important.",
    "Personality disorder": "Personality patterns can affect relationships and daily life. Therapy (like CBT/DBT) can help build healthier coping strategies. Reach out to a professional."
}

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "")

    if not text.strip():
        return jsonify({"error": "No text provided"}), 400

    # Tokenize and predict
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1).tolist()[0]

    prediction_idx = int(torch.argmax(outputs.logits, dim=1))
    prediction_label = labels[prediction_idx]

    # Add advice
    advice_text = advice_map.get(prediction_label, "Take care of your mental health and seek professional help if needed.")

    response = {
        "prediction": prediction_label,
        "probs": {labels[i]: float(probs[i]) for i in range(len(labels))},
        "advice": advice_text
    }
    return jsonify(response)

if __name__ == "__main__":
    app.run(debug=True)
