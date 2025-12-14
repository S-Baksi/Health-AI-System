from flask import Flask, render_template, request, jsonify
import numpy as np
import pickle
import shap
import os
from groq import Groq

# -------------------------
# Flask App
# -------------------------
app = Flask(__name__)

# -------------------------
# Groq Client
# -------------------------
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# -------------------------
# Load ML model
# -------------------------
with open("stress_xgb_tuned_model.pkl", "rb") as f:
    model = pickle.load(f)

# SHAP explainer
explainer = shap.TreeExplainer(model)

# -------------------------
# Feature names (ORDER MATTERS)
# -------------------------
FEATURE_NAMES = [
    "BMI_index",
    "Age",
    "Type of skins (dry:0, normal:1, oily:2, combination:3, sensitive:4)",
    "A365",
    "M",
    "T",
    "A460",
    "Anadn",
    "delta",
    "Kv100",
    "Gender (0 for Male and 1 for Female)"
]

# -------------------------
# Helper Functions
# -------------------------
def extract_shap_insights(shap_values, top_k=3):
    sorted_items = sorted(shap_values.items(), key=lambda x: x[1])
    positive = [k for k, v in sorted_items[-top_k:] if v > 0]
    negative = [k for k, v in sorted_items[:top_k] if v < 0]
    return positive, negative


def generate_llm_explanation(result):
    try:
        positive, negative = extract_shap_insights(result["shap_values"])

        prompt = f"""
You are a friendly health assistant.

Rules:
- Do not diagnose diseases.
- Do not mention AI, machine learning, SHAP, or probabilities.
- Use simple, reassuring language.
- Explain results clearly to non-technical users.
- Give practical lifestyle advice.

Health assessment result: {result['prediction']}

Factors supporting good health:
{positive}

Factors that may need attention:
{negative}

Explain clearly:
1. What this result means
2. What is going well
3. What to be mindful of
4. Simple lifestyle advice
5. A reassuring closing message
"""

        response = client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[
                {"role": "system", "content": "You are a calm and reassuring health assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.4,
            max_tokens=500
        )

        return response.choices[0].message.content

    except Exception as e:
        print("Groq error:", e)
        return None

# -------------------------
# Routes
# -------------------------
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        features = {}
        input_data = []

        for feature in FEATURE_NAMES:
            value = float(request.form.get(feature))
            features[feature] = value
            input_data.append(value)

        X = np.array(input_data).reshape(1, -1)

        # Prediction
        proba = model.predict_proba(X)[0]
        pred_class = np.argmax(proba)
        prediction_label = "Normal" if pred_class == 0 else "Abnormal"

        # SHAP values
        shap_vals = explainer.shap_values(X)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]

        shap_dict = {
            FEATURE_NAMES[i]: float(shap_vals[0][i])
            for i in range(len(FEATURE_NAMES))
        }

        ml_result = {
            "prediction": prediction_label,
            "features": features,
            "shap_values": shap_dict
        }

        # LLM Explanation
        llm_response = generate_llm_explanation(ml_result)

        return jsonify({
            "prediction": prediction_label,
            "explanation": llm_response
        })

    except Exception as e:
        return jsonify({"error": str(e)})

# -------------------------
# Run Server
# -------------------------
if __name__ == "__main__":
    app.run(debug=True)
