import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

with open(Path(__file__).parent / "random.pkl", "rb") as f:
    model = pickle.load(f)

# The pickle stores no encoders. These lists assume LabelEncoder (alphabetical order):
# a value's position in the list is the number sent to the model.
CHOICES = {
    "Gender": ["Female", "Male"],
    "Blood Type": ["A+", "A-", "AB+", "AB-", "B+", "B-", "O+", "O-"],
    "Medical Condition": ["Arthritis", "Asthma", "Cancer", "Diabetes", "Hypertension", "Obesity"],
    "Insurance Provider": ["Aetna", "Blue Cross", "Cigna", "Medicare", "UnitedHealthcare"],
    "Admission Type": ["Elective", "Emergency", "Urgent"],
    "Medication": ["Aspirin", "Ibuprofen", "Lipitor", "Paracetamol", "Penicillin"],
}

# name: (min, max, step, example)
NUMBERS = {
    "Age": (1, 120, "1", "45"),
    "Billing Amount": (-3000, 100000, "0.01", "25000"),
    "Room Number": (101, 500, "1", "250"),
}

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Test Result Predictor</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; color: #172b3a;
         background: linear-gradient(135deg, #0f766e, #1e3a8a); min-height: 100vh; padding: 32px 16px; }
  .card { max-width: 780px; margin: auto; background: #fff; border-radius: 20px; overflow: hidden;
          box-shadow: 0 24px 60px rgba(0,0,0,.3); }
  header { padding: 28px 32px; background: #f0fdfa; border-bottom: 1px solid #d5efe9; }
  h1 { font-size: 1.7rem; color: #0f766e; }
  header p { margin-top: 6px; color: #52677a; }
  form { padding: 28px 32px; display: grid; grid-template-columns: repeat(2, 1fr); gap: 18px; }
  label { display: block; font-size: .85rem; font-weight: 600; margin-bottom: 6px; }
  input, select { width: 100%; padding: 12px; font: inherit; border: 1px solid #cbd8e1;
                  border-radius: 10px; background: #fbfdff; }
  input:focus, select:focus { outline: 3px solid #99f6e4; border-color: #0f766e; }
  button { grid-column: 1 / -1; padding: 14px; font: inherit; font-weight: 700; color: #fff; border: 0;
           border-radius: 10px; cursor: pointer; background: linear-gradient(90deg, #0f766e, #1d4ed8); }
  button:hover { filter: brightness(1.1); }
  .result, .error { margin: 28px 32px 0; padding: 20px; border-radius: 14px; }
  .result { background: #eef6ff; border-left: 6px solid #1d4ed8; }
  .result h2 { margin-bottom: 14px; }
  .error { background: #fef2f2; border-left: 6px solid #dc2626; }
  .row { display: grid; grid-template-columns: 110px 1fr 48px; gap: 10px; align-items: center;
         margin-top: 8px; font-size: .9rem; }
  .bar { height: 10px; background: #dbe5f0; border-radius: 9px; overflow: hidden; }
  .bar span { display: block; height: 100%; background: #0f766e; }
  footer { padding: 0 32px 24px; font-size: .8rem; color: #6b7f90; text-align: center; }
  @media (max-width: 600px) { form { grid-template-columns: 1fr; } header, form { padding: 22px; } }
</style>
</head>
<body>
<main class="card">
  <header>
    <h1>&#129658; Test Result Predictor</h1>
    <p>Enter the patient details to get the model's prediction.</p>
  </header>

  {% if error %}<div class="error">{{ error }}</div>{% endif %}

  {% if prediction %}
  <div class="result">
    <h2>Predicted: {{ prediction }}</h2>
    {% for name, pct in scores %}
    <div class="row">
      <span>{{ name }}</span>
      <div class="bar"><span style="width: {{ pct }}%"></span></div>
      <span>{{ pct }}%</span>
    </div>
    {% endfor %}
  </div>
  {% endif %}

  <form method="post">
    {% for name in features %}
    <div>
      <label for="{{ name }}">{{ name }}</label>
      {% if name in choices %}
      <select id="{{ name }}" name="{{ name }}" required>
        {% for option in choices[name] %}
        <option {% if values.get(name) == option %}selected{% endif %}>{{ option }}</option>
        {% endfor %}
      </select>
      {% else %}
      {% set low, high, step, example = numbers[name] %}
      <input id="{{ name }}" name="{{ name }}" type="number" min="{{ low }}" max="{{ high }}"
             step="{{ step }}" value="{{ values.get(name, example) }}" required>
      {% endif %}
    </div>
    {% endfor %}
    <button type="submit">Predict Result</button>
  </form>
  <footer>For learning and demonstration only. This is not medical advice.</footer>
</main>
</body>
</html>
"""


def encode(form):
    """Turn the submitted form into one row in the model's column order."""
    row = {}
    for name in model.feature_names_in_:
        if name in CHOICES:
            row[name] = CHOICES[name].index(form[name])
        else:
            low, high = NUMBERS[name][:2]
            value = float(form[name])
            if not low <= value <= high:
                raise ValueError(name)
            row[name] = value
    return pd.DataFrame([row])


@app.route("/", methods=["GET", "POST"])
def home():
    prediction, scores, error, status = None, [], None, 200
    if request.method == "POST":
        try:
            probs = model.predict_proba(encode(request.form))[0]
            prediction = model.classes_[probs.argmax()]
            scores = [(c, round(float(p) * 100)) for c, p in zip(model.classes_, probs)]
        except (KeyError, ValueError):
            error, status = "Please check that every field has a valid value.", 400
    page = render_template_string(
        PAGE, features=model.feature_names_in_, choices=CHOICES, numbers=NUMBERS,
        values=request.form, prediction=prediction, scores=scores, error=error,
    )
    return page, status


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
