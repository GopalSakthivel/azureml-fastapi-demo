# scoring/score.py
import os
import json
import joblib
import numpy as np

model = None

def init():
    global model
    model_dir = os.environ.get("AZUREML_MODEL_DIR", None)
    if model_dir:
        candidate = os.path.join(model_dir, "model.joblib")
    else:
        candidate = os.path.join(".", "model", "model.joblib")
    model = joblib.load(candidate)

def run(request):
    # request comes as JSON (either dict or raw string)
    if isinstance(request, str):
        data = json.loads(request)
    else:
        data = request
    X = np.array(data.get("input"))
    preds = model.predict(X).tolist()
    return {"predictions": preds}
