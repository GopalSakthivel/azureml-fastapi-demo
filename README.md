# Azure ML FastAPI Demo

This repository demonstrates a **full end-to-end MLOps workflow** using:

- A small **scikit-learn model** trained on Iris dataset (`train.py`)
- **FastAPI** for local model inference (`app/main.py`)
- **Azure ML Managed Online Endpoint** for production-grade deployment
- **GitHub Actions** for CI/CD automation (`.github/workflows/azure-ml-deploy.yml`)

---

## 🔹 Project Structure

azureml-fastapi-demo/
├─ .github/workflows/azure-ml-deploy.yml # CI/CD workflow
├─ app/main.py # FastAPI app for local testing
├─ scoring/score.py # Azure ML scoring script
├─ scoring/conda.yml # Azure ML environment
├─ azureml/endpoint.yml # Online endpoint definition
├─ azureml/deployment.yml.template # Deployment template
├─ train.py # Train & save model
├─ test/sample_request.json # Sample inference request
├─ requirements.txt # Python dependencies
└─ README.md # Project explanation


---

## 🔹 Local Setup & Testing

1. Create a virtual environment and install dependencies:
```
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows
pip install -r requirements.txt
Train the model:

python train.py
Start FastAPI locally:


uvicorn app.main:app --reload --port 8000
Test prediction endpoint:


curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d @test/sample_request.json
	 
🔹 GitHub Actions CI/CD
The workflow automatically:

Trains the model (train.py)

Registers it in Azure ML (az ml model create)

Creates an Azure ML Managed Online Endpoint

Deploys the scoring script and environment as an online deployment

Sends a test request to verify the endpoint

Workflow file: .github/workflows/azure-ml-deploy.yml

Required GitHub Secrets
AZURE_CREDENTIALS → JSON from Azure service principal

AZURE_RESOURCE_GROUP → Azure ML resource group

AZURE_WORKSPACE → Azure ML workspace name

🔹 Azure ML Endpoint Details
Endpoint name: fastapi-demo-endpoint

Authentication: Key-based

Deployment name: blue

Compute: Standard_DS2_v2 (1 instance recommended for demos)

Scoring script: scoring/score.py

Environment: scoring/conda.yml

The endpoint can be invoked with the same JSON format as the local FastAPI app.

