# ReefGuard AI — Complete Windows Setup Guide

### Before You Start (Install these 4 free programs)
1. **Git for Windows** — [git-scm.com](https://git-scm.com/download/win)
2. **Python 3.11** — [python.org](https://www.python.org/downloads/) *(Important: tick **"Add Python to PATH"** during install)*
3. **Node.js (LTS, v20 or v22)** — [nodejs.org](https://nodejs.org/)
4. **Docker Desktop** — [docker.com](https://www.docker.com/products/docker-desktop/) *(Open Docker Desktop and wait until it says **Engine running**)*

---

### Step 1 — Download the Code & Model Weights
Open **PowerShell** and run:
```powershell
git clone https://github.com/DevRushi-engg/ReefGuard-AI.git
cd ReefGuard-AI
```
Download and extract the trained model weights bundle (`reefguard-v0.4.0-models.zip`) directly into `ReefGuard-AI`:
```powershell
Invoke-WebRequest -Uri "https://github.com/DevRushi-engg/ReefGuard-AI/releases/download/v0.4.0/reefguard-v0.4.0-models.zip" -OutFile "reefguard-v0.4.0-models.zip"
Expand-Archive -Path "reefguard-v0.4.0-models.zip" -DestinationPath "." -Force
Remove-Item "reefguard-v0.4.0-models.zip"
```
*(This places all weights inside `ReefGuard-AI\models\v03\`.)*

---

### Step 2 — Generate a `JWT_SECRET` & Configure `.env`
First, generate a secure random `JWT_SECRET` in PowerShell:
```powershell
py -3.11 -c "import secrets; print(secrets.token_urlsafe(36))"
```
Copy the printed string, then create and edit `.env`:
```powershell
Copy-Item .env.example .env
notepad .env
```
In Notepad, update these lines and save (`Ctrl+S`):
```env
JWT_SECRET=paste_your_generated_secret_here
INITIAL_ADMIN_EMAIL=admin@reefguard.local
INITIAL_ADMIN_PASSWORD=ChooseAStrongPassword123

ENABLE_CORAL_DETECTION=true
DETECTOR_WEIGHTS_PATH=./models/v03/detection/yolo11s_coral_gpu.onnx

# Keep false on your very first run so Hugging Face models download automatically
MODEL_OFFLINE=false
```
*(Optional: if you have a Copernicus Marine account, set `ENABLE_COPERNICUS=true` and add `COPERNICUSMARINE_SERVICE_USERNAME` and `COPERNICUSMARINE_SERVICE_PASSWORD`.)*

---

### Step 3 — Install Python & Backend Packages
In PowerShell (inside `ReefGuard-AI`):
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r experiments\requirements-vision.txt
pip install -r backend\requirements.txt
pip check
```
*(If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, then run `.\.venv\Scripts\Activate.ps1` again.)*

---

### Step 4 — Build the Frontend
```powershell
cd frontend
npm ci
npm run build
cd ..
```

---

### Step 5 — Start PostgreSQL, Migrate Database & Launch the App
Make sure **Docker Desktop** is open and running, then run:
```powershell
docker compose up -d db
timeout /t 5
cd backend
..\.venv\Scripts\alembic upgrade head
$env:SERVE_FRONTEND="true"
..\.venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8000
```
*(The first startup takes 2–3 minutes while it downloads pretrained Hugging Face models into `models\hf-cache\`.)*

---

### Step 6 — Open & Initialize Data
1. Open **`http://127.0.0.1:8000`** in Chrome or Edge.
2. Sign in with your `INITIAL_ADMIN_EMAIL` and `INITIAL_ADMIN_PASSWORD`.
3. Open **Climate** in the sidebar and click **Refresh from NOAA** for each region (**Lakshadweep**, **Gulf of Kutch**, **Gulf of Mannar**) to populate the database.

---

### Everyday Startup (Next Time)
Open PowerShell inside `ReefGuard-AI` and run:
```powershell
docker compose up -d db
cd backend
$env:SERVE_FRONTEND="true"
..\.venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8000
```

---

### Optional: Re-Downloading Training Datasets (Only for Re-Training)
You do **not** need raw datasets just to run the app. If you want to inspect or re-train models locally:
```powershell
.\.venv\Scripts\Activate.ps1
python experiments\v03\coralscapes_to_yolo_boxes.py --combine-lwptl
python experiments\v03\bcodmo_noaa_crw_match.py
```
