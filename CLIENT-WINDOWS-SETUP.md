# ReefGuard AI — Client Setup on Windows

This guide installs ReefGuard AI from GitHub on a Windows 10/11 x64 computer. It uses the published v0.4.0 model release for the local YOLO detector and downloads the pinned Hugging Face models on first launch.

> **Scope:** This is an experimental research tool, not an ecological diagnosis service or an official NOAA product. It runs locally and binds to `127.0.0.1`; do not expose it to a network.

## What the GitHub checkout contains

The repository intentionally does not track local model weights, `.env`, uploads, database files, or generated `artifacts/`. A GitHub clone alone is therefore incomplete. Download the matching model bundle in Step 3. This restores model files under `models/v03/`, including the YOLO11s ONNX detector. The Hugging Face ViT, SegFormer, and SAM2 models are downloaded from their pinned revisions the first time the app starts.

The GitHub release currently named **ReefGuard AI v0.4.0 — Complete Release & Model Weights** publishes `reefguard-v0.4.0-models.zip` (about 104 MiB). Use the release asset, not GitHub's automatic “Source code” archive: [v0.4.0 release](https://github.com/DevRushi-engg/ReefGuard-AI/releases/tag/v0.4.0).

## 1. Install prerequisites

Install these applications, then reopen PowerShell:

- Git for Windows.
- 64-bit Python 3.11. The repository's Python environment was developed with Python 3.11.
- Node.js 22 LTS and npm. Node is needed to build the web interface once.
- Docker Desktop with its WSL 2 backend enabled and running. PostgreSQL runs in the local Docker container.

Official downloads: [Python for Windows](https://www.python.org/downloads/windows/), [Node.js](https://nodejs.org/en/download/), and [Docker Desktop for Windows](https://docs.docker.com/desktop/setup/install/windows-install/).

Check that PowerShell can find the tools:

```powershell
git --version
py -3.11 --version
node --version
npm --version
docker compose version
```

Use Docker Desktop on a supported desktop Windows installation. It is not supported on Windows Server. Docker's Windows requirements and WSL 2 setup are documented in the [Docker Desktop install guide](https://docs.docker.com/desktop/setup/install/windows-install/).

## 2. Clone the repository

Open PowerShell in a folder where the client account can write files:

```powershell
git clone https://github.com/DevRushi-engg/ReefGuard-AI.git
Set-Location ReefGuard-AI
git checkout main
git pull
```

Do not run the Bash scripts in `scripts/` from native PowerShell. The commands in this guide perform the equivalent Windows steps.

## 3. Download and verify the YOLO model bundle

Run this from the repository root. The archive expands into `models\v03\`:

```powershell
$modelZip = Join-Path $PWD 'reefguard-v0.4.0-models.zip'
$modelUrl = 'https://github.com/DevRushi-engg/ReefGuard-AI/releases/download/v0.4.0/reefguard-v0.4.0-models.zip'
Invoke-WebRequest -Uri $modelUrl -OutFile $modelZip
Expand-Archive -LiteralPath $modelZip -DestinationPath $PWD -Force
Remove-Item -LiteralPath $modelZip
```

Confirm the detector files exist and match the SHA-256 recorded in the model metadata:

```powershell
$detector = '.\models\v03\detection\yolo11s_coral_gpu.onnx'
$metadata = Get-Content '.\models\v03\detection\yolo11s_coral_gpu.json' -Raw | ConvertFrom-Json
if (-not (Test-Path $detector)) { throw "Missing YOLO detector: $detector" }
$actual = (Get-FileHash -LiteralPath $detector -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actual -ne $metadata.sha256.ToLowerInvariant()) { throw 'YOLO model checksum mismatch; do not enable detection.' }
"YOLO model verified: $actual"
```

If the archive or either detector file is missing, stop here. Do not enable YOLO with a different model or guessed path.

## 4. Create local configuration and administrator account

Create the private configuration file and a random signing secret:

```powershell
Copy-Item .env.example .env
$jwtSecret = py -3.11 -c "import secrets; print(secrets.token_urlsafe(48))"
notepad .env
```

In `.env`, set these values, replacing the example administrator password with a unique password:

```dotenv
JWT_SECRET=<paste the generated secret>
INITIAL_ADMIN_EMAIL=admin@reefguard.local
INITIAL_ADMIN_PASSWORD=<choose a unique strong password>
ENABLE_CORAL_DETECTION=true
DETECTOR_WEIGHTS_PATH=./models/v03/detection/yolo11s_coral_gpu.onnx
MODEL_OFFLINE=false
ENABLE_COPERNICUS=false
```

Keep the PostgreSQL defaults from `.env.example` for a local demo. Compose binds PostgreSQL to `127.0.0.1`; do not change the bind address or expose port 5432. Do not share `.env` or commit it to GitHub.

`MODEL_OFFLINE=false` lets the pinned Hugging Face models download on first startup. Keep the computer online during that first launch. After all models have loaded successfully once, you may set `MODEL_OFFLINE=true` for offline inference; NOAA refresh still needs internet access.

## 5. Install Python dependencies

Create a project-local virtual environment. To avoid changing PowerShell's script execution policy, call the environment's Python executable directly:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

Install CPU-only PyTorch, then the repository's vision and backend dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r experiments\requirements-vision.txt
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Use CPU mode for the first installation. The app defaults to `MODEL_DEVICE=cpu`; a CUDA/GPU setup needs a separate compatibility check for the client's exact GPU and driver.

## 6. Build the frontend

```powershell
Push-Location frontend
npm ci
npm run build
Pop-Location
```

## 7. Start PostgreSQL and prepare the database

Open Docker Desktop and wait until it reports that the engine is running, then run:

```powershell
docker compose up -d db
```

Wait for PostgreSQL to become ready:

```powershell
$ready = $false
for ($i = 0; $i -lt 30; $i++) {
    docker compose exec -T db pg_isready -U reefguard -d reefguard
    if ($LASTEXITCODE -eq 0) { $ready = $true; break }
    Start-Sleep -Seconds 1
}
if (-not $ready) { throw 'PostgreSQL did not become ready. Check Docker Desktop and run docker compose logs db.' }
```

Apply the schema migrations:

```powershell
Push-Location backend
..\.venv\Scripts\alembic.exe upgrade head
Pop-Location
```

## 8. Start ReefGuard AI

Run this from the repository root. Keep this PowerShell window open while using the app:

```powershell
Push-Location backend
$env:SERVE_FRONTEND = 'true'
..\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
```

The first startup downloads and loads the pinned Hugging Face models. It can take several minutes and use several gigabytes of RAM. Wait for the server to finish starting before opening the web address. Model downloads are cached under `models\hf-cache\`.

Open <http://127.0.0.1:8000>, then sign in with the administrator email and password from `.env`.

## 9. Verify that YOLO is actually available

In a second PowerShell window, check backend health:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/v1/health |
    ConvertTo-Json -Depth 10
```

In the JSON, find the `coral_detection` capability. It must report `status: ready` and `liveIntegrated: true`. The metadata file must report `gatePassed: true`. If it says `disabled`, `unavailable`, or `failed`, the New Survey page will not offer detection. Check `.env`, the detector path, checksum output from Step 3, and the server startup log; do not interpret the absence of the detection control as a successful setup.

Then sign in, open **New Survey**, upload an image, and use the detector suggestion only as a crop candidate. A person must still confirm the hard-coral crop before the health model analyzes it.

## 10. Fetch NOAA observations

The new database starts without NOAA station history. While signed in, open **Climate** and refresh each supported station: Lakshadweep, Gulf of Kutch, and Gulf of Mannar. This requires internet access. The app stores successful station snapshots in the local PostgreSQL database for later cached reads.

## Everyday startup and shutdown

Start Docker Desktop, then in PowerShell from the repository root:

```powershell
docker compose up -d db
Push-Location backend
$env:SERVE_FRONTEND = 'true'
..\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
```

Stop the app with `Ctrl+C`. PostgreSQL can remain running, or stop it without deleting its data:

```powershell
docker compose stop db
```

Do not run `docker compose down -v`: it deletes the database volume and all saved surveys and NOAA cache data.

## What may be unavailable from a GitHub-only setup

- The YOLO detector requires the separate v0.4.0 release model bundle and the `.env` settings above. A plain Git clone does not contain its weights.
- M1, SegFormer, and SAM2 model files are downloaded from Hugging Face on first start. They need internet access and their upstream licenses remain applicable.
- NOAA station charts have no initial cache. Refresh stations after first login.
- Copernicus Marine is optional, disabled by default, and requires the client's own credentials.
- Some research/evaluation panels depend on generated files under `artifacts/`, which are not included in the GitHub source or v0.4.0 model bundle. The health/capabilities response is authoritative: a feature that reports unavailable is not installed and must not be presented as working.
- The repository's Python dependency files use version ranges. The CPU setup above is a practical install path, not a claim that this exact guide has been validated on every Windows machine. If a dependency install fails, save the full error and the outputs of `python --version`, `python -m pip freeze`, and `docker compose version` before changing package versions.

## Troubleshooting YOLO

| Reported state / symptom | Check |
|---|---|
| `disabled` | Confirm `ENABLE_CORAL_DETECTION=true` is in the root `.env`; restart Uvicorn after editing. |
| `DETECTION_WEIGHTS_MISSING` | Confirm `DETECTOR_WEIGHTS_PATH=./models/v03/detection/yolo11s_coral_gpu.onnx` and that the file exists under the repository root. |
| `DETECTION_CHECKSUM_MISMATCH` | Re-download and re-extract the release asset; rerun the SHA check in Step 3. |
| `DETECTION_UNSAFE_FORMAT` | The service requires the release `.onnx` file. Do not point it at `.pt` weights. |
| `failed` or `DETECTION_SCHEMA_MISMATCH` | Preserve the startup log and health JSON. Do not substitute generic COCO weights. |
| UI still has no detection control | Verify `status: ready` and `liveIntegrated: true` in `/api/v1/health`, then sign out and back in or reload the page. |

## Backups and data location

The Docker named volume stores PostgreSQL data, including saved surveys and refreshed NOAA snapshots. Use the repository's `scripts\backup_restore.sh` only from a compatible Bash shell (for example Git Bash); it is not a PowerShell script. Before handing over or moving a working installation, create and verify a database backup. Never send the client's `.env` or uploads with a backup unless they explicitly authorize that transfer.
