# Developer guide

This guide is for someone joining the lab who needs to run the Water Droplet
app and change its code. It covers three things:

1. [What the app does](#1-what-the-app-does), end to end.
2. [What you need to run it](#2-requirements) and [how to run it](#3-how-to-run),
   with [Docker](#31-docker) or from source.
3. [What each source file does](#4-what-each-source-file-does).

The [README](README.md) is the short version of section 3, and
[CONTRIBUTING.md](CONTRIBUTING.md) has the rules for branches, pull requests and
tests. This guide describes the code on `main`.

## 1. What the app does

The app finds water and ice droplets in microscope videos of condensation and
freezing, and measures them. You give it the path of a video (or of a folder of
videos) on the machine the server runs on. It then:

1. **Samples one frame per second of video.** The stride is the video's frame
   rate, rounded (a 30 fps video uses every 30th frame). Processed frames are
   numbered 1, 2, 3, …, so a frame number is roughly the time in seconds.
2. **Segments each sampled frame** with a YOLO segmentation model (Ultralytics),
   4 frames at a time, at image size 640, keeping up to 2,000 droplets per
   frame. Each droplet gets a class (`water` or `ice`), a confidence and a mask.
3. **Measures every frame:** water and ice counts, the percentage of the image
   each covers, the uncovered ("void") percentage, the mean confidence, how many
   pairs of droplets overlap (water–water, ice–ice, water–ice), and, if you give
   a scale in µm per pixel, the mean droplet area and diameter in µm.
4. **Writes results next to the video:** an Excel summary, chart images,
   optionally an overlay video with the masks drawn on, and optionally one Excel
   file per checkpoint frame listing every droplet (see
   [3.5](#35-what-the-app-writes)).
5. **Streams progress to the browser** while it works, then shows a summary
   page with interactive charts.

```
Browser (React)                         Flask server (droplet_backend)
───────────────                         ──────────────────────────────
HomePage form ── POST /api/process ──▶  routes.api_process: checks the path,
                                         starts a worker thread, returns task_id
             ◀── GET /api/events/<id> ── worker → pipeline.process_video()
                 (Server-Sent Events:      frames → model.predict() → masks/metrics
                  progress, then results)  → Excel, PNG charts, overlay video
SummaryPage charts (Plotly)
```

## 2. Requirements

### Hardware

- **An NVIDIA GPU is strongly recommended.** The server picks the GPU
  automatically if PyTorch can see one and falls back to the CPU silently if it
  can't. The CPU works but is far slower.
- The pinned PyTorch build uses CUDA 12.8, which supports recent cards
  (including the RTX 5090 on the lab box).
- Dense frames with thousands of droplets need a lot of memory in **Full**
  output mode (contour and overlap measurements for every droplet).
- Disk space next to your videos: every output is written beside the input.

### Software

| What | Version | Needed for |
|---|---|---|
| Python | 3.13 | the backend (`requires-python = ">=3.13"`) |
| Python packages | pinned in `backend/requirements.txt` | the backend; see below |
| Node.js + npm | Node 22 | building the web UI (plotly.js 4 requires Node ≥ 22) |
| `libgl1`, `libglib2.0-0` | any | OpenCV on minimal Linux installs (containers, CI) |
| Docker + NVIDIA Container Toolkit | any recent | only for the Docker route |

Key Python packages (all pinned exactly in `backend/requirements.txt`): torch
2.10.0 and torchvision 0.25.0, ultralytics 8.3.227, opencv-python 4.10.0.84,
numpy 2.2.6, pandas, openpyxl, matplotlib, Flask 3.1 and flask-cors. **Keep the
pins.** The test suite compares outputs against recorded results value for
value (the "golden masters"), so upgrading torch or OpenCV can change numbers
and must be re-validated (see [3.6](#36-running-the-tests)).

Key JavaScript packages (`frontend/package.json`): React 19, Material UI 7,
plotly.js 4 with react-plotly.js, built with Vite 7.

### Files that are not code

- **Model weights:** `backend/app_root/weights_DP(8).pt` is in git and is the
  default. Point `DROPLET_WEIGHTS_PATH` at another file to use different
  weights.
- **Test video:** the GPU tests need `Test_videos/10 seconds.mp4` at the repo
  root (or `DROPLET_GOLDEN_VIDEO` set to its path). It is not in git; ask the
  lab for it. Without it those tests are skipped, not failed.

## 3. How to run

There are two routes. **Docker** runs the released image and needs no Python or
Node setup; use it to deploy on the lab box. **From source** is for changing the
code.

### 3.1 Docker

Docker runs the app from a ready-made image, so the machine needs no Python,
Node or package setup. Use it to deploy the app on the lab box.

#### What the image is

Every merge to `main` makes GitHub Actions (`.github/workflows/release.yml`)
build the image and publish it as
`ghcr.io/koncordantlab/water-droplet-segmentation` with two tags:

- `latest`: the newest merge;
- `sha-<commit>`: one tag per merge, named after the first 7 characters of the
  merge commit (for example `sha-4d139bb`), kept so you can roll back.

The image holds Python 3.13, CUDA 12.8 PyTorch, the pinned packages, the
`droplet_backend` server and the built UI. It never holds weights, videos or
tests. The weights file and your video folder are mounted into the container
from the host when it starts.

#### What the host needs (once)

- Docker with the Compose plugin (`docker compose version` should work).
- An NVIDIA driver and the NVIDIA Container Toolkit, so containers can use the
  GPU. Its one-time setup, `sudo nvidia-ctk runtime configure --runtime=docker`
  followed by a Docker restart, needs an administrator.
- Access to the image. While the package on GitHub is private, log in once with
  a GitHub personal access token (classic) that has the `read:packages` scope:

  ```bash
  docker login ghcr.io -u <your-github-username>   # paste the token as the password
  ```

#### Configure: `deploy/.env`

Copy the template and edit it. `deploy/.env` is ignored by git, so each machine
keeps its own.

```bash
cp deploy/.env.example deploy/.env
```

| Setting | Example | Meaning |
|---|---|---|
| `WEIGHTS_FILE` | `/home/me/Water-Droplet-Segmentation/backend/app_root/weights_DP(8).pt` | Absolute path of the weights file on the host. Mounted read-only into the container. |
| `VIDEO_ROOT` | `/home/me` | The folder tree the app may read videos from. Mounted at the **same path** inside the container, read-write, so a path you copy from the host works unchanged in the UI and outputs land next to the videos as usual. Only paths under it are accepted. |
| `DEPLOY_UID`, `DEPLOY_GID` | output of `id -u`, `id -g` | The container runs as this user, so the files it writes belong to you, not to root. |
| `IMAGE_TAG` | `latest` | Which image to run: `latest`, a `sha-<commit>` tag to roll back, or `local` for an image you built yourself. |

Compose refuses to start if a setting is missing or if `WEIGHTS_FILE` or
`VIDEO_ROOT` does not exist, and says which one.

#### Start it

Port 8050 must be free, so first stop any `python -m droplet_backend` you
started by hand. Then:

```bash
deploy/update.sh
```

This pulls the image named by `IMAGE_TAG`, starts the container in the
background, and waits (up to 2 minutes) until its health check passes; the
check calls `/api/status` every 30 seconds. Open <http://localhost:8050> and
use the app as in [3.3](#33-using-the-app); from another computer, use the SSH
tunnel in [3.2](#32-from-source). The container restarts by itself after a
crash or a reboot until you stop it.

#### Everyday commands

Run these from the `deploy/` folder, which is where Compose finds its settings
(or add `-f deploy/docker-compose.yml` from the repo root):

```bash
docker compose ps          # is it running, and healthy?
docker compose logs -f     # the server's output (Ctrl-C stops following, not the app)
docker compose restart     # restart the app
docker compose down        # stop and remove the container (results on disk are untouched)
```

#### Update after a merge

Wait until the Release workflow of the merge has finished (the repository's
Actions tab), then run `deploy/update.sh` again. It pulls the new `latest` and
replaces the running container.

#### Roll back

Set `IMAGE_TAG=sha-<commit>` in `deploy/.env` to the last good merge and run
`deploy/update.sh`. Set it back to `latest` when the problem is fixed.

#### Check an image on the GPU

```bash
deploy/validate.sh latest   # or a sha-<commit> tag, or local
```

This runs the GPU test suite, including the golden comparisons and the
~10-minute slow one, inside the image. It runs the tests of **your checkout**,
so check out the commit the image was built from first. It also needs the test
video at `Test_videos/10 seconds.mp4` in that checkout: without it the golden
tests are skipped and the run still ends with "PASSED", so read the summary
line for skips. Run it on an idle GPU.

#### Build an image yourself

To try a change in Docker before it is merged, build from the repo root (about
10 minutes the first time):

```bash
docker build -t ghcr.io/koncordantlab/water-droplet-segmentation:local .
```

Set `IMAGE_TAG=local` in `deploy/.env` and start it with
`docker compose up -d --wait` from `deploy/`. Don't use `deploy/update.sh` for
this: it tries to pull `local` from GitHub, which fails.

#### Run the image without Compose

On another machine, one `docker run` does the same as the Compose file (quote
paths that contain brackets or spaces):

```bash
docker run --rm --init --gpus all -p 127.0.0.1:8050:8050 --user "$(id -u):$(id -g)" \
  -v "/path/to/weights_DP(8).pt:/weights/model.pt:ro" -e DROPLET_WEIGHTS_PATH=/weights/model.pt \
  -v /data/videos:/data/videos -e DROPLET_VIDEO_ROOTS=/data/videos \
  ghcr.io/koncordantlab/water-droplet-segmentation:latest
```

#### When something goes wrong

| Symptom | Likely cause |
|---|---|
| `unauthorized` or `denied` when pulling | Not logged in to `ghcr.io`, or the token lacks `read:packages`. |
| `could not select device driver "" with capabilities: [[gpu]]` | The NVIDIA Container Toolkit is missing or Docker was not restarted after its setup. |
| `bind source path does not exist` | A typo in `WEIGHTS_FILE` or `VIDEO_ROOT`. |
| `address already in use` for port 8050 | Another server, often a hand-started `python -m droplet_backend`, holds the port. |
| The UI says the path is outside the allowed video directories | The video is not under `VIDEO_ROOT`. |
| Output files belong to root or can't be written | `DEPLOY_UID`/`DEPLOY_GID` are wrong, or that user can't write to the video's folder. |
| The app stays "starting" or "unhealthy" | Read `docker compose logs`. |

### 3.2 From source

**Backend.** From `backend/`:

```bash
python3.13 -m venv .venv && source .venv/bin/activate
# GPU machines: install the CUDA 12.8 build of torch first (as the Dockerfile does)
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install pytest ruff   # only for running the tests and the linter
```

A conda environment with Python 3.13 works the same way.

**Web UI.** From `frontend/`, build it once and let the backend serve it:

```bash
npm install
npm run build        # writes frontend/build/, which the backend finds on its own
```

**Start the server** from `backend/`:

```bash
python -m droplet_backend
```

Open <http://localhost:8050>. The weights load on the first job, not at start-up,
so the first run takes a few seconds longer.

Settings are environment variables, all optional; the README has the full table.
The two you are most likely to need:

- `DROPLET_VIDEO_ROOTS`: the folders the server may read videos from,
  separated by `:`. The default is your home folder; a path outside every root
  is refused with HTTP 403.
- `DROPLET_PORT` / `DROPLET_HOST`: where the server listens (default
  `127.0.0.1:8050`, this machine only).

**Working on the UI.** Run the Vite dev server with hot reload instead of
rebuilding: create `frontend/.env` containing
`REACT_APP_BACKEND_API_URL=http://localhost:8050/api` (copy
`frontend/.env.example`), keep the backend running, then `npm start` and open
<http://localhost:3000>.

**Using it from another computer.** The server listens on `127.0.0.1` only. From
your laptop, forward the port over SSH and open <http://localhost:8050> locally:

```bash
ssh -L 8050:localhost:8050 <user>@<lab-box>
```

### 3.3 Using the app

The home page has one form:

| Field | Sent as | Meaning |
|---|---|---|
| Video path (type it, or click the cloud image to get a prompt) | `video_path` | A video file, or a folder: every video directly inside it (`.mp4 .avi .mov .mkv .m4v .wmv`, not subfolders) is processed in turn. The path is on the **server's** disk. |
| Save Segmentation overlay video | `save_overlay` | Also write a copy of the video (sampled frames, 10 fps) with water drawn in red and ice in green; overlapping pairs are blue (water–water), orange (ice–ice) or yellow (water–ice). Slower. |
| Droplet size distribution every N frames | `dist_interval` | 0 = off. Otherwise, at processed frames N, 2N, 3N, … and the last frame, compute droplet-size histograms and write one Excel file per such frame listing every droplet. |
| Output detail | `output_mode` | `full`: every shape measurement, in pixels. `basic`: sizes only, plus µm columns; much faster on dense frames. Only affects the per-droplet Excel files. |
| Scale (µm per pixel) | `um_per_px` | Optional. Enables the µm columns; without it they are empty. |

A progress bar with a time estimate stays up while the job runs. The summary
page then shows water/ice percentage and overlap counts per frame (a slider
limits them to the first N frames), four donut charts, the size-distribution
histograms if you asked for them, a one-sentence summary and the raw per-frame
numbers. "Back to Home" starts over; reloading the summary page loses the
results, because nothing is stored on the server.

### 3.4 Calling the API without the UI

The UI uses four endpoints, which scripts can call directly:

```bash
# start a job; returns {"status": "ok", "task_id": "..."} with HTTP 202
curl -s -X POST http://localhost:8050/api/process \
     -H 'Content-Type: application/json' \
     -d '{"video_path": "/home/me/videos/run1.mp4", "save_overlay": false,
          "dist_interval": 10, "output_mode": "basic", "um_per_px": 0.32}'

# follow progress (Server-Sent Events); near the end, a "completed" event and a
# "finished" event carry the results, then {"status": "closed"} ends the stream
curl -N http://localhost:8050/api/events/<task_id>

curl http://localhost:8050/api/status          # health check
# the "finished" event's download_url points at
# GET /api/download_summary?id=<id>, which returns the summary workbook
```

Each job lives in the server's memory only: restarting the server forgets it,
and its events can be read once.

### 3.5 What the app writes

For a video `run1.mp4`, written into the video's own folder:

| Output | When | Contents |
|---|---|---|
| `run1_detection_summary.xlsx` | always | sheets `Per-Frame` (one row per processed frame), `Overlap Totals`, `Summary` (whole-video totals and means) |
| `run1_charts/` | always | PNGs of the summary charts; with a size distribution, also `run1_size_dist_frame_NNNNNN.png` per checkpoint |
| `segmentation results/run1_overlay.mp4` | overlay switched on | the overlay video |
| `run1_per_frame_xlsx/run1_frame_NNNNNN_instances.xlsx` | size distribution on | one row per droplet; Full mode: 5 sheets, Basic mode: 3 |

When you give a **folder**, each video's outputs go into a subfolder named after
the video (`<folder>/run1/…`), and the overlay sits directly in it rather than
in `segmentation results/`. Every column of the per-droplet workbooks is
explained in [`backend/per_frame_xlsx_schema.md`](backend/per_frame_xlsx_schema.md).

Sizes: a droplet's area is its mask's pixel count at the video's full
resolution; its diameter is that of a circle with the same area, √(4·area/π).
µm values multiply by the scale you gave.

### 3.6 Running the tests

From `backend/`, in the project's Python environment:

| Command | Needs | When |
|---|---|---|
| `python -m pytest -m "not local"` | nothing special (CPU) | always; CI runs it on every pull request |
| `python -m pytest -m "local and not slow"` | GPU, weights, test video | before opening any pull request |
| `python -m pytest -m "local and slow"` | same, ~10 minutes | before merging a change that can alter numbers |
| `ruff check .` | ruff | always; CI runs it |

Notes:

- `pytest` with no `-m` runs the GPU tests too, and a run of a single file does
  the same; pass `-m "not local"` when you only want the quick ones.
- Run GPU tests on an **idle** GPU. Other jobs on the card make inference
  slightly non-deterministic and the golden comparisons can then fail for no
  code reason. Check `nvidia-smi` first.
- Never re-record the golden results to make a test pass. Re-record
  (`python tests/golden/record_goldens.py`) only for a numeric change that was
  intended and reviewed.
- The frontend has no tests; CI only checks that `npm run build` succeeds.

## 4. What each source file does

### 4.1 Backend: `backend/droplet_backend/`

The Python package behind the API. Importing it has no side effects: no model
loads and no server starts until something calls them.

| File | What it does |
|---|---|
| `__init__.py` | Package marker. Its docstring records that numeric behaviour is frozen by the golden tests. |
| `__main__.py` | Entry point for `python -m droplet_backend`: builds the Flask app and serves it on `DROPLET_HOST`:`DROPLET_PORT` (debug mode is off on purpose). |
| `config.py` | Shared constants: histogram bin count (30), overlay colours and opacities, and `weights_path()`, which returns `DROPLET_WEIGHTS_PATH` or the default weights file. |
| `model.py` | The only module that knows about YOLO. `SegmentationModel` loads the weights on the first `predict()` call (thread-safe, once), on the GPU if available, and runs inference with fixed settings (`imgsz=640`, `max_det=2000`). `get_model()` returns the single shared instance. |
| `pipeline.py` | The core: `process_video()` opens the video, samples frames, runs the model in batches of 4, computes every per-frame number, writes the summary workbook, chart PNGs, overlay video, size distributions and per-droplet workbooks, and reports progress through a callback. Also `apply_full_overlay()` (draws masks and overlaps onto a frame) and `_list_videos_in_dir()` (finds the videos in a folder). |
| `masks.py` | Mask arithmetic on the GPU (or CPU): thresholding (the pipeline uses 0.3), resizing masks to full resolution exactly as OpenCV's nearest-neighbour resize would, per-droplet pixel areas without building full-size masks, and which pairs of masks overlap. Pinned bit-for-bit to OpenCV by `tests/unit/test_masks.py`. |
| `metrics.py` | Per-droplet measurements (`_per_instance_metrics`: area, diameter, box, centroid, perimeter, circularity, solidity, Feret diameter, fitted ellipse, overlaps; Basic mode keeps only the size columns), per-class statistics rows, µm conversion, and the mean-size columns used in the summary workbook. |
| `distribution.py` | Size-distribution maths: area → equivalent diameter, histogram bin edges shared by all checkpoints of a class (log-spaced, so they match the UI's log axis), statistics blocks, and histogram tables for Excel. |
| `excel.py` | Writes the per-checkpoint per-droplet workbooks (`_save_per_frame_instance_xlsx`). The summary workbook is written in `pipeline.py`. |
| `charts.py` | Draws the summary charts and the per-checkpoint size histograms as PNG files with matplotlib, without a display. |
| `serialization.py` | `make_json_serializable()`: turns numpy and pandas values into plain JSON values, with NaN and infinity becoming `null` (the browser's JSON parser rejects them). Use it for any new field sent to the UI. |
| `api/__init__.py` | `create_app()`: builds the Flask app, sets CORS for `/api/*` (refuses to start if `DROPLET_CORS_ORIGINS` contains `*`), registers the API routes, and serves the built UI at `/` (or a plain "UI not built" page if there is none). |
| `api/routes.py` | The four endpoints. `POST /api/process` validates the request, checks the path against `DROPLET_VIDEO_ROOTS`, and starts a worker thread that runs `process_video()` for one video or every video in a folder. `GET /api/events/<task_id>` streams the worker's events, with keep-alive messages during long silent phases and a one-hour limit for a worker that stops responding. Also `GET /api/status` and `GET /api/download_summary`. |
| `api/tasks.py` | In-memory registries shared by the workers and the event streams: running tasks, download ids for finished workbooks, and the keep-alive and timeout settings. |

### 4.2 Backend: other files

| File | What it does |
|---|---|
| `backend/requirements.txt` | Exact versions of every Python package, matching the environment the golden results were recorded in. |
| `backend/pyproject.toml` | pytest settings and test markers (`local`, `gpu`, `weights`, `slow`), ruff lint rules, and package metadata. |
| `backend/per_frame_xlsx_schema.md` | Column-by-column reference for the per-droplet workbooks, Full and Basic modes. |
| `backend/app_root/weights_DP(8).pt` | The default model weights. |
| `backend/app_root/weights_DP(6).pt` | Older weights. The app does not use them; the tracking work on the `tracking-modularization` branch does. |

### 4.3 Backend tests: `backend/tests/`

| File | What it checks |
|---|---|
| `conftest.py` | Shared setup: puts `backend/` on the import path, provides `app` and `client` fixtures, and allows test videos under pytest's temporary folder. |
| `unit/test_api.py` | The full request → worker → event-stream flow with a fake pipeline: the final event carries every field the UI reads, bad input is rejected, paths outside the allowed roots get 403, downloads only serve registered ids. |
| `unit/test_sse.py` | The event stream's keep-alive and timeout logic. |
| `unit/test_pipeline.py` | `process_video()` end to end on a tiny generated video with a fake model: checkpoint frames, summary column names, size-distribution shape, progress and time estimate stay in range. |
| `unit/test_masks.py` | GPU mask maths equals OpenCV/numpy bit for bit. The CPU half runs everywhere; the GPU half needs the lab box. |
| `unit/test_metrics.py` | Mean sizes, µm conversion, resolution constant, statistics rows. |
| `unit/test_distribution.py` | Histogram bin edges and statistics blocks, including empty and degenerate data. |
| `unit/test_output_modes.py` | Full vs Basic per-droplet workbooks: sheets, columns, empty µm columns without a scale. |
| `unit/test_charts.py` | Every chart PNG is written and non-empty. |
| `unit/test_serialization.py` | JSON conversion, including NaN → `null` inside arrays. |
| `unit/test_model.py` | The model loads lazily, exactly once even under concurrent first requests, with the fixed inference settings. |
| `unit/test_webui.py` | The UI is served at `/` and any non-API path, API routes are never hidden by it, a missing build degrades to the plain page, CORS allows only configured origins. |
| `unit/test_import.py`, `unit/test_package.py` | Importing the package has no side effects; the app exposes the expected routes; key constants are unchanged. |
| `golden/record_goldens.py` | Runs the real model on the test video in three configurations (Full with scale, Basic with scale, Basic without) and saves the results to `golden/expected/*.json`. |
| `golden/test_golden_master.py` | Re-runs those configurations and requires identical results, reporting the first difference. GPU, weights and test video required; the Full configuration is the ~10-minute `slow` test. |

### 4.4 Frontend: `frontend/`

| File | What it does |
|---|---|
| `package.json`, `package-lock.json` | Dependencies and the three scripts: `start` (dev server), `build`, `preview`. |
| `vite.config.mjs` | Vite settings: dev server on port 3000, output to `build/`, and environment variables starting with `REACT_APP_` or `VITE_` exposed to the app. |
| `index.html`, `public/` | The page shell that loads `src/index.jsx`, plus icons and the web-app manifest. |
| `.env.example` | Template for `frontend/.env` (dev server only): the backend's API address. |
| `src/index.jsx` | Mounts `<App />` into the page. |
| `src/App.jsx` | Holds all state and the "routing": shows `HomePage` at `/` and `SummaryPage` at `/summary`. `handleSubmit` posts the form to `/api/process`; an effect then listens to `/api/events/<task_id>`, updates the progress dialog, and on the `completed` event stores the results and switches to the summary page. Also times how long the charts take to draw. |
| `src/pages/homepage/HomePage.jsx` | The input form described in [3.3](#33-using-the-app). |
| `src/pages/summarypage/SummaryPage.jsx` | The results page: charts, frame slider, summary sentence, donuts, size distribution, overlap totals, raw rows, timings. |
| `src/pages/summarypage/summaryVisuals/PercentageChart.jsx` | Water % and ice % per frame (Plotly line chart). |
| `src/pages/summarypage/summaryVisuals/OverlapChart.jsx` | Overlap counts per frame, by pair type. |
| `src/pages/summarypage/summaryVisuals/PieCharts.jsx` | The four donuts: water count, ice count, mean void %, mean confidence. |
| `src/pages/summarypage/summaryVisuals/SizeDistribution.jsx` | Picks a checkpoint frame from a list and shows the water and ice diameter histograms (log axis) with a statistics table. |
| `src/utils/chartsUtils.js` | Builds the Plotly figure objects for all charts (keeps Plotly's "send to cloud" button off). |
| `src/utils/dynamicSummary.js` | Writes the summary sentence: first frame with at least as many ice droplets as water droplets, most common overlap type, mean change in water and ice area per frame. |
| `src/components/noclosemodal/NoCloseModal.jsx` | The progress dialog, which cannot be dismissed while a job runs. |
| `src/components/slider/Slider.jsx` | The frame slider on the summary page. |
| `src/components/modal/AppModal.jsx`, `src/components/progressbar/ProgressBar.jsx` | Not used by any page. |
| `*.css`, `src/assets/` | Styles for each component and page; the home-page images. |

The packages `rc-slider`, `react-range` and `web-vitals` in `package.json` are
not imported anywhere either.

### 4.5 Deployment and repository files

| File | What it does |
|---|---|
| `Dockerfile` | Two stages: builds the UI with Node 22, then a Python 3.13 image with CUDA 12.8 PyTorch, the pinned requirements, the `droplet_backend` package and the built UI. Starts `python -m droplet_backend` on port 8050. |
| `.dockerignore` | Keeps weights, videos, generated outputs, tests and repo plumbing out of the image. |
| `deploy/docker-compose.yml` | Runs the image on the lab box: GPU access, runs as your user so outputs are yours, port 8050 on localhost only, weights mounted read-only, the video folder mounted at the same path as on the host (so pasted paths work unchanged), and a health check on `/api/status`. |
| `deploy/.env.example` | Template for `deploy/.env`: weights file, video folder, user and group ids, image tag. |
| `deploy/update.sh` | Pulls the image and restarts the app, waiting until it reports healthy. |
| `deploy/validate.sh` | Runs the GPU and golden tests inside the image against your checkout; run it from a checkout at the commit the image was built from, on an idle GPU. |
| `.github/workflows/ci.yml` | On every pull request and push to `main`: lint and CPU tests for the backend, `npm ci` and build for the frontend. |
| `.github/workflows/release.yml` | On every push to `main`: builds the Docker image and publishes it to GHCR. |
| `.github/workflows/pr-template-check.yml` | Fails a pull request whose description lacks the template's four sections (`## Summary`, `## Changes`, `## Verification`, `## Checklist`) or leaves a checkbox unticked. |
| `.github/pull_request_template.md`, `.github/ISSUE_TEMPLATE/` | The pull-request template and the bug and feature-request issue forms. |
| `.github/dependabot.yml` | Weekly updates for the GitHub Actions versions only; Python and npm updates are manual because of the pinned environment. |
| `README.md`, `CONTRIBUTING.md`, `SECURITY.md` | Quick start, contribution rules, how to report a vulnerability. |

## 5. Before you change things

- **Numbers are frozen on purpose.** The inference settings (`imgsz=640`,
  `max_det=2000`, batch size 4, mask threshold 0.3, one frame per second), the
  mask resizing in `masks.py` and the summary column names are all checked by
  the golden tests. A change to any of them is a change to the science and
  needs review and re-recorded goldens.
- **Don't replace the mask resize with `torch.nn.functional.interpolate`.** Its
  nearest-neighbour rule differs from OpenCV's and shifts pixel areas.
- **Outputs go next to the input video**, so the server needs write access
  there. Nothing is kept in the server between restarts.
- **Never commit** weights, videos, generated Excel/CSV/PNG outputs or
  `frontend/.env`, and stage files by name, not with `git add .`
  (see [CONTRIBUTING.md](CONTRIBUTING.md)).
