# [DSS x Pristine Seas] Benthic Species Clusterer
Species classification for deep sea footage.

A dark-themed web app that runs a computer-vision pipeline (detection → tracking → embeddings → clustering) over deep-sea video pulled from Dropbox, then lets you review and export the results.

---

## 🛠️ Setup

Works on **Windows 10/11** and **macOS**. The setup is the same on both — only a few commands differ, and those are shown side by side. No Python, ffmpeg, or machine-learning setup is required: Docker handles all of it.

Follow the four steps in order. Budget ~20 minutes the first time (most of it is Docker downloading in the background).

> **New to the terminal?** You'll type commands into one app:
> - **Windows:** press `Start`, type **PowerShell**, open it.
> - **macOS:** press `Cmd+Space`, type **Terminal**, open it.
>
> Copy a command, paste it in (right-click to paste in PowerShell; `Cmd+V` in Terminal), press `Enter`.

### Step 0 — Install the two required tools

| Tool | Why | Install |
|---|---|---|
| **Git** | To download the code | **Windows:** [git-scm.com/download/win](https://git-scm.com/download/win) (accept all defaults). **macOS:** run `git --version` — if it's missing, macOS will offer to install it. |
| **Docker Desktop** | Runs the app in a self-contained box | Download for your OS from [docker.com/products/docker-desktop](https://www.docker.com/products/docker-desktop/), install, then **launch it**. On Windows, accept the WSL 2 prompt if asked. |

**Before continuing, start Docker Desktop and wait until the whale icon stops animating** (menu bar on macOS, system tray on Windows). Docker must be running for every command below. Verify with:
```
docker --version
```
If that prints a version number, you're ready.

### Step 1 — Download the code

In your terminal, go to the folder where you want the project to live, then clone it. Replace `<repo-url>` with the HTTPS or SSH URL from the repository's green **Code** button on GitHub.

```
git clone <repo-url>
cd nat-geo-fa26
```

> **Already have the repo?** Skip cloning — just `cd` into the folder and grab the latest changes:
> ```
> git pull origin main
> ```

Everything from here on is run from **inside this project folder** (the one containing `docker-compose.yml`).

### Step 2 — Add your Dropbox credentials (`.env`)

The app reads mission videos from Dropbox, so it needs three secret values. First, copy the template:

| | Command |
|---|---|
| **Windows (PowerShell)** | `copy .env.example .env` |
| **macOS** | `cp .env.example .env` |

Then open the new `.env` file in a text editor (**Notepad** on Windows, **TextEdit** or VS Code on macOS) and fill in the three values:
```
DROPBOX_APP_KEY=your_app_key_here
DROPBOX_APP_SECRET=your_app_secret_here
DROPBOX_REFRESH_TOKEN=your_refresh_token_here
```

<details>
<summary><b>Don't have these yet? Click to expand — one-time setup for your own Dropbox account.</b></summary>

1. Go to the [Dropbox App Console](https://www.dropbox.com/developers/apps) and click **Create app**.
2. Choose **Scoped access**, then **Full Dropbox** access (not "App folder" — the app needs to read mission video folders wherever they live, not just inside a dedicated app folder). Name the app and create it.
3. On the app's **Permissions** tab, enable `files.metadata.read` and `files.content.read`, then click **Submit**. The app only ever reads videos — no write scopes are needed.
4. On the app's **Settings** tab, copy the **App key** and **App secret** into `.env` as `DROPBOX_APP_KEY` / `DROPBOX_APP_SECRET`.
5. Get the refresh token (once per app). Visit this URL in your browser, swapping in your App key:
   ```
   https://www.dropbox.com/oauth2/authorize?client_id=YOUR_APP_KEY&response_type=code&token_access_type=offline
   ```
   Click **Allow**, then copy the authorization code it shows you.
6. Exchange that code for a refresh token by running this **one-line** command, filling in your values:

   | | Command |
   |---|---|
   | **Windows (PowerShell)** | `curl.exe https://api.dropbox.com/oauth2/token -d code=THE_CODE -d grant_type=authorization_code -d client_id=YOUR_APP_KEY -d client_secret=YOUR_APP_SECRET` |
   | **macOS** | `curl https://api.dropbox.com/oauth2/token -d code=THE_CODE -d grant_type=authorization_code -d client_id=YOUR_APP_KEY -d client_secret=YOUR_APP_SECRET` |

   > ⚠️ **Windows:** use `curl.exe`, not `curl`. In PowerShell, plain `curl` is a different, incompatible command and will fail.

   The JSON response includes a `refresh_token` field — that's your `DROPBOX_REFRESH_TOKEN`. It doesn't expire, so this is a one-time step.

</details>

**Windows (strongly recommended):** also add these three lines to `.env`, pointing at a drive with plenty of free space. Otherwise video downloads and ~6 GB of model weights pile up inside Docker's own file on `C:\` (see [Disk space (Windows)](#disk-space-windows)). Use forward slashes and no quotes:
```
SCRATCH_DIR=D:/PristineSeas/scratch
VIDEO_DIR=D:/PristineSeas/videos
MODEL_DIR=D:/PristineSeas/model_cache
```

### Step 3 — Add the sample mission data (optional)

This gives the app an expedition and mission to open by default. You can skip it: the app then starts with no expeditions, and **Add footage** creates the first one (and the `processed_missions` folder).

1. Download the `DOEX0096_Palau` folder from [this Google Drive link](https://drive.google.com/drive/folders/1BD5iZZIn2RrYc0OxrK8cHqs3ObZ5Eu95?usp=sharing). It contains `deployment.json` and the `PLW_dscm_11` mission (crops, proxy videos, detections CSV, embeddings, and `state.json`).
2. Inside the project folder, make sure there's a folder named `processed_missions` (create it if missing).
3. Place the downloaded `DOEX0096_Palau` folder inside it, so **both** of these paths exist:
   ```
   processed_missions/DOEX0096_Palau/deployment.json
   processed_missions/DOEX0096_Palau/PLW_dscm_11/
   ```

> An **expedition** is one place you pull videos from (e.g. one expedition's Dropbox folder); a **mission** is one camera drop inside it. The code and folders call an expedition a *deployment*, hence `deployment.json`. Each mission lives in its own folder under `processed_missions/DOEX0096_Palau/`. To add more missions to this expedition, download or process them the same way. See [Connecting a different expedition](#connecting-a-different-expedition) for adding a separate one.

### Step 4 — Build and run

With Docker Desktop running, from inside the project folder:

```
docker compose build
```
*(First time, and again after every code change or `git pull`. The first build downloads everything and can take several minutes.)*

Then start the app:
```
docker compose up
```

Open **http://localhost:5001** in your browser. You should see the dark-themed interface with three tabs: **Missions**, **Review** and **Species**.

To stop the app: press `Ctrl+C` in the terminal, then run `docker compose down`.

> **Docker does not pick up code changes on its own.** The code is copied into the image when it's built, so after editing code or running `git pull`, rebuild before starting: `docker compose up --build`. Only the code layers are rebuilt (seconds); the Python packages are reinstalled only if `requirements.txt` changes.

---

<details>
<summary><b>Alternative: run without Docker (advanced)</b></summary>

If you prefer not to use Docker, you can run the app directly with Python 3.12+ and [ffmpeg](https://ffmpeg.org/) installed.

```
python -m venv venv
```
Activate it:

| | Command |
|---|---|
| **Windows (PowerShell)** | `venv\Scripts\Activate.ps1` |
| **macOS** | `source venv/bin/activate` |

Then install dependencies and run:
```
pip install -r requirements.txt
python application/app.py
```
This serves the app on **http://localhost:5000** (note: **5000**, not 5001 — the 5001 mapping is Docker-only).

> **macOS note:** port 5000 is used by the built-in *AirPlay Receiver*. If the app won't start, either turn AirPlay Receiver off in **System Settings → General → AirDrop & Handoff**, or run on another port: `PORT=5001 python application/app.py`.

This server doesn't reload code on its own — stop it (`Ctrl+C`) and start it again after any code change.

</details>

### Where files are stored

Everything large lives in ordinary folders on your computer, not inside Docker:

| Folder | Set with | Default | What's in it |
|---|---|---|---|
| Results | — | `processed_missions/` | Crops, detections CSV, embeddings, review state, video proxies |
| Scratch | `SCRATCH_DIR` | `scratch/` | Videos being downloaded and re-encoded. Emptied automatically after each video. |
| Videos | `VIDEO_DIR` | `videos/` | Local copies of mission videos (read-only to the app) |
| Models | `MODEL_DIR` | `model_cache/` | ~6 GB of model weights, downloaded on the first pipeline run and reused after that |

On Windows, write paths in `.env` with forward slashes (`D:/PristineSeas/scratch`), without quotes. Folders that don't exist yet are created automatically.

### Optional: use an NVIDIA GPU (Windows)

By default everything runs on the CPU. If the computer has an NVIDIA graphics card, the pipeline can use it and run much faster:

1. Install the latest NVIDIA driver for Windows from [nvidia.com/drivers](https://www.nvidia.com/drivers). Nothing else needs to be installed; Docker Desktop (WSL 2) passes the GPU through automatically.
2. Start the app with the GPU file added (the first build downloads a GPU version of PyTorch, which is several GB larger):
    ```
    docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
    ```
3. Run the pipeline and check the log: it should say `Using device: cuda`. If it says `cpu`, the GPU wasn't found. Update the driver and restart Docker Desktop.

The GPU build is for RTX 20-series cards and newer. For older cards (e.g. GTX 1080), add `TORCH_CUDA_VARIANT=cu126` to `.env` first. **Macs:** Docker on macOS cannot use the GPU at all, so use the normal `docker compose up`.

Switching between GPU and CPU mode rebuilds the image. Afterwards, run `docker image prune` to delete the old copy.

## Disk space (Windows)

Docker Desktop stores everything it keeps internally in a single file on `C:\`:

```
C:\Users\<your-username>\AppData\Local\Docker\wsl\disk\docker_data.vhdx
```

That file **grows but never shrinks on its own**, even after Docker deletes things. The steps below keep it small and get back space it has already used.

### 1. Send large files to D:\

Follow the Windows note in [Step 2](#step-2--add-your-dropbox-credentials-env): set `SCRATCH_DIR`, `VIDEO_DIR` and `MODEL_DIR` in `.env` to folders on `D:\`. Then the video downloads, temporary re-encodes and model weights are written to `D:\` instead of into Docker's file. Rebuild and restart afterwards (`docker compose up --build`).

### 2. (Optional) Move Docker's own file to D:\

In Docker Desktop: **Settings (gear icon) → Resources → Advanced → Disk image location**. Choose a folder on `D:\` (e.g. `D:\DockerData`), then click **Apply & restart**. Docker moves the file there, which can take a few minutes. The app's Docker image (a few GB) and Docker's other internal data will then live on `D:\`.

### 3. Get back space that's already used

Do this once now to recover the space from earlier runs, and again whenever `C:\` gets tight.

1. Open **PowerShell** and delete Docker's unused images, stopped containers and build cache:
    ```
    docker system prune -a
    ```
    Type `y` to confirm. This does **not** touch your results, videos or model weights, because those are in normal folders. The next `docker compose up --build` rebuilds the image (about 5–10 minutes).
2. Quit Docker Desktop: right-click the whale icon in the taskbar (near the clock), then click **Quit Docker Desktop**.
3. In PowerShell, run:
    ```
    wsl --shutdown
    ```
4. Shrink the file. This needs an **administrator** PowerShell: click Start, type `PowerShell`, right-click it, then click **Run as administrator**. Replace `<your-username>` with your Windows user name in the commands below. If you moved the disk image in step 2, use that folder instead.

    **Windows Pro / Enterprise / Education:**
    ```
    Optimize-VHD -Path "C:\Users\<your-username>\AppData\Local\Docker\wsl\disk\docker_data.vhdx" -Mode Full
    ```
    **Windows Home**, or if `Optimize-VHD` says it isn't recognized, run these lines one at a time:
    ```
    diskpart
    select vdisk file="C:\Users\<your-username>\AppData\Local\Docker\wsl\disk\docker_data.vhdx"
    attach vdisk readonly
    compact vdisk
    detach vdisk
    exit
    ```
    Shrinking a large file can take 10+ minutes. When it finishes, check the file's size in File Explorer, then start Docker Desktop again.

    *Can't find the file?* Older Docker Desktop versions call it `C:\Users\<your-username>\AppData\Local\Docker\wsl\data\ext4.vhdx`.

### 4. Check how much space Docker is using

```
docker system df
```
This lists how much space Docker's images, containers and build cache take, and how much of each can be reclaimed. Add `-v` for a per-item breakdown.

### 5. Clean up after rebuilding

Every `docker compose build` (or `up --build`) leaves the previous version of the image behind. Every so often, run:
```
docker image prune
docker builder prune
```
The first command deletes old, untagged images; the second deletes Docker's cache of build steps. Neither touches your data. If space is still tight after that, repeat step 3.

## Using the app

The top bar has three tabs, **Missions**, **Review** and **Species**, and on the right the **Expedition** picker, the **?** icon (keyboard shortcuts) and the gear (**Settings**). While detection is running, a **Processing** pill also appears there with the mission and how many videos are done; click it to follow the run.

- **Missions**: every mission folder in the current expedition, with its status and one button: **View progress** while it's processing, **Run detection** if it hasn't been processed yet, **Review** or **Continue** for the mission open in Review (with how many of its videos are reviewed), and **Open** for any other processed mission.
- **Review**: Cluster Review for the open mission: the video queue, the player, the clusters in the current video and the classification panel. **Approve video & next** marks the video reviewed and moves on; on a video that's already approved it becomes **Next unreviewed video**, and once every video is approved it reads **Mission reviewed**. Each cluster shows up to three crops; **+N more** shows the rest. Click crops to select them, then use the bar above the list: **Move to…** another cluster, **New cluster** to split them out, **Remove** to send them to the trash, or **Clear**. You can also drag a crop (or the whole selection) onto another cluster, or onto the **New cluster** zone that appears while dragging. When the model has no confident suggestion (below 75%), the panel shows its best family guess marked **low confidence**, with **Use** to accept it and **Name this cluster** (R) to type or search a name instead. A cluster's **…** menu has **Rename…** (the same naming dialog) and **Delete cluster**, which moves all its tracks in the mission to the trash. After Remove or Delete cluster, the message that follows has **Undo**, which puts the tracks back where they were (a removed cluster comes back with its name). **Export to Tator** is at the top of this tab (see [Tator output transfer](#tator-output-transfer)).
- **Species**: the library of names confirmed in Review, with search, filters and CSV/JSON export.
- **Settings** (gear): **Model** (every label change and model version, with Undo, Revert and **Retrain now**; see [Learning from reviewers' names](#learning-from-reviewers-names)), **Connections** (whether the back end, model weights, Dropbox and Tator are reachable, and what each is needed for) and **Reset clustering**, which restarts clustering for the open mission after you confirm.

### Adding footage

**Add footage** on the Missions page opens one dialog in three steps:

1. **Where is the footage?** **Dropbox** (a mission folder), **This computer** (opens your file explorer to pick the videos) or **Tator** (a project section). Any source works for any expedition: a dive in a Dropbox expedition and clips from a field laptop can sit side by side. Each **mission** keeps the source it was first run with; for footage from another source, use a new Mission ID.
2. **Which videos?** The source's own fields (the Dropbox root and path, the Tator project ID and section, or the files you picked), then **Expedition** and **Mission ID**. For Dropbox and Tator, **Videos** lists what the source holds, all ticked to start with: untick to leave videos out, shift-click a second box to tick or clear everything in between, or type part of a name and use **Select shown** / **Clear shown**. Videos this mission already finished are marked **Done** and skipped. **Advanced settings** holds the detection settings; the defaults suit most runs.
3. **Start detection** uploads the files you picked from this computer (into `processed_missions/.local_uploads/<expedition>/<mission>/Video/`), checks the setup and shows what it found: videos found, videos already processed (skipped), or what's wrong. Then it starts. Closing the dialog before that uploads nothing.

Videos already processed for a mission are skipped, so running a mission again only processes the new ones. **Run detection** on a "Not processed yet" row in Missions opens the dialog with that expedition and mission filled in.

To start a **new expedition**, open **Add footage** and pick **New expedition…** in its **Expedition** dropdown. A name field and the source's root appear: the Dropbox root folder, the videos from this computer, or the Tator project ID. If there are no expeditions yet, the dialog starts this way. The **Expedition** picker in the top bar only switches between existing expeditions.

During the run, the **Processing** pill and the Missions page show progress; **View progress** opens the stages, the video queue, any errors, the run log and **Stop after current video**.

### Using a Tator project as a source

1. Add your Tator API token to `.env` (in Tator: menu → **API Token**), without quotes:
   ```
   TATOR_TOKEN=your_tator_api_token_here
   ```
   If your Tator isn't `https://cloud.tator.io`, also add its address, again without quotes: `TATOR_HOST=https://tator.example.org`.
2. Restart the app after editing `.env`: it only reads `.env` when it starts (`docker compose down`, then `docker compose up`). **Settings → Connections** shows whether Tator is reachable.
3. In Add footage, pick **Tator** (in any expedition, or under **New expedition…**) and enter the **Tator project ID**: the number in the project's address in Tator (digits only, for example `123`).
4. The **Videos** list then shows every video in the project; tick the ones to process. To narrow it to a folder (section) or saved search in that project, choose it under **Tator section**. A run uses one section at a time: to combine videos from two sections in one mission, run twice with the same Mission ID (videos already done are skipped).

`TATOR_PROJECT_ID` in `.env` is only for [Export to Tator](#tator-output-transfer); the source's project ID is the one you enter in the dialog.

### Keyboard shortcuts (Review)

| Key | Action |
|---|---|
| `A` | Confirm the label |
| `R` | Reject the label and pick the right taxon |
| `U` | Mark uncertain |
| `Space` | Play or pause the video |
| `←` / `→` | Previous / next video |

Shortcuts don't fire while you're typing in a field. The **?** icon in the top bar lists them.

## Connecting a different expedition

An "expedition" (a *deployment* in the code and folders) is where mission videos come from: a Dropbox root folder, a Tator project, or videos uploaded from this computer — e.g. a different client, or a different expedition. Each expedition keeps its own missions, crops, and clustering results completely separate.

- **Switching between expeditions already set up:** use the **Expedition** dropdown in the app's top bar. Everything below it — missions, review, export — scopes to whichever expedition is selected.
- **Adding a brand-new expedition:** in **Add footage**, pick **New expedition…** in the Expedition dropdown (see [Adding footage](#adding-footage)). Give it a name, pick its source and root (e.g. the Dropbox root `/SomeClientFolder`), fill in Mission ID as usual, and click **Start detection**. The app creates the expedition's folder automatically the first time it runs — no manual setup needed.

## Exporting results

For the mission open in **Review** (once it's initialized), two CSV files hold the clustering results. The app has no buttons for them, so open these addresses in your browser: `http://localhost:5001/api/export/tracks.csv` and `http://localhost:5001/api/export/summary.csv`.

**Export tracks** — one row per track (every animal detected and tracked, whether it ended up in a named cluster, left unassigned, or was trashed):

| Column | Meaning |
|---|---|
| `mission_id`, `video`, `track_id` | Which mission/video/track this row is |
| `status` | `clustered`, `unassigned`, or `trash` |
| `cluster_id`, `cluster_name` | Which cluster it's in (if any) |
| `n_detections` | How many frames this track was detected in |
| `first_frame`, `last_frame`, `duration_frames` | Where in the video it appears |
| `top_class` | Most common raw detector label for this track (e.g. "fish") |
| `max_confidence`, `mean_confidence` | Detector confidence for this track |
| `video_status` | Review status of the video (`pending` / `processed` / `approved`) |
| `suggested_label`, `suggested_level`, `suggested_prob`, `suggested_family` | The model's suggested name for the track's cluster and that name's family (see [Name suggestions](#name-suggestions)); blank if there's no classifier or the track is trashed |

**Export summary** — one row per video × cluster, plus mission-wide totals as `video=ALL`:

| Column | Meaning |
|---|---|
| `mission_id`, `video`, `cluster_id`, `cluster_name` | Which mission/video/cluster this row is |
| `n_tracks` | Number of tracks in this cluster for this video (or mission-wide, for `ALL` rows) |
| `n_detections` | Total detections across those tracks |
| `max_n` | **MaxN** — the peak number of individuals from this cluster seen simultaneously in a single frame. This is the standard abundance metric used in baited/remote underwater video (BRUV) surveys. |
| `suggested_label`, `suggested_level`, `suggested_prob`, `suggested_family` | The cluster's suggested name, as above |

## Name suggestions

After clustering, each cluster can show a **suggested genus or family** with its confidence: next to its row in the clusters strip in Review, and as **Model suggestion** in the classification panel ("not yet verified" until a reviewer confirms it).

Two logistic regressions (one for genus, one for family), trained on the team's labeled crops, make the suggestion from the cluster's BioCLIP embeddings: each track is classified and the probabilities are averaged. The first of these that reaches the cutoff (default 0.75) is shown, otherwise "No confident match":

1. the top **genus**, with its family taken from the taxonomy (so a genus and its family never contradict each other);
2. the top **family when the genus probabilities are added up per family** (*Plesionika* 0.4 + *Heterocarpus* 0.3 → Pandalidae 0.7);
3. the top family from the **family model**, which covers families that were never labeled to genus. It goes first instead when it's sure about such a family and surer than the genus model, because the genus model can only answer with genera it knows.

**It never changes a cluster on its own.** Clusters and names stay as they are until a reviewer clicks **Confirm Label** (or presses `A`), which names the cluster. Suggestions update whenever tracks are moved, split off, trashed or restored.

**Setting it up:** the app looks for `checkpoints/cluster_classifier.json`, which is in the repo (2.3 MB, 70 families / 77 genera, trained on 4,165 labeled crops from 8 Pacific expeditions; see *Training data* below). With Docker there's nothing to copy: the image carries it, with `checkpoints/labeled_crops/`, and the app copies both into `model_cache/checkpoints/` (mounted over `checkpoints/` in the container) on startup if they're missing there. It never overwrites files already in that folder. Without it the app works as before, just without suggestions. To retrain it:

1. Embed the labeled crops with the fine-tuned BioCLIP (the `labeled_crops_eval` Colab notebook, cells 0–4), which writes `image_labels.csv` and `images_embeddings.json`.
2. Run
   ```bash
   python train_cluster_classifier.py \
       --labels checkpoints/labeled_crops/image_labels.csv --embeddings checkpoints/labeled_crops/images_embeddings.json \
       --aug-labels checkpoints/labeled_crops/augmented_labels.csv --aug-embeddings checkpoints/labeled_crops/augmented_embeddings.json \
       --min-prob 0.75 --checkpoint checkpoints/best.pt
   ```
   This is how the committed `cluster_classifier.json` was made.
   It prints leave-one-mission-out accuracy and how accuracy changes with the cutoff, then saves the file.

   Every crop counts the same in training (no class weighting), which makes suggestions for common animals, most of what reviewers see, more accurate at a small cost on rare ones. `--class-weight balanced` weights rare classes up instead.
   **Augmented crops:** `checkpoints/labeled_crops/augmented_*` hold 2 augmented copies of every labeled crop (random rotation ±15°, shift/zoom, horizontal flip, brightness/contrast/saturation, blur, noise), made and embedded by `augment_crops_colab.ipynb` on Colab (`MODE="all"`). They add ~1–2 points of accuracy for common and rare classes alike (genus 0.565 → 0.585 on all test crops). Augmenting only the rare classes made things worse (common classes −3 points), because it tilts training toward them. The app's background retraining uses the augmented files whenever they're in `checkpoints/labeled_crops/`. Augmented crops are training data only: they never count toward the 5-crop minimum or as test crops.

   To see where the model does well or badly (rare vs common classes, per class, at the cutoff), and whether augmentation helps, run `python eval_classifier.py` (add `--aug-labels`/`--aug-embeddings` to compare with and without, `--per-class` for every class).
3. Optional: put the file on Google Drive and set `CLUSTER_CLASSIFIER_DRIVE_ID` in `.env` so the app downloads it. `CLUSTER_CLASSIFIER_PATH` points it somewhere else.

To change the cutoff for a mission: `POST /api/suggestions/refresh` with `{"min_prob": 0.75}` (this also adds suggestions to a mission clustered before the classifier existed).

**Training data** (`checkpoints/labeled_crops/`, one row per crop, column `mission`):

| Expeditions | Crops | How the crops were made |
|---|---|---|
| FJI, SLB, TUV, VUT | 1,614 | `crop_frames.py`: the scientists' spreadsheet rows matched to video frames; a detector box chosen with BioCLIP |
| HAW, NIU, RMI (2023), FSM | 2,551 | `tator_crops.py`: the annotators' **Box** marks in the NatGeo Tator project, cut from the full 4K frame |

Both use the same square crop (1.3 × the box's longer side, at least 224 px), the same fine-tuned `best.pt` embeddings and 2 augmented copies per crop (8,330 in all). The Tator crops were pulled and embedded by `tator_pacific_colab.ipynb` (it checks that re-embedded old crops match the stored embeddings). **PNG_2024** (1,065 Tator crops) is kept out of training as a test set: `checkpoints/tator_pacific/png_test_*`.

`python eval_tator_pacific.py` compares the model trained on FJI/SLB/TUV/VUT only with this one on the same test crops (C = 0.3, 5-crop minimum, 0.75 cutoff):

| | Family: before → after | Genus: before → after |
|---|---|---|
| FJI/SLB/TUV/VUT, each held out | 0.695 → 0.718 accuracy, top-3 0.835 → 0.865 | 0.628 → 0.667, top-3 0.803 → 0.832 |
| PNG (never trained on) | 0.497 → 0.582, top-3 0.667 → 0.735 | 0.408 → 0.493, top-3 0.598 → 0.673 |

Most of the gain is in classes with 10–49 crops (≈ 0.42 → 0.60). The training script's own leave-one-mission-out summary (0.646 family / 0.593 genus) is lower because it also holds out NIU, RMI and HAW, which are harder; it isn't comparable to the numbers above.

**Caveats:** it only knows the 70 families / 77 genera with 5+ labeled crops, so rare animals get "unknown" or a wrong guess (about 10–14% of PNG's animals belong to classes it doesn't have). The training crops come from annotated frames, not from the pipeline's YOLO-World + ByteTrack tracks, so expect somewhat lower accuracy in the app. Accuracy is ~75–80% for animals with 50+ labeled crops and ~60% for 10–49. Retrain whenever `best.pt` changes; the app logs a warning if the checkpoint no longer matches.

**Updating an existing Docker install:** the app copies the model and `labeled_crops/` into `model_cache/checkpoints/` only if they're missing, so after pulling, delete `model_cache/checkpoints/cluster_classifier.json` and `model_cache/checkpoints/labeled_crops/` and restart. Reviewer names (`model_cache/checkpoints/feedback/`) are kept; the next retrain adds them on top.

### Learning from reviewers' names

Every name a reviewer gives a cluster, by confirming the suggestion or picking a taxon, teaches the model, which retrains itself in the background:

1. **The name is checked.** A genus or family the model already knows is used as is. Anything else is looked up in [WoRMS](https://www.marinespecies.org): a genus or species gives its genus and family, and a family gives just the family. Common names ("Shrimp", "Crabs"), "Shadows", and ranks above family ("Decapoda") stay as the cluster's name but aren't used for training. Use scientific names to teach the model. The cluster window says whether its name is being used.
2. **Up to 20 of the cluster's tracks become examples**, chosen to cover all its looks: tracks far from all the others (likely mis-assigned) are dropped, the rest are split into 20 groups of similar tracks, and the most typical track of each group is kept. The examples are saved in `checkpoints/feedback/<deployment>__<mission>.json`.
3. **A new model version is trained** about 5 s after the last change, on the original labeled crops plus every mission's current examples, starting from the current version's weights (a few seconds on a laptop). It's saved as the next version (`checkpoints/models/v0002.json`, `v0003.json`, …) and used from then on; v1 is the original `cluster_classifier.json`, which is never changed. A new genus or family becomes a class once it has 5+ examples. **Settings → Model** shows "Retraining…" under **Current model** and then the new version number, and every cluster's suggestion refreshes.
4. **Labels follow the cluster.** Moving tracks out, trashing them, renaming the cluster or restarting the mission updates its examples before the next version.

**What teaches the model.** In Review, **Confirm** looks the suggested name up in WoRMS; if WoRMS knows it, the label is verified and teaches the model. **Reject** lets you pick the right taxon from the WoRMS search. Names WoRMS doesn't know ("Shrimp"), tentative IDs and **Mark uncertain** are saved but don't teach the model, and the message after saving says so.

**Fixing mistakes.** After every Confirm, correction or Mark uncertain, the message in the corner has **Undo** for 10 s (undoing within 5 s means no new version is trained). **Settings → Model** (the gear in the top bar, or "Manage these labels in Training" in a Species record) shows everything in one place:
- **Timeline**: every label change, grouped under the model version that learned it, newest first. "Next version" on top holds changes the model hasn't been trained on yet. Every change has **Undo** (refused if the cluster was changed again since), and **Revert vN** undoes all the changes in a version at once.
- **All labels**: one row per labeled cluster in every mission, with its taxon, tracks, status (*In model*, *Next version*, *Awaiting verification*, *Uncertain*, *Not in WoRMS*, *Removed from training*) and the crops the model learns from (▸). **Edit** opens the WoRMS search, **Remove from training** keeps the name but stops teaching it, **Go to cluster** opens it in Review.

Every version is trained on *all* current labels, so undoing or removing a label gives a model as if the mistake had never been made. Undo puts back everything the change did (name, taxonomy, verification); tracks split off by a correction stay in their own cluster. Only the last 20 version files are kept on disk. When the app starts, names given before this feature existed (or edited by hand) are picked up too.

Endpoints: `GET /api/labels`, `POST /api/labels/rename`, `POST /api/labels/exclude`, `GET /api/labels/history`, `POST /api/labels/undo`, `GET /api/training/timeline`, `POST /api/training/revert`, `GET /api/classifier/versions`, `GET /api/classifier/status`, `POST /api/classifier/retrain` (retrain now), `POST /api/classifier/reset` (use v1).

**Setting it up:** retraining needs the original training data next to the model: `image_labels.csv` and `images_embeddings.json` in `checkpoints/labeled_crops/` (or set `CLASSIFIER_BASE_LABELS` / `CLASSIFIER_BASE_EMBEDDINGS`). The repo has them, and with Docker the app copies them into place on startup. Without them names are still recorded, but the model can't retrain yet. Looking up a new name needs internet the first time; names that couldn't be looked up are retried on the next retrain.

To include reviewers' names in an offline training run (and get leave-one-mission-out accuracy that includes the reviewed missions), add `--feedback-dir checkpoints/feedback` to `train_cluster_classifier.py`.

**Caveats:** accepting a wrong suggestion teaches the model the mistake. Rename the cluster to fix it. Once the model has learned from a mission, the accuracy numbers above no longer describe it; rerun the training script with `--feedback-dir` to measure it again.

## Troubleshooting

- **`docker: command not found` / `Cannot connect to the Docker daemon`** — Docker Desktop isn't running. Launch it (Start menu on Windows, Applications on macOS — or `open -a Docker` on macOS) and wait ~30–60s for the whale icon to stop animating, then retry.
- **`docker compose build` is very slow the first time** — that's normal; it's downloading the base image and machine-learning libraries. Later builds are much faster.
- **Port is already in use / app won't start** — another program is using the port. On Docker the app uses **5001**; without Docker it uses **5000** (which macOS AirPlay Receiver also uses — see the no-Docker note above).
- **Windows: `curl` behaves strangely** — in PowerShell, `curl` is an alias for a different command. Use `curl.exe` for the Dropbox token step.
- **Code changes don't seem to take effect** — neither setup reloads code automatically. With Docker, the code is copied into the image at build time, so the running container keeps the old code until you rebuild: `docker compose up --build`. If you're running the app directly (`python application/app.py`), stop it (`Ctrl+C`) and start it again.
- **Docker stopped partway through a run / `C:\` is full** — see [Disk space (Windows)](#disk-space-windows).
- **An expedition/mission isn't showing up in the dropdowns** — confirm its folder has a `deployment.json` (for expeditions) or an `*_embeddings.json` file (for missions to appear in Cluster Review); then restart the app so it picks up the new folder.
- **A video won't play in Cluster Review** — the app downloads and transcodes a low-res proxy from Dropbox the first time you open a video, which can take a few seconds. If it stays stuck on "generating" or errors out, double-check the expedition's Dropbox root and credentials — that download happens in the background and fails silently if the path is wrong.

---

## 📁 Editing code & key reminders

### First-time editor setup
1. Create and activate a virtual environment:
   ```
   python -m venv venv
   ```
   | | Activate | Deactivate |
   |---|---|---|
   | **Windows (PowerShell)** | `venv\Scripts\Activate.ps1` | `deactivate` |
   | **macOS** | `source venv/bin/activate` | `deactivate` |
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

### Making changes
1. Pull the latest: `git pull origin main`
2. Create a branch: `git checkout -b <branch-name>` (switch branches with `git checkout <branch-name>`)
3. Activate your virtual environment (if not already active — see above).
4. Make your edits.
5. Stage and commit: `git commit -a -m "<message>"`
6. Push: `git push`
7. On GitHub, open the **Pull requests** tab → **New pull request**, select your branch, describe your changes, and request reviews from your teammates.

## Tator output transfer

Completed detections, tracks, clusters, and species labels can be published to
the corresponding videos in Tator from **Cluster Review → Export to Tator**.
Configure the connection in `.env` (see `.env.example`):

```dotenv
TATOR_HOST=https://cloud.tator.io
TATOR_TOKEN=your_api_token
TATOR_PROJECT_ID=123
```

The export dialog performs a read-only preflight first. It shows the destination
project, matched and missing media, annotation counts, type/version actions, and
the exact mapping from detections to box localizations and tracks to
localization-associated states. Export remains disabled until every processed
video has a unique media match.

Tracks you deleted in Review and tracks that aren't in any cluster are never
exported. **Only reviewed clusters** is ticked by default: it exports just the
clusters someone confirmed, rejected or marked uncertain. Untick it to include
unreviewed clusters with their model suggestion. A progress bar shows the upload.

The first successful transfer creates the `NatGeo Organism Detection` box type
and `NatGeo Organism Track` state type if they do not already exist. Each unique
set of local outputs is written to its own Tator Version. Stable `elemental_id`
values connect the same boxes and tracks across versions; an unchanged rerun is
idempotent and never overwrites researcher-created marks or deleted variants.

Tator media must already exist in the selected project. Matching uses the
mission manifest and detections CSV filenames, including a case-insensitive
fallback for `.mp4`/`.MP4` and camera marker differences.
