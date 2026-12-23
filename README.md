<p align="center">
  <img src="web/img/car.jpg" alt="Carnegie Mellon Racing's car 46 driving between orange cones" width="100%">
</p>

<h1 align="center">Sammie</h1>

<p align="center">
  <b>A review site for checking SAM 3's cone labels before they become training data</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12-a71e31?style=flat-square&logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/labels-SAM%203-1a1a1a?style=flat-square" alt="Labels from SAM 3">
  <img src="https://img.shields.io/badge/built%20on-CVAT-1a1a1a?style=flat-square" alt="Built on CVAT">
  <img src="https://img.shields.io/badge/server-Starlette-1a1a1a?style=flat-square" alt="Starlette server">
  <img src="https://img.shields.io/badge/database-SQLite-1a1a1a?style=flat-square" alt="SQLite database">
  <img src="https://img.shields.io/badge/export-YOLO-a71e31?style=flat-square" alt="YOLO export">
</p>

<p align="center">
  <a href="#how-it-works">How it works</a> |
  <a href="#features">Features</a> |
  <a href="#setup">Setup</a> |
  <a href="#usage">Usage</a> |
  <a href="#keyboard-shortcuts">Shortcuts</a> |
  <a href="#project-layout">Layout</a>
</p>

Sammie is a human-in-the-loop data verification platform for the cone labels that train Carnegie Mellon Racing's driverless YOLO detector. To train and fine-tune YOLO, we need a large set of labeled cone images, so we use SAM 3 to find blue, yellow, and orange cones from text prompts instead of labeling every frame by hand. However, SAM 3 can still miss a cone, box the wrong object, or assign the wrong color, and YOLO would learn from those errors.

To catch those errors before training, Sammie has reviewers go through each frame, where they can fix the boxes, sort the cones by color, and approve the frame once everything is correct. Each approval, assignment, and label change is recorded in a SQLite database through a Python backend, so only the frames that passed review are exported as a YOLO dataset. The frames and boxes themselves are stored in [CVAT](https://github.com/cvat-ai/cvat), an open-source image annotation tool.

## How it works

Sammie is made up of a review page in the browser and a Python server built with Starlette. The server connects the page to two places: CVAT, which stores the frames and boxes, and a SQLite database, which stores the review records. When a reviewer opens a task, the server combines the two to show each frame with its boxes and review status.

```mermaid
flowchart LR
    A["Browser<br/>HTML, CSS, JavaScript"] <-->|JSON API| B["Starlette server<br/>Python"]
    B <-->|CVAT SDK| C[("CVAT<br/>frames and boxes")]
    B <-->|sqlite3| D[("SQLite<br/>review records")]
    B -->|Export| E["YOLO dataset"]
```

- **Label import:** A review task starts with the frames and the labels that SAM 3 made for them. Before creating the task, the server matches each label to its frame, by file name for `.json` files and by frame number for `.csv` files, and stops the upload if a frame is missing or a class is not recognized. CVAT `.xml` and COCO files are already in a format CVAT can read, so they are passed to its own importer.
- **Box edits:** When a reviewer moves, relabels, adds, or deletes a box, the server saves the change to CVAT right away, so CVAT always has the latest labels. It also logs who made the change and when in SQLite. For a deleted box, the log keeps a full copy, which is how a cone removed by mistake can be restored.
- **Approvals:** Approving a frame means that its boxes are correct at that moment, so Sammie has to remember exactly which boxes were approved. To do this, it combines the class, corners, and occlusion flag of every box on the frame into a SHA-256 hash, which works like a fingerprint, and saves it with the reviewer's name and the time.
- **Change detection:** A frame can still be edited after it is approved, either in Sammie or directly in CVAT. Each time a task is loaded, the server calculates the hash again and compares it with the saved one. If they do not match, the boxes have changed and the frame returns to review. A similar check runs during approval, in case someone else edits the frame while a reviewer is still looking at it.
- **Frame loading:** Reviewers move through hundreds of frames in order, so waiting for each image to load would slow them down. Since CVAT stores frames in groups called chunks, the server downloads a whole chunk at once, keeps it in memory, and fetches the next chunk in the background.
- **Export:** When the dataset is downloaded, the server checks the hashes one last time and keeps only the frames that are still approved. It then converts their boxes to YOLO's normalized coordinates and packages them in a zip file with the full quality images and a `data.yaml` file that lists the classes.

## Features

| Feature | What it does |
|---|---|
| **Approve frames** | Approves a frame or marks it as needing a fix, with boxes that can be drawn, moved, resized, relabeled, or deleted on the same screen |
| **Sort cones** | Shows a close-up of one cone at a time, so its color can be set with a number key |
| **Gallery** | Shows every frame as a thumbnail that can be approved or marked directly |
| **Assignments** | Splits the frames evenly between reviewers and tracks the progress of each one |
| **New task** | Creates a CVAT task from pictures or a video, along with their label files |
| **CVAT sync** | Opens an issue in CVAT when a frame needs a fix, and resolves it once the frame is approved |
| **Undo** | Records every change to a box, so a cone deleted by mistake can be restored |
| **Export** | Downloads the approved frames as a YOLO dataset |

## Setup

Sammie needs Python 3.12 and a running copy of CVAT ([install guide](https://docs.cvat.ai/docs/administration/community/basics/installation/)), which it looks for at `http://localhost:8080` by default.

### 1. Get the code

```bash
git clone https://github.com/ipyoon/sammie.git
cd sammie
python3.12 -m venv venv
source venv/bin/activate
```

### 2. Install the review site

```bash
pip install cvat-sdk==2.80.0 starlette==1.10.0 python-multipart==0.0.32 uvicorn==0.54.0 pillow "opencv-python<5" "numpy<2"
```

If the frames are already labeled, this is enough to run the site and step 3 can be skipped.

### 3. Install SAM 3 (optional)

This is only needed to make new labels with the scripts in this repo.

SAM 3 is written for NVIDIA GPUs, so running it on Apple Silicon requires [`sam3-mac`](https://github.com/benreichman/sam3-mac), a small package that patches it. Both are installed from GitHub:

```bash
pip install "setuptools<81" "numpy<2" "opencv-python<5" torch==2.14.1 torchvision==0.29.1 mcap "rosbags>=0.9" einops scikit-image pycocotools pandas psutil "git+https://github.com/facebookresearch/sam3.git" "git+https://github.com/benreichman/sam3-mac.git"
```

The version limits are needed because SAM 3 requires NumPy 1, while OpenCV 5 requires NumPy 2. SAM 3 also fails to import on PyTorch 2.16.

The model weights also require approval from Meta, which can be requested at [facebook/sam3](https://huggingface.co/facebook/sam3). Once approved, log in with a read token:

```bash
hf auth login
```

## Usage

### Label a recording

This step can be skipped if the frames are already labeled. Otherwise, two separate scripts can extract frames from a ROS 2 `.mcap` recording and label them with SAM 3.

Find the camera topic in the recording:

```bash
python extract_frames.py --mcap session.mcap --list-topics
```

Save one out of every 30 frames, up to 200:

```bash
python extract_frames.py --mcap session.mcap --topic /camera/image_raw --every-n 30 --max-frames 200 --out frames/
```

Run SAM 3 on them:

```bash
python run_sam3.py --frames frames/ --out out_sam3/
```

The boxes are saved to `sam3_labels/` as one `.json` file per frame, and copies of the frames with the masks drawn on them are saved to `out_sam3/`. If SAM 3 finds nothing, try lowering the threshold with `--confidence-threshold 0.1`.

### Review

Start the site, then open [localhost:8092](http://localhost:8092) and sign in with your CVAT account:

```bash
python review_web.py
```

1. Click **New task**, then add the pictures or video and their label file.
2. Click **Assign** to split the frames if more than one person is reviewing.
3. Use **Sort cones** to set the color of any unknown cones.
4. Use **Approve frames** to check each frame, fixing its boxes if needed.
5. Export the approved frames.

A new task accepts four kinds of box files:

| File | Works with | Notes |
|---|---|---|
| SAM 3 `.json` | pictures | One per picture, matched by file name |
| `boxes.csv` | pictures or a video | Columns: `frame`, `colour`, `x0`, `y0`, `x1`, `y1` |
| CVAT `.xml` | pictures or a video | CVAT 1.1 format |
| COCO `.json` | pictures or a video | A single file |

### What the export looks like

```
<task>_approved_<count>_<date>.zip
├── images/      full quality frames
├── labels/      one YOLO .txt per frame
└── data.yaml    class names
```

| ID | Class |
|---|---|
| 0 | `blue_cone` |
| 1 | `yellow_cone` |
| 2 | `orange_cone` |
| 3 | `large_orange_cone` |
| 4 | `unknown_cone` |

### Settings

All of these are optional environment variables.

| Variable | Default | What it does |
|---|---|---|
| `CVAT_HOST` | `http://localhost:8080` | Where Sammie reaches CVAT |
| `CVAT_PUBLIC_URL` | same as `CVAT_HOST` | Where the browser opens CVAT |
| `REVIEW_PORT` | `8092` | Port for the review site |
| `REVIEW_BIND` | `127.0.0.1` | Address to listen on |
| `VERIFICATION_DB` | `verification.db` | Where decisions are stored |

Setting `REVIEW_BIND=0.0.0.0` lets other people on the same network open the site. Since reviewers enter their CVAT passwords and the site runs over plain HTTP, this should only be done on a trusted network.

## Keyboard shortcuts

Press <kbd>?</kbd> inside a task to see the full list.

**Approve frames**

| Key | Action |
|---|---|
| <kbd>A</kbd> | Approve and go to the next frame |
| <kbd>F</kbd> | Needs fix |
| <kbd>U</kbd> | Undo |
| <kbd>B</kbd> | Draw boxes |
| <kbd>1</kbd> to <kbd>9</kbd> | Change the selected box's class |
| <kbd>X</kbd> | Delete the selected box |
| <kbd>T</kbd> | Show or hide boxes |
| <kbd>E</kbd> | Open the frame in CVAT |
| <kbd>←</kbd> <kbd>→</kbd> | Previous or next frame |

**Sort cones**

| Key | Action |
|---|---|
| <kbd>1</kbd> to <kbd>9</kbd> | Set the cone's color |
| <kbd>X</kbd> | Not a cone |
| <kbd>S</kbd> | Skip |
| <kbd>U</kbd> | Undo |
| <kbd>Z</kbd> | Switch between the close-up and the full frame |

## Project layout

```
sammie/
├── extract_frames.py         .mcap recording to .jpg frames
├── run_sam3.py               frames to cone boxes
├── review_web.py             the review site's server
├── task_boxes.py             reads and checks uploaded box files
├── cvat_fingerprint.py       detects boxes that changed after approval
├── verification_tracker.py   stores decisions, assignments and box changes
├── web/                      the page itself: plain HTML, CSS and JavaScript
└── tests/                    runs the real server against a fake CVAT
```

## Tests

```bash
python -m unittest tests/test_review_web.py -v
```

The tests run against a fake CVAT, but they still need camera frames in `frames/` and matching labels in `sam3_labels/`. CMR's footage is not included in this repo, so follow the steps in [Label a recording](#label-a-recording) first.
