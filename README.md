# Vehicle Counting and Tracking

Detecting, tracking and counting vehicles in traffic video with **YOLO11n**, **ByteTrack** and a virtual counting line, with a **Streamlit** app and a measured error analysis.

![Demo](reports/figures/demo.gif)

*White box: not counted yet. Green box: counted after crossing the red line.*

## Highlights

| | Result |
|---|---|
| Counting vs. manual count (1 minute, about 170 vehicles) | error **under 2%** |
| Tracking on UA-DETRAC (4 videos, 5,395 frames) | **MOTA 0.766**, **IDF1 0.826** |
| Full video report (34 minutes) | 5,181 crossings counted, 6.9% heavy vehicles |
| Speed on a MacBook M2 Pro | about 60 frames per second (video is 25 fps) |

## Problem

Traffic planning needs to know how many vehicles pass, in which direction and of what type. Counting by hand is slow and expensive. This project turns a fixed-camera video into a count and a 5-minute traffic report.

## Approach

| Step | What | Why |
|---|---|---|
| 1. Data | Read a 34-minute highway video with OpenCV, check that the camera is fixed | A fixed camera means one counting line works for the whole video |
| 2. Detection | COCO-pretrained YOLO11n, vehicle classes only, class-agnostic NMS | Without it, one vehicle could get both a "car" and a "truck" box |
| 3. Tracking | ByteTrack gives each vehicle an ID across frames | The same vehicle must not be counted again in every frame |
| 4. Counting | A vehicle is counted once, when its box center crosses the line | Line position chosen from data: y = 450, where few tracks start or end |
| 5. Evaluation | Manual count + MOTA / IDF1 on UA-DETRAC | Measure the error instead of assuming it works |
| 7. App | Streamlit: upload a video, choose the line, download the video and CSV | Usable without writing code |

## Results

### Traffic report

![5-minute report](reports/figures/sayim_5dk.png)

Moving the line by 50 pixels changes the total by at most 0.4%, so the result does not depend on its exact position.

### Tracking quality (UA-DETRAC)

| Video | MOTA | IDF1 | Precision | Recall | ID switches |
|---|---|---|---|---|---|
| Day, light traffic | 0.742 | 0.785 | 0.977 | 0.764 | 36 |
| Day, dense traffic | 0.716 | 0.795 | 0.949 | 0.758 | 38 |
| Night | 0.909 | 0.951 | 0.976 | 0.933 | 8 |
| Wet road, dense traffic | 0.757 | 0.805 | 0.957 | 0.794 | 68 |
| **Overall** | **0.766** | **0.826** | **0.960** | **0.801** | **150** |

![Tracking metrics](reports/figures/takip_metrikleri.png)

- **Night scored best, but not because night is easier.** Vehicles in that video are much closer to the camera (median height 84 px, against 32 px in the light daytime video).
- **Vehicle size matters most:** 97% of vehicles taller than 60 px are found, but only 53% of those under 25 px.
- The main error is missed vehicles, not false ones (precision 0.96, recall 0.80).

### Where do the extra counts come from?

![Double counts](reports/figures/cift_sayim_ornekleri.jpg)

Long trucks. YOLO sometimes detects the cab, the load and the trailer separately; each part gets its own ID and crosses the line. In the checked minute, three trucks caused four extra counts.

## Limitations

- Long vehicles can be counted more than once, so the heavy vehicle share is probably too high.
- The manual check covers one minute of daytime video. Extra and missed vehicles can cancel out, so the net error looks smaller than the real one.
- One UA-DETRAC video per condition, with different camera angles: the effect of light cannot be fully separated from vehicle size.
- The model confuses trucks and buses, so they are reported together as heavy vehicles.

## Next steps

- Do not count a small box that lies inside a larger truck box at the line
- Fine-tune YOLO on UA-DETRAC to find small vehicles better
- Estimate speed with camera calibration

## How to run

```bash
git clone https://github.com/nurgulklc123/arac_sayma_takip.git
cd arac_sayma_takip
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

streamlit run app/app.py      # web app at http://localhost:8501
python src/evaluate.py        # tracking metrics (needs the UA-DETRAC test zip in data/raw/ua_detrac/)
```

Use `python src/evaluate.py --cihaz cpu` on computers without Apple Silicon. Videos, data and model weights are not stored in the repo.

## Project structure

```
├── app/app.py              Streamlit app
├── notebooks/              step-by-step analysis (video, detection, tracking, counting, evaluation)
├── src/
│   ├── track.py            YOLO + ByteTrack, results to CSV
│   ├── count.py            line crossing counter
│   ├── report.py           5-minute traffic report
│   ├── draw.py             draws boxes and counters on the video
│   └── evaluate.py         MOTA / IDF1 on UA-DETRAC
└── reports/                tables and figures
```

## Tools

Python, Ultralytics YOLO11, ByteTrack, OpenCV, pandas, motmetrics, matplotlib, Streamlit, Git/GitHub (one branch and pull request per step).

---

Nurgül Kılıç · [GitHub](https://github.com/nurgulklc123)
