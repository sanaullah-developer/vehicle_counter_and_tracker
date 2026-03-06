# Car Counter

Simple car counting project using YOLO + SORT tracking with a mask and line crossing.

## Files
- `app.py`: main script for detection, tracking, and counting
- `sort.py`: tracking logic
- `mask.png`: region mask for the video
- `video/cars.mp4`: input video

## Setup
```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run
```bash
python app.py
```

Press `q` to quit the app window.

## Credit
`sort.py` is based on SORT by Alex Bewley with modifications for this project. Original code can be found here: [https://github.com/abewley/sort](https://github.com/abewley/sort)
