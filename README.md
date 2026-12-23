# Color Detector

A desktop app that matches an object's colour to a number you have taught it, using a webcam.

I had many thread spools that belonged in numbered boxes, and they got mixed up. Sorting them by eye was slow, so I built this to tell me which box each spool came from.

## How it works

1. **Add mode:** point the crosshair at a spool, click, and enter its box number. The app averages a 7×7 pixel area at the centre and saves the colour to `colors.csv`.
2. **Scan mode:** point at an unknown spool. A k-nearest-neighbours model shows up to five closest matches, each with a score.
3. **Correct it:** click in scan mode to enter the right number. The correction is saved and the model retrains.

Scanning starts working once at least two colours are saved.

## Run it

You need Python 3 and a webcam.

```bash
pip install -r requirements.txt
python main.py
```

## Built with

Python, OpenCV, scikit-learn, pandas and PySide6.

## Limitations

Matching uses raw RGB values, so results depend on lighting. Scan under the same light you used when adding colours. The score is a simple distance measure, not a probability.
