# Hand Gesture Writing with Autofix

Write in the air using only your index finger and a webcam. The app tracks
your hand in real time, draws your writing in neon, and replaces messy
letters with clean, straight ones.

## Features

- **Air writing:** write with your index finger, no special hardware needed
- **Autofix:** turns messy capital letters and numbers into clean ones
- **Neat words:** lines up letters and matches their size and spacing
- **Two pen modes:** finger gesture, or the Space key for more control
- **Easy editing:** six colors, undo, clear, and restore your original writing
- **Visual effects:** neon hand skeleton, finger threads and a magic shield
- **Runs locally:** video is processed on your own computer

## Requirements

- Python 3.11
- A webcam

## Setup

```bash
git clone https://github.com/YOUR-USERNAME/hand-gesture-writing-with-autofix.git
cd hand-gesture-writing-with-autofix
python -m venv venv
```

Activate the environment on Windows:

```powershell
venv\Scripts\activate
```

Install the packages and run the app:

```bash
pip install mediapipe==0.10.14 "numpy<2"
python main.py
```

MediaPipe also installs OpenCV. Newer MediaPipe versions may not work,
because this project uses `mp.solutions`.

## How to write

1. Point your index finger where you want to start.
2. Press **Space** to put the pen down, then write a capital letter.
3. Press **Space** again to lift the pen.
4. Wait 1.5 seconds and the letter fixes itself.
5. Leave a big gap to start a new word.

To write without the keyboard, press `m` for finger mode. Raise only your
index finger to write, and raise your middle finger too to stop.

## Controls

Click the video window first so it can receive key presses.

| Key | Action |
|---|---|
| `Space` | Pen down / up |
| `m` | Finger mode |
| `c` | Next color |
| `z` | Undo, or restore your original writing |
| `x` | Clear everything |
| `f` | Autofix on / off |
| `n` | Switch between letters and numbers |
| `w` | Writing on / off |
| `b` | Finger threads on / off |
| `s` | Magic shield on / off |
| `a` | Palm aura on / off |
| `q` | Quit |

## How it works

1. **OpenCV** reads each frame from the webcam.
2. **MediaPipe** finds 21 points on each hand, including the index fingertip.
3. The fingertip path is smoothed and drawn as a neon line.
4. After a short pause, nearby lines are grouped into one letter.
5. The letter is turned into 32 points and compared with stored shapes.
6. The closest match replaces the original writing.

## Settings

Change these in the `Config` class in `main.py`:

| Setting | Default | What it does |
|---|---|---|
| `letter_size` | `0.6` | Size of fixed letters compared with your writing |
| `letter_thickness` | `4` | Line thickness of fixed letters |
| `fix_delay` | `1.5` | Seconds to wait before fixing |
| `pen_steadiness` | `80.0` | Higher is steadier, lower is faster |

## Current limits

- Capital letters A-Z and numbers 0-9 only
- No joined handwriting
- Similar shapes, such as 5 and 6, can be mixed up
- Works best in good lighting

## Future ideas

- Bangla letters and digits
- Lowercase letters
- Writing on top of slides and other apps

## Author

Imrul Kayes Khan
