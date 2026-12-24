# Hot Potato

A Hot Potato game that uses the iPhone's accelerometer.
A random forest performs binary classification between in-air and in-hand motion.
The countdown stops when the phone is in the air and continues when it's in the hand.
Because in-air phases are short, the model was trained on continuous recordings,
which were first labeled by a rule-based algorithm and then later corrected by hand.

## Setup

Requires Python 3.

```bash
pip3 install numpy pandas scikit-learn joblib pygame-ce
```

Download the [LC Lab Stream Python receiver](https://lclab-stream.web.app/python-receiver.zip)
and copy `receiver.py` and the `web` folder into this folder.

## Usage

```bash
python3 game.py
```

1. Scan the QR code and start sending from the phone.
2. Click the screen or press Return to start.
3. Hold the space bar to show the timer.
