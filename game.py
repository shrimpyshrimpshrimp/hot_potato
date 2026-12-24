import math
import threading
import time
import tkinter as tk
from pathlib import Path

import numpy as np
import pygame

import receive
from receiver import Receiver

GAME_SECONDS = 45
BEEP_START = 1.1
BEEP_END = 0.08
BEEP_CURVE = 5
ASSETS = Path(__file__).with_name("assets")
RATE = 44100
COLORS = {"idle": "black", "hand": "red", "air": "green"}

state = "idle"
playing = False
time_left = GAME_SECONDS
last_tick = 0
show_time = False


def listen():
    with Receiver() as receiver:
        for sample in receiver.samples():
            receive.on_sample(sample)


def make_track():
    peep = np.frombuffer(pygame.mixer.Sound(ASSETS / "peep.wav").get_raw(), dtype=np.int16)
    short = np.frombuffer(pygame.mixer.Sound(ASSETS / "peep_short.wav").get_raw(), dtype=np.int16)
    track = np.zeros(int((GAME_SECONDS + 1) * RATE), dtype=np.int16)
    t = 0
    while t < GAME_SECONDS:
        gap = beep_gap(t / GAME_SECONDS)
        beep = peep if gap > 0.2 else short
        i = int(t * RATE)
        track[i:i + len(beep)] = beep
        t += gap
    return track[:int(GAME_SECONDS * RATE)]


def play_track():
    played = int((GAME_SECONDS - time_left) * RATE)
    pygame.mixer.Sound(buffer=track[played:].tobytes()).play()


def set_state(new_state):
    global state
    state = new_state
    root.config(bg=COLORS[state])
    label.config(bg=COLORS[state])


def start(event):
    global playing
    if playing:
        return
    if receive.state is None:
        label.config(text="No phone")
        return
    playing = True
    countdown(["3", "2", "1", "GO"])


def countdown(words):
    global time_left, last_tick
    if words:
        label.config(text=words[0])
        root.after(1000, countdown, words[1:])
    else:
        time_left = GAME_SECONDS
        last_tick = time.monotonic()
        tick()


def beep_gap(progress):
    curve = math.expm1(BEEP_CURVE * progress) / math.expm1(BEEP_CURVE)
    return 1 / (1 / BEEP_START + (1 / BEEP_END - 1 / BEEP_START) * curve)


def tick():
    global time_left, last_tick
    now = time.monotonic()
    if state == "hand":
        time_left -= now - last_tick
    last_tick = now

    if time_left <= 0:
        end()
        return

    new_state = "air" if receive.state == "AIR" else "hand"
    if new_state != state:
        set_state(new_state)
        if new_state == "hand":
            play_track()
        else:
            pygame.mixer.stop()

    label.config(text=f"{time_left:.1f}" if show_time else "")
    root.after(20, tick)


def end():
    global playing
    playing = False
    pygame.mixer.stop()
    boom.play()
    set_state("idle")
    label.config(text="BOOM!")


def space(pressed):
    global show_time
    show_time = pressed


pygame.mixer.init(RATE, -16, 1, 2048, allowedchanges=0)
boom = pygame.mixer.Sound(ASSETS / "explosion.mp3")
track = make_track()
root = tk.Tk()
root.title("Hot Potato")
root.geometry("900x600")
label = tk.Label(root, font=("Helvetica", 120), fg="white")
label.place(relx=0.5, rely=0.5, anchor="center")
root.bind("<Button-1>", start)
root.bind("<Return>", start)
root.bind("<KeyPress-space>", lambda event: space(True))
root.bind("<KeyRelease-space>", lambda event: space(False))
set_state("idle")

if __name__ == "__main__":
    threading.Thread(target=listen, daemon=True).start()
    root.mainloop()
