"""Interactive observer. Free camera previews are excluded from policy trials."""
import argparse
import numpy as np
from matplotlib import pyplot as plt
from .world import Room, LIMIT
from .render import camera


class Viewer:
    def __init__(self, seed):
        self.seed = seed
        self.room = Room(seed)
        self.depth = False
        self.message = "Ready"
        self.fig, self.ax = plt.subplots(figsize=(10, 7), facecolor="#0e1c2c")
        self.fig.subplots_adjust(left=.03, right=.97, bottom=.16, top=.9)
        # Matplotlib has shortcuts of its own. S would open a save dialog.
        manager = self.fig.canvas.manager
        if manager and manager.key_press_handler_id is not None:
            self.fig.canvas.mpl_disconnect(manager.key_press_handler_id)
        self.fig.canvas.mpl_connect("key_press_event", self.key)
        self.fig.text(.5, .09, "W/S drive    A/D strafe    ←/→ pan    Space capture    V range view",
                      color="white", ha="center")
        self.fig.text(.5, .045, "Observer mode    •    R reset    N next map    Q exit",
                      color="#a9bbd0", ha="center")
        self.draw()

    def draw(self):
        room = self.room
        self.ax.clear()
        self.ax.axis("off")
        self.ax.imshow(camera(room, depth=self.depth), cmap="viridis", vmin=0, vmax=8)
        self.ax.set_title(f"Map {self.seed}    /    {room.t}/{LIMIT} steps    /    "
                          f"{room.left} captures left    /    {self.message}",
                          color="white", pad=14)
        self.fig.canvas.draw_idle()

    def key(self, event):
        key = event.key
        room = self.room
        if key == "q":
            plt.close(self.fig)
            return
        if key in ("r", "n"):
            self.seed += int(key == "n")
            self.room = Room(self.seed)
            self.message = "Ready"
        elif key == "v":
            self.depth = not self.depth
        elif key in ("w", "s", "a", "d", "left", "right", " "):
            if room.t >= LIMIT or room.travel >= 17-1e-8:
                self.message = "Reset to continue"
            elif key == " " and not room.left:
                self.message = "No captures left"
            else:
                c, s = np.cos(room.pan), np.sin(room.pan)
                forward = int(key == "w") - int(key == "s")
                sideways = int(key == "a") - int(key == "d")
                velocity = np.array([c*forward-s*sideways, s*forward+c*sideways])
                turn = .25*(int(key == "left")-int(key == "right"))
                _, hits = room.step(velocity, turn, key == " ")
                self.message = f"{hits} detections" if key == " " else "Tracking"
                if np.linalg.norm(room.data.qpos-room.route[-1]) < .38:
                    self.message = "Goal reached"
                else:
                    self.message += f"   Δgoal {np.linalg.norm(room.mu-room.route[-1]):.1f} m"
        self.draw()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=100)
    viewer = Viewer(parser.parse_args().seed)
    plt.show()
