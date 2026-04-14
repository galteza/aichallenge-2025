import numpy as np
import pandas as pd
import tkinter as tk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import os
from math import comb

# ===============================
# Bézier curve math
# ===============================
def bezier_curve(P, n_points=10):
    """Compute Bézier curve from control points P."""
    P = np.array(P)
    n = len(P) - 1
    t = np.linspace(0, 1, n_points)
    curve = np.zeros((n_points, 2))
    for i in range(n+1):
        bernstein = comb(n, i) * (1-t)**(n-i) * (t**i)
        curve += np.outer(bernstein, P[i])
    return curve

def arc_lengths(P):
    """Compute arc lengths between consecutive points."""
    P = np.array(P)
    ds = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate(([0], np.cumsum(ds)))
    return s, ds

def yaw_from_polyline(P):
    # Central difference for interior, forward/backward for ends
    N = len(P)
    yaw = np.zeros(N)
    for i in range(N):
        if i == 0:
            d = P[1] - P[0]
        elif i == N - 1:
            d = P[-1] - P[-2]
        else:
            d = P[i+1] - P[i-1]
        yaw[i] = np.arctan2(d[1], d[0])
    return yaw

def quat_from_yaw(yaw):
    # Planar quaternion: (0, 0, sin(yaw/2), cos(yaw/2))
    half = 0.5 * yaw
    z = np.sin(half)
    w = np.cos(half)
    x = np.zeros_like(z)
    y = np.zeros_like(z)
    return x, y, z, w

def speed_plan_simple(P, 
                      v_min=1.0, v_max=15.0,
                      a_acc_max=1.5, a_dec_max=2.5):
    """Compute speed profile along path P using acceleration/deceleration limits."""
    P = np.array(P)
    s, ds = arc_lengths(P)
    N = len(P)
    v = np.full(N, v_max)

    # Forward pass: acceleration limit
    for i in range(1, N):
        v[i] = min(v[i], np.sqrt(v[i-1]**2 + 2*a_acc_max*ds[i-1]))

    # Backward pass: deceleration limit
    for i in range(N-2, -1, -1):
        v[i] = min(v[i], np.sqrt(v[i+1]**2 + 2*a_dec_max*ds[i]))

    # Clip to min speed
    v = np.clip(v, v_min, v_max)
    return v


class PathDrawer:
    def __init__(self, csv_path_for_ref):
        self.csv_path_for_ref = csv_path_for_ref
        print(f"Loading data from {csv_path_for_ref}")
        self.ref_path = pd.read_csv(csv_path_for_ref)

        # Load background points (map edges)
        margin = 10
        edge_points = pd.read_csv("points.csv")
        self.map = edge_points
        self.x_min = edge_points["x"].min() - margin
        self.x_max = edge_points["x"].max() + margin
        self.y_min = edge_points["y"].min() - margin
        self.y_max = edge_points["y"].max() + margin

        self.control_points = []
        self.curves = []
        self.path_points = []
        
        self.speeds = None  # store speed

        self.setup_gui()

    def setup_gui(self):
        self.root = tk.Tk()
        self.root.title("Path Drawer")

        # Control Panel
        control_frame = tk.Frame(self.root)
        control_frame.pack(side=tk.TOP, fill=tk.X)

        # Save Button
        tk.Button(control_frame, text="Save Path", command=self.save_modified_path).pack(side=tk.LEFT)
        tk.Button(control_frame, text="Compute Speed", command=self.compute_speed).pack(side=tk.LEFT)
        tk.Button(control_frame, text="Select Last Point", command=self.select_last_point).pack(side=tk.LEFT)


        # Matplotlib figure
        self.fig = Figure(figsize=(12, 8))
        self.ax = self.fig.add_subplot(111)
        self.fig.subplots_adjust(left=0.1, right=0.95, top=0.9, bottom=0.1)

        # Canvas
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=1)

        # Bind events
        self.canvas.mpl_connect("button_press_event", self.add_point)
        # self.canvas.get_tk_widget().bind("<Button-1>", self.add_point)      # Left click
        self.canvas.get_tk_widget().bind("<Button-3>", self.finalize_curve) # Right click
        self.root.bind_all("u", self.undo)
        self.root.bind_all("<Control-z>", self.undo)

        # Initial draw
        self.redraw_all()

    def save_modified_path(self):
        if not self.path_points:
            return
        # Generate new filename from original path
        dir_path = os.path.dirname(self.csv_path_for_ref)
        base_name = os.path.basename(self.csv_path_for_ref)
        name_without_ext = os.path.splitext(base_name)[0]
        new_file_name = f"{name_without_ext}_redrawn.csv"
        new_path = os.path.join(dir_path, new_file_name)
        
        P = np.array(self.path_points)
        N = len(P)

        yaw = yaw_from_polyline(P)

        # Convert 2D yaw to quaternion (x, y, z, w)
        quat_x , quat_y , quat_z , quat_w = quat_from_yaw(yaw)

        # Speed
        if self.speeds is not None and len(self.speeds) == N:
            speed = self.speeds
        else:
            speed = np.full(N, 0.0)

        # Create DataFrame
        df = pd.DataFrame({
            "x": P[:,0],
            "y": P[:,1],
            "z": np.zeros(N),
            "x_quat": quat_x,
            "y_quat": quat_y,
            "z_quat": quat_z,
            "w_quat": quat_w,
            "speed": speed
        })

        df.to_csv(new_path, index=False)
        

        # df = pd.DataFrame(self.path_points, columns=["x", "y"])
        # df.to_csv(new_path, index=False)
        print(f"Saved path to {new_path}")
        
    
    def compute_speed(self):
        if not self.path_points:
            print("No path points to compute speed.")
            return
        self.speeds = speed_plan_simple(self.path_points, v_min=1.0, v_max=15.0)
        print("Speed computed!")
        self.redraw_all()
    
    def select_last_point(self):
        """Set the last point of the last curve as the current control point."""
        if not self.curves:
            print("No curves yet.")
            return
        last_curve = self.curves[-1]
        last_point = last_curve[-1]
        self.control_points = [tuple(last_point)]
        print(f"Selected last point: {last_point}")
        self.redraw_all()

    def add_point(self, event):
        # Convert from pixel coords → data coords
        x, y = self.ax.transData.inverted().transform((event.x, event.y))
        self.control_points.append((x, y))
        self.redraw_all()

    def finalize_curve(self, event=None):
        if len(self.control_points) < 2:
            return
        curve = bezier_curve(self.control_points, n_points=200)
        self.curves.append(curve)
        self.path_points.extend(curve.tolist())

        # Keep last point as the start for next curve
        last_point = curve[-1]
        self.control_points = [tuple(last_point)]

        self.redraw_all()

    def undo(self, event=None):
        if self.control_points:  # Undo last control point
            self.control_points.pop()
        elif self.curves:  # Undo last curve
            self.curves.pop()
            self.path_points = [pt for curve in self.curves for pt in curve.tolist()]
        self.redraw_all()

    def redraw_all(self):
        self.ax.clear()

        # Draw map and reference path
        self.ax.scatter(self.map["x"], self.map["y"], color="black", s=5)
        self.ax.plot(self.ref_path["x"], self.ref_path["y"], color="green", label="Reference")

        # Draw all finalized curves
        for curve in self.curves:
            self.ax.plot(curve[:, 0], curve[:, 1], color="blue", linewidth=2)

        # Draw current control points + preview
        if self.control_points:
            cp = np.array(self.control_points)
            self.ax.plot(cp[:, 0], cp[:, 1], "ro--", label="Control Points")

        # Graph settings
        self.ax.set_aspect("equal")
        self.ax.grid(True)
        self.ax.set_xlim(self.x_min, self.x_max)
        self.ax.set_ylim(self.y_min, self.y_max)
        self.ax.set_xlabel("X (m)")
        self.ax.set_ylabel("Y (m)")
        self.ax.legend()

        self.canvas.draw()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
    else:
        csv_path = "raceline_awsim_30km_from_garage.csv"

    print(f"Starting visualization with file: {csv_path}")
    try:
        visualizer = PathDrawer(csv_path)
        visualizer.run()
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)
