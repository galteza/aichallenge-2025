import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from math import comb

# ===============================
# Bézier curve math
# ===============================
def bezier_curve(P, n_points=200):
    """Compute Bézier curve from control points P."""
    n = len(P) - 1
    t = np.linspace(0, 1, n_points)
    curve = np.zeros((n_points, 2))
    for i in range(n+1):
        bernstein = comb(n, i) * (1-t)**(n-i) * (t**i)
        curve += np.outer(bernstein, P[i])
    return curve

def curvature_numeric(curve_points):
    """Compute curvature along a curve (numeric approximation)."""
    x = curve_points[:,0]
    y = curve_points[:,1]

    dx = np.gradient(x)
    dy = np.gradient(y)
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)

    curvature = np.abs(dx*ddy - dy*ddx) / (dx**2 + dy**2)**1.5
    return curvature

# ===============================
# Interactive drawing tool
# ===============================
control_points = []
all_curves = []

def onclick(event):
    global control_points, all_curves

    # Left click → add control point
    if event.button == 1 and event.inaxes:
        control_points.append([event.xdata, event.ydata])
        redraw()

    # Right click → finalize curve
    elif event.button == 3 and len(control_points) >= 2:
        curve = bezier_curve(np.array(control_points))
        all_curves.append(curve)
        redraw()

        # Output curve data
        print("\n--- New Bézier curve ---")
        print("Control points:", control_points)
        print("Sampled curve points:\n", curve)

        # Compute curvature
        curv = curvature_numeric(curve)
        print(f"Curvature stats: min={curv.min():.4f}, max={curv.max():.4f}, mean={curv.mean():.4f}")

        # Optional curvature plot
        plt.figure()
        plt.plot(curv)
        plt.title("Curvature along Bézier curve")
        plt.xlabel("Sample index along curve")
        plt.ylabel("Curvature")
        plt.show(block=False)

        # Symbolic form (optional)
        try:
            import sympy as sp
            t = sp.symbols('t')
            n = len(control_points) - 1
            Bx = sum(comb(n,i)*(1-t)**(n-i)*t**i*control_points[i][0] for i in range(n+1))
            By = sum(comb(n,i)*(1-t)**(n-i)*t**i*control_points[i][1] for i in range(n+1))
            print("Parametric equations:")
            print("x(t) =", sp.simplify(Bx))
            print("y(t) =", sp.simplify(By))
        except ImportError:
            print("Install sympy for symbolic equations.")

        # Reset control points for next curve
        control_points = []

def on_key(event):
    """Undo feature with 'u' key."""
    global control_points, all_curves
    if event.key == 'u':
        if control_points:  # undo last control point
            control_points.pop()
            print("Undid last control point.")
        elif all_curves:  # undo last finalized curve
            all_curves.pop()
            print("Undid last curve.")
        redraw()

def redraw():
    """Redraw scatter plot, curves, and active control points."""
    ax.clear()
    ax.scatter(df['x'], df['y'], s=10, c='gray', label="CSV points")
    # draw all finalized curves
    for curve in all_curves:
        ax.plot(curve[:,0], curve[:,1], 'b-')
    # draw current control points
    if control_points:
        cps = np.array(control_points)
        ax.plot(cps[:,0], cps[:,1], 'ro--')
    ax.set_title("Left-click=add point, Right-click=finalize, 'u'=undo")
    ax.legend()
    fig.canvas.draw()

# ===============================
# Main
# ===============================
# Load CSV (must have 'x' and 'y' columns)
csv_file = "your_data.csv"  # <-- replace with your CSV file path
df = pd.read_csv(csv_file)

fig, ax = plt.subplots()
redraw()

# Connect events
fig.canvas.mpl_connect('button_press_event', onclick)
fig.canvas.mpl_connect('key_press_event', on_key)

plt.show()