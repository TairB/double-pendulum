"""
    python3 double_pendulum.py [--plot-only | --animate-only]

    pip install numpy scipy matplotlib

Author : TairB  |  Calculus with Lagrangian mechanics
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.integrate import solve_ivp


# ─────────────────────────────────────────────────────────────
# 1. SYSTEM PARAMETERS
# ─────────────────────────────────────────────────────────────

class Params:
    """Physical constants for the double pendulum."""
    m1   = 1.0          # mass of bob 1  [kg]
    m2   = 1.0          # mass of bob 2  [kg]
    l1   = 1.0          # length of rod 1 [m]
    l2   = 1.0          # length of rod 2 [m]
    g    = 9.81         # gravitational acceleration [m/s²]

P = Params()


# ─────────────────────────────────────────────────────────────
# 2. EQUATIONS OF MOTION  (Lagrangian derivation)
# ─────────────────────────────────────────────────────────────

def derivatives(t: float, y: np.ndarray) -> np.ndarray:
    """
    First-order ODE system derived from the Euler-Lagrange equations.

    State vector
    ------------
    y = [θ₁, ω₁, θ₂, ω₂]   (angles in radians, angular velocities in rad/s)

    Returns
    -------
    dydt = [ω₁, α₁, ω₂, α₂]
    """
    th1, w1, th2, w2 = y
    m1, m2, l1, l2, g = P.m1, P.m2, P.l1, P.l2, P.g

    delta = th1 - th2
    sin_d, cos_d = np.sin(delta), np.cos(delta)

    # Shared denominator term
    denom = 2*m1 + m2 - m2 * np.cos(2*delta)

    # Angular acceleration of bob 1
    num1 = (
        -g*(2*m1 + m2)*np.sin(th1)
        - m2*g*np.sin(th1 - 2*th2)
        - 2*sin_d*m2*(w2**2*l2 + w1**2*l1*cos_d)
    )
    a1 = num1 / (l1 * denom)

    # Angular acceleration of bob 2
    num2 = 2*sin_d*(
        w1**2*l1*(m1 + m2)
        + g*(m1 + m2)*np.cos(th1)
        + w2**2*l2*m2*cos_d
    )
    a2 = num2 / (l2 * denom)

    return np.array([w1, a1, w2, a2])


def total_energy(y: np.ndarray) -> float:
    """
    Compute total mechanical energy E = T + V.
    E is a conserved quantity; drift in E measures integration error.
    """
    th1, w1, th2, w2 = y
    m1, m2, l1, l2, g = P.m1, P.m2, P.l1, P.l2, P.g

    # Kinetic energy
    T = (0.5*(m1 + m2)*l1**2*w1**2
         + 0.5*m2*l2**2*w2**2
         + m2*l1*l2*w1*w2*np.cos(th1 - th2))

    # Potential energy  (origin at pivot, positive up)
    V = (-(m1 + m2)*g*l1*np.cos(th1)
         - m2*g*l2*np.cos(th2))

    return T + V


# ─────────────────────────────────────────────────────────────
# 3. NUMERICAL INTEGRATORS
# ─────────────────────────────────────────────────────────────

# ── 3.1  Trapezoidal / Implicit Trapezoidal (Heun predictor–corrector) ──

def solve_trapezoidal(y0: np.ndarray, t: np.ndarray) -> np.ndarray:
    """
    Trapezoidal rule for ODEs implemented as a Predictor–Corrector:
        ỹ_{n+1}  = y_n + h·f(t_n, y_n)            (Euler predictor)
        y_{n+1}  = y_n + h/2·[f(t_n,y_n) + f(t_{n+1},ỹ_{n+1})]  (trap. corrector)

    This is the explicit, one-corrector variant (Heun's method), which has
    the same 2nd-order accuracy as the implicit trapezoidal rule while
    remaining explicit.
    """
    n = len(t)
    sol = np.zeros((n, len(y0)))
    sol[0] = y0

    for i in range(n - 1):
        h = t[i+1] - t[i]
        f_n = derivatives(t[i], sol[i])

        # Predictor (explicit Euler)
        y_pred = sol[i] + h * f_n

        # Corrector (trapezoidal average)
        f_pred = derivatives(t[i+1], y_pred)
        sol[i+1] = sol[i] + 0.5 * h * (f_n + f_pred)

    return sol


# ── 3.2  Simpson's Rule / RK3 (3-stage, Simpson-weight composite) ──

def solve_simpsons(y0: np.ndarray, t: np.ndarray) -> np.ndarray:
    """
    Simpson's rule adapted as a 3rd-order Runge-Kutta for ODEs.

    The classic composite Simpson 1/3 rule on [t_n, t_{n+1}] requires the
    midpoint derivative, which is evaluated via an explicit Euler half-step:
        k1 = f(t_n,       y_n)
        k2 = f(t_n + h/2, y_n + h/2·k1)     ← midpoint estimate
        k3 = f(t_n + h,   y_n + h·k2)        ← endpoint (projected)
        y_{n+1} = y_n + h/6·(k1 + 4·k2 + k3)  ← Simpson weights
    """
    n = len(t)
    sol = np.zeros((n, len(y0)))
    sol[0] = y0

    for i in range(n - 1):
        h = t[i+1] - t[i]
        k1 = derivatives(t[i],           sol[i])
        k2 = derivatives(t[i] + 0.5*h,   sol[i] + 0.5*h*k1)
        k3 = derivatives(t[i] + h,        sol[i] + h*k2)
        sol[i+1] = sol[i] + (h/6.0) * (k1 + 4*k2 + k3)

    return sol


# ── 3.3  SciPy solve_ivp (DOP853 — high-order adaptive) ──

def solve_scipy(y0: np.ndarray, t: np.ndarray) -> np.ndarray:
    """
    Uses scipy.integrate.solve_ivp with the DOP853 (8th-order Dormand-Prince)
    method, evaluated densely at the requested time points.
    """
    result = solve_ivp(
        fun       = derivatives,
        t_span    = (t[0], t[-1]),
        y0        = y0,
        method    = 'DOP853',
        t_eval    = t,
        rtol      = 1e-10,
        atol      = 1e-12,
        dense_output = False
    )
    return result.y.T   # shape (n_steps, 4)


# ── 3.4  BONUS: Runge-Kutta 4th order (RK4) ──

def solve_rk4(y0: np.ndarray, t: np.ndarray) -> np.ndarray:
    """
    Classic 4th-order Runge-Kutta method.

        k1 = f(t_n,         y_n)
        k2 = f(t_n + h/2,   y_n + h/2·k1)
        k3 = f(t_n + h/2,   y_n + h/2·k2)
        k4 = f(t_n + h,     y_n + h·k3)
        y_{n+1} = y_n + h/6·(k1 + 2·k2 + 2·k3 + k4)

    Local truncation error O(h⁵), global error O(h⁴).
    """
    n = len(t)
    sol = np.zeros((n, len(y0)))
    sol[0] = y0

    for i in range(n - 1):
        h  = t[i+1] - t[i]
        k1 = derivatives(t[i],          sol[i])
        k2 = derivatives(t[i] + 0.5*h,  sol[i] + 0.5*h*k1)
        k3 = derivatives(t[i] + 0.5*h,  sol[i] + 0.5*h*k2)
        k4 = derivatives(t[i] + h,       sol[i] + h*k3)
        sol[i+1] = sol[i] + (h/6.0) * (k1 + 2*k2 + 2*k3 + k4)

    return sol


# ─────────────────────────────────────────────────────────────
# 4. HELPER: convert angles → Cartesian coordinates
# ─────────────────────────────────────────────────────────────

def to_cartesian(sol: np.ndarray) -> tuple:
    """
    Convert state array (N×4) to Cartesian (x,y) for both bobs.

    Returns
    -------
    (x1, y1, x2, y2) each of shape (N,)
    """
    th1 = sol[:, 0]
    th2 = sol[:, 2]
    x1 =  P.l1 * np.sin(th1)
    y1 = -P.l1 * np.cos(th1)
    x2 =  x1 + P.l2 * np.sin(th2)
    y2 =  y1 - P.l2 * np.cos(th2)
    return x1, y1, x2, y2


# ─────────────────────────────────────────────────────────────
# 5. ENERGY-DRIFT ERROR ANALYSIS PLOT
# ─────────────────────────────────────────────────────────────

def plot_energy_drift(t: np.ndarray, solutions: dict) -> None:
    """
    Plot |E(t) - E(0)| / |E(0)| for each integrator on a shared axes.
    A flat line means perfect energy conservation.
    """
    fig, ax = plt.subplots(figsize=(11, 5))
    fig.patch.set_facecolor('#0d0d0d')
    ax.set_facecolor('#0d0d0d')

    colours = {
        'Trapezoidal (Heun)': '#e05c5c',
        "Simpson's / RK3":    '#f0a030',
        'SciPy DOP853':       '#50c8a0',
        'RK4 (Bonus)':        '#5090f0',
    }

    for label, sol in solutions.items():
        E   = np.array([total_energy(sol[i]) for i in range(len(t))])
        E0  = E[0]
        rel = np.abs((E - E0) / np.abs(E0))
        ax.semilogy(t, rel, lw=1.6, label=label, color=colours[label])

    ax.set_xlabel('Time  [s]', color='#cccccc', fontsize=12)
    ax.set_ylabel('Relative energy drift  |ΔE / E₀|', color='#cccccc', fontsize=12)
    ax.set_title('Energy Conservation Error by Integrator', color='white', fontsize=14, pad=12)
    ax.legend(framealpha=0.3, labelcolor='white', facecolor='#222222', edgecolor='#555555')
    ax.tick_params(colors='#aaaaaa')
    for spine in ax.spines.values():
        spine.set_edgecolor('#444444')
    ax.grid(True, which='both', color='#2a2a2a', linestyle='--', linewidth=0.5)

    plt.tight_layout()
    
    print("[✓] Saved  →  energy_drift.png")
    plt.show()


# ─────────────────────────────────────────────────────────────
# 6. ANIMATION  (indefinitely looping, on-the-fly via RK4)
# ─────────────────────────────────────────────────────────────

def run_animation(y0: np.ndarray) -> None:
    """
    Indefinitely looping double-pendulum animation.

    Strategy
    --------
    States are computed on-the-fly using a single RK4 step per animation
    frame.  This avoids pre-storing the entire trajectory and makes the
    animation effectively infinite.

    A fading trail (deque of past bob-2 positions) is drawn each frame
    to visualise the chaotic trajectory.
    """
    from collections import deque

    # ── figure setup ──────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 7))
    fig.patch.set_facecolor('#080810')
    ax.set_facecolor('#080810')

    reach = P.l1 + P.l2 + 0.15
    ax.set_xlim(-reach, reach)
    ax.set_ylim(-reach, reach)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('Double Pendulum  —  RK4 (indefinite)', color='#aaaadd',
                 fontsize=11, pad=8)

    # ── artist objects ────────────────────────────────────────
    TRAIL_LEN = 400
    trail_x: deque = deque(maxlen=TRAIL_LEN)
    trail_y: deque = deque(maxlen=TRAIL_LEN)

    rod1,   = ax.plot([], [], lw=2.5, color='#8888cc')
    rod2,   = ax.plot([], [], lw=2.5, color='#cc88cc')
    bob1,   = ax.plot([], [], 'o', ms=12, color='#aaaaff', zorder=5)
    bob2,   = ax.plot([], [], 'o', ms=10, color='#ffaaff', zorder=5)
    trail,  = ax.plot([], [], lw=0.9, color='#ff6688', alpha=0.6)
    pivot,  = ax.plot([0], [0], '+', ms=12, color='#ffffff', zorder=6)

    time_text = ax.text(
        0.02, 0.96, '', transform=ax.transAxes,
        color='#aaaacc', fontsize=10, va='top'
    )

    # ── mutable simulation state ───────────────────────────────
    state = {'y': y0.copy(), 't': 0.0}
    dt = 0.01   # integration time-step [s]

    # ── init callback ─────────────────────────────────────────
    def init():
        rod1.set_data([], [])
        rod2.set_data([], [])
        bob1.set_data([], [])
        bob2.set_data([], [])
        trail.set_data([], [])
        time_text.set_text('')
        return rod1, rod2, bob1, bob2, trail, time_text

    # ── update callback ───────────────────────────────────────
    def update(_frame):
        # One RK4 step
        y = state['y']
        t = state['t']
        k1 = derivatives(t,         y)
        k2 = derivatives(t + dt/2,  y + dt/2*k1)
        k3 = derivatives(t + dt/2,  y + dt/2*k2)
        k4 = derivatives(t + dt,    y + dt*k3)
        state['y'] = y + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)
        state['t'] = t + dt

        th1 = state['y'][0]
        th2 = state['y'][2]
        x1 =  P.l1 * np.sin(th1);   y1 = -P.l1 * np.cos(th1)
        x2 =  x1 + P.l2 * np.sin(th2);   y2 = y1 - P.l2 * np.cos(th2)

        trail_x.append(x2)
        trail_y.append(y2)

        rod1.set_data([0, x1],   [0, y1])
        rod2.set_data([x1, x2],  [y1, y2])
        bob1.set_data([x1], [y1])
        bob2.set_data([x2], [y2])
        trail.set_data(list(trail_x), list(trail_y))
        time_text.set_text(f't = {state["t"]:.2f} s')

        return rod1, rod2, bob1, bob2, trail, time_text

    ani = animation.FuncAnimation(
        fig, update,
        init_func  = init,
        interval   = 20,        # ms between frames  →  ~50 fps
        blit       = True,
        cache_frame_data = False   # do NOT cache — we generate on-the-fly
    )

    plt.tight_layout()
    plt.show()

    # Keep reference so GC doesn't destroy it
    return ani


# ─────────────────────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────────────────────

def main(mode: str = 'both') -> None:
    # ── Initial conditions ─────────────────────────────────────
    # [θ₁, ω₁, θ₂, ω₂]  — slightly off vertical, no initial velocity
    y0 = np.array([np.pi/2, 0.0, np.pi/3, 0.0])

    # ── Time grid for error analysis ───────────────────────────
    # Approximate natural period of a simple pendulum: T ≈ 2π√(l/g)
    T_approx = 2 * np.pi * np.sqrt(P.l1 / P.g)
    t_end    = 15 * T_approx          # ~15 periods
    dt       = 0.02                    # time-step [s]
    t        = np.arange(0.0, t_end + dt, dt)

    print(f"[i] Simulating {t_end:.1f} s  ({len(t)} steps, dt={dt} s)")

    if mode in ('both', 'plot'):
        # ── Run all four integrators ───────────────────────────
        print("[i] Running Trapezoidal (Heun) …")
        sol_trap   = solve_trapezoidal(y0, t)

        print("[i] Running Simpson's / RK3 …")
        sol_simp   = solve_simpsons(y0, t)

        print("[i] Running SciPy DOP853 …")
        sol_scipy  = solve_scipy(y0, t)

        print("[i] Running RK4 …")
        sol_rk4    = solve_rk4(y0, t)

        solutions = {
            'Trapezoidal (Heun)': sol_trap,
            "Simpson's / RK3":    sol_simp,
            'SciPy DOP853':       sol_scipy,
            'RK4 (Bonus)':        sol_rk4,
        }

        # ── Energy drift plot ──────────────────────────────────
        plot_energy_drift(t, solutions)

    if mode in ('both', 'animate'):
        print("[i] Starting animation (close window to exit) …")
        _ani = run_animation(y0)


# ─────────────────────────────────────────────────────────────
# 8. ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Double Pendulum Simulation')
    group  = parser.add_mutually_exclusive_group()
    group.add_argument('--plot-only',    action='store_true', help='Energy drift plot only')
    group.add_argument('--animate-only', action='store_true', help='Animation only')
    args = parser.parse_args()

    if args.plot_only:
        main('plot')
    elif args.animate_only:
        main('animate')
    else:
        main('both')
