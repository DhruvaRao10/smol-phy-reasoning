"""
Projectile Motion Synthetic Data Template
==========================================
Four-stage pipeline:
    sample_projectile_params()
        -> validate_projectile_params()
        -> solve_projectile_motion()
        -> render_projectile_diagram()  (Layer 3a)
        -> build_projectile_template()  (Layer 3b)
        -> generate_dataset_row()

No-drag, 2-D projectile motion only. Drag is a separate scenario family.
Output contract matches blip2_qwen3.py: keys "image" and "text_input".
"""

import math
import tempfile
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# constants and enables non-uniform sampling ig
# https://numpy.org/doc/stable/reference/random/generated/numpy.random.choice.html

TEACHING_ANGLES = [15, 30, 37, 45, 53, 60, 75]
ANGLE_WEIGHTS = [0.08, 0.18, 0.12, 0.22, 0.12, 0.18, 0.10]

QUESTION_TYPES = [
    "time_of_flight",
    "range",
    "max_height",
    "position_at_t",
    "velocity_at_t",
]

ANSWER_UNITS = {
    "time_of_flight": "s",
    "range": "m",
    "max_height": "m",
    "position_at_t": "m",
    "velocity_at_t": "m/s",
}

G_EARTH = 9.8
TRAJECTORY_POINTS = 200


# Layer 1 Sampler
def sample_projectile_params() -> dict:
    """
    Draw a random set of projectile-motion parameters.

    Returns
    -------
    dict with keys:
        launch_angle_deg, initial_speed_mps, launch_height_m,
        gravity_mps2, target_question_type,
        include_diagram_labels, show_grid, frame_origin_mode
        sample_t (only present when question type needs a specific time)
    """
    angle = int(np.random.choice(TEACHING_ANGLES, p=ANGLE_WEIGHTS))
    speed = float(np.random.uniform(5.0, 50.0))
    height = float(np.random.uniform(0.0, 20.0))
    q_type = str(np.random.choice(QUESTION_TYPES))

    # am i missing any params here
    # could potentially combine this with gravitation gotta add a few more planets g forces

    params = {
        "launch_angle_deg": angle,
        "initial_speed_mps": round(speed, 2),
        "launch_height_m": round(height, 2),
        "gravity_mps2": G_EARTH,
        "target_question_type": q_type,
        "include_diagram_labels": True,
        "show_grid": bool(np.random.choice([True, False])),
        "frame_origin_mode": str(np.random.choice(["launch_point", "ground_level"])),
    }

    # For position_at_t and velocity_at_t we need a specific sample time
    # defer its exact value until after solving

    if q_type in ("position_at_t", "velocity_at_t"):
        params["sample_t_fraction"] = float(np.random.uniform(0.2, 0.8))

    return params


# Layer 1b — Validator


def _quick_flight_time(params: dict) -> float:
    """closed form time of flight used as ground truth validator"""

    """Note of mental model"""

    """ assumption here is regardless of height of initial starting point of projectile 
     the first part of the projectile is till velocity hits zero and hence the discriminant applying the simple  s = ut+1/2at^2
     the second part is basically u/a (where a in this case gravity)  hence simply adding u/g returns the total time of flight """

    theta = math.radians(params["launch_angle_deg"])
    v0 = params["initial_speed_mps"]
    h0 = params["launch_height_m"]
    g = params["gravity_mps2"]
    vy0 = v0 * math.sin(theta)
    discriminant = vy0**2 + 2 * g * h0
    if discriminant < 0:
        return 0.0
    return (vy0 + math.sqrt(discriminant)) / g


def validate_projectile_params(params: dict) -> bool:
    """
    trying to reject degenerate values that occur during sampling 
    
    Rejection criteria

    - time_of_flight < 0.5 s 
    - range_m < 2.0 m        
    - max_height < 0.5 m     
    - angle >= 80° and question_type == "range" 
    
    """
    
    
    theta = math.radians(params["launch_angle_deg"])
    v0 = params["initial_speed_mps"]
    h0 = params["launch_height_m"]
    g = params["gravity_mps2"]

    vx = v0 * math.cos(theta)
    vy0 = v0 * math.sin(theta)

    t_flight = _quick_flight_time(params)
    if t_flight < 0.5:
        return False

    range_m = vx * t_flight
    if range_m < 2.0:
        return False

    max_height = h0 + (vy0**2) / (2 * g)
    if max_height < 0.5:
        return False

    if params["launch_angle_deg"] >= 80 and params["target_question_type"] == "range":
        return False

    return True


# Layer 2 — Closed-form Solver


def solve_projectile_motion(params: dict) -> dict:
    """
    Solve 2-D projectile motion analytically (no drag).

    Parameters
    ----------
    params : dict from sample_projectile_params() that passed validation

    Returns
    -------
    dict with keys:
        params, t_flight, range_m, max_height_m, t_apex,
        vx, vy_at_launch, vy_at_impact,
        trajectory: {t, x, y},
        answer, answer_units, sample_t (if applicable)
    """
    theta = math.radians(params["launch_angle_deg"])
    v0 = params["initial_speed_mps"]
    h0 = params["launch_height_m"]
    g = params["gravity_mps2"]
    q_type = params["target_question_type"]

    vx = v0 * math.cos(theta)
    vy0 = v0 * math.sin(theta)

    # Time of flight: solve 0 = h0 + vy0*t - 0.5*g*t²
    discriminant = vy0**2 + 2 * g * h0
    t_flight = (vy0 + math.sqrt(discriminant)) / g

    range_m = vx * t_flight
    t_apex = vy0 / g
    max_height_m = h0 + (vy0**2) / (2 * g)
    vy_at_impact = vy0 - g * t_flight

    # Trajectory arrays
    t_arr = np.linspace(0, t_flight, TRAJECTORY_POINTS)
    x_arr = vx * t_arr
    y_arr = h0 + vy0 * t_arr - 0.5 * g * t_arr**2

    # Scalar answer for the requested question type
    sample_t = None
    if q_type in ("position_at_t", "velocity_at_t"):
        fraction = params.get("sample_t_fraction", 0.5)
        sample_t = round(fraction * t_flight, 3)

    answer, answer_units = _compute_answer(
        q_type, vx, vy0, g, t_flight, range_m, max_height_m, h0, sample_t
    )

    solution = {
        "params": params,
        "t_flight": round(t_flight, 4),
        "range_m": round(range_m, 4),
        "max_height_m": round(max_height_m, 4),
        "t_apex": round(t_apex, 4),
        "vx": round(vx, 4),
        "vy_at_launch": round(vy0, 4),
        "vy_at_impact": round(vy_at_impact, 4),
        "trajectory": {
            "t": t_arr.tolist(),
            "x": x_arr.tolist(),
            "y": y_arr.tolist(),
        },
        "answer": answer,
        "answer_units": answer_units,
    }
    if sample_t is not None:
        solution["sample_t"] = sample_t

    return solution


def _compute_answer(q_type, vx, vy0, g, t_flight, range_m, max_height_m, h0, sample_t):
    if q_type == "time_of_flight":
        return round(t_flight, 4), "s"

    if q_type == "range":
        return round(range_m, 4), "m"

    if q_type == "max_height":
        return round(max_height_m, 4), "m"

    if q_type == "position_at_t":
        x_t = round(vx * sample_t, 4)
        y_t = round(h0 + vy0 * sample_t - 0.5 * g * sample_t**2, 4)
        return (x_t, y_t), "m"

    if q_type == "velocity_at_t":
        vy_t = vy0 - g * sample_t
        speed = round(math.sqrt(vx**2 + vy_t**2), 4)
        return speed, "m/s"

    raise ValueError(f"Unknown question type: {q_type}")


# ---------------------------------------------------------------------------
# Layer 3a — Diagram Renderer
# ---------------------------------------------------------------------------


def render_projectile_diagram(solution: dict, display_opts: dict = None) -> dict:
    """
    Render the projectile trajectory to a PNG and return the file path.

    Parameters
    ----------
    solution : dict from solve_projectile_motion()
    display_opts : optional overrides for rendering behaviour

    Returns
    -------
    {"image_path": str, "render_metadata": dict}
    """
    opts = display_opts or {}
    params = solution["params"]
    show_labels = opts.get(
        "include_diagram_labels", params.get("include_diagram_labels", True)
    )
    show_grid = opts.get("show_grid", params.get("show_grid", True))

    traj = solution["trajectory"]
    x_arr = traj["x"]
    y_arr = traj["y"]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x_arr, y_arr, color="#2563EB", linewidth=2, label="Trajectory")

    # Launch point
    ax.plot(0, params["launch_height_m"], "go", markersize=7, label="Launch")

    # Apex
    apex_x = solution["vx"] * solution["t_apex"]
    apex_y = solution["max_height_m"]
    ax.plot(apex_x, apex_y, "r^", markersize=7, label="Apex")

    # Landing point
    ax.plot(solution["range_m"], 0, "bs", markersize=7, label="Landing")

    # Launch velocity arrow
    if show_labels:
        arrow_scale = solution["range_m"] * 0.12
        theta = math.radians(params["launch_angle_deg"])
        ax.annotate(
            "",
            xy=(
                arrow_scale * math.cos(theta),
                params["launch_height_m"] + arrow_scale * math.sin(theta),
            ),
            xytext=(0, params["launch_height_m"]),
            arrowprops=dict(arrowstyle="->", color="green", lw=1.8),
        )
        ax.text(
            apex_x,
            apex_y + 0.5,
            f"h_max={solution['max_height_m']:.2f} m",
            ha="center",
            fontsize=8,
            color="red",
        )
        ax.text(
            solution["range_m"] / 2,
            -0.8,
            f"R={solution['range_m']:.2f} m",
            ha="center",
            fontsize=8,
            color="#1D4ED8",
        )
        ax.set_xlabel("Horizontal distance (m)")
        ax.set_ylabel("Height (m)")

    ax.set_title(
        f"Projectile: v₀={params['initial_speed_mps']} m/s, "
        f"θ={params['launch_angle_deg']}°, h₀={params['launch_height_m']} m"
    )
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    if show_grid:
        ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_ylim(bottom=-1.2)

    # Save to a unique temp file
    fd, image_path = tempfile.mkstemp(suffix=".png", prefix="projectile_")
    import os

    os.close(fd)
    fig.savefig(image_path, dpi=120, bbox_inches="tight")
    plt.close(fig)

    render_metadata = {
        "show_labels": show_labels,
        "show_grid": show_grid,
        "frame_origin_mode": params.get("frame_origin_mode", "launch_point"),
        "apex_marked": True,
        "landing_marked": True,
        "launch_arrow": show_labels,
    }

    return {"image_path": image_path, "render_metadata": render_metadata}


# ---------------------------------------------------------------------------
# Layer 3b — Reasoning Template Builder
# ---------------------------------------------------------------------------


def build_projectile_template(solution: dict) -> dict:
    """
    Produce problem statement, step-by-step reasoning, and final answer text.

    Returns
    -------
    {"problem": str, "reasoning": str, "final_answer": str}
    """
    p = solution["params"]
    q = p["target_question_type"]

    angle = p["launch_angle_deg"]
    v0 = p["initial_speed_mps"]
    h0 = p["launch_height_m"]
    g = p["gravity_mps2"]
    vx = solution["vx"]
    vy0 = solution["vy_at_launch"]
    t_flight = solution["t_flight"]
    range_m = solution["range_m"]
    max_h = solution["max_height_m"]
    t_apex = solution["t_apex"]

    # ---- Problem statement ----
    height_clause = f" from a height of {h0} m" if h0 > 0 else " from ground level"
    problem_map = {
        "time_of_flight": (
            f"A projectile is launched at {angle}° above the horizontal with an initial speed "
            f"of {v0} m/s{height_clause}. How long does it take to reach the ground?"
        ),
        "range": (
            f"A projectile is launched at {angle}° above the horizontal with an initial speed "
            f"of {v0} m/s{height_clause}. Find the horizontal range."
        ),
        "max_height": (
            f"A projectile is launched at {angle}° above the horizontal with an initial speed "
            f"of {v0} m/s{height_clause}. What is the maximum height reached?"
        ),
        "position_at_t": (
            f"A projectile is launched at {angle}° above the horizontal with an initial speed "
            f"of {v0} m/s{height_clause}. Find its position at t = {solution.get('sample_t')} s."
        ),
        "velocity_at_t": (
            f"A projectile is launched at {angle}° above the horizontal with an initial speed "
            f"of {v0} m/s{height_clause}. Find the speed of the projectile at t = {solution.get('sample_t')} s."
        ),
    }
    problem = problem_map[q]

    # ---- Reasoning steps ----
    component_step = (
        f"Step 1 — Resolve initial velocity into components:\n"
        f"  vₓ = v₀ cos θ = {v0} × cos({angle}°) = {vx:.4f} m/s\n"
        f"  v_y0 = v₀ sin θ = {v0} × sin({angle}°) = {vy0:.4f} m/s"
    )

    if q == "time_of_flight":
        reasoning = _reasoning_tof(component_step, h0, g, vy0, t_flight)
    elif q == "range":
        reasoning = _reasoning_range(component_step, h0, g, vy0, t_flight, vx, range_m)
    elif q == "max_height":
        reasoning = _reasoning_max_height(component_step, vy0, g, h0, t_apex, max_h)
    elif q == "position_at_t":
        reasoning = _reasoning_position(
            component_step, vx, vy0, g, h0, solution.get("sample_t"), solution["answer"]
        )
    elif q == "velocity_at_t":
        reasoning = _reasoning_velocity(
            component_step, vx, vy0, g, solution.get("sample_t"), solution["answer"]
        )
    else:
        raise ValueError(f"Unknown question type: {q}")

    # ---- Final answer ----
    ans = solution["answer"]
    units = solution["answer_units"]
    if q == "position_at_t":
        final_answer = f"x = {ans[0]} m, y = {ans[1]} m"
    else:
        final_answer = f"{ans} {units}"

    return {"problem": problem, "reasoning": reasoning, "final_answer": final_answer}


def _reasoning_tof(step1, h0, g, vy0, t_flight):
    return (
        f"{step1}\n\n"
        f"Step 2 — Set up the vertical kinematic equation:\n"
        f"  y(t) = h₀ + v_y0·t − ½g·t²\n"
        f"  At landing y = 0: 0 = {h0} + {vy0:.4f}·t − ½·{g}·t²\n\n"
        f"Step 3 — Solve the quadratic (taking the positive root):\n"
        f"  t = (v_y0 + √(v_y0² + 2g·h₀)) / g\n"
        f"  t = ({vy0:.4f} + √({vy0:.4f}² + 2·{g}·{h0})) / {g}\n"
        f"  t = {t_flight} s"
    )


def _reasoning_range(step1, h0, g, vy0, t_flight, vx, range_m):
    return (
        f"{step1}\n\n"
        f"Step 2 — Find time of flight:\n"
        f"  t = (v_y0 + √(v_y0² + 2g·h₀)) / g = {t_flight} s\n\n"
        f"Step 3 — Compute horizontal range:\n"
        f"  R = vₓ · t = {vx:.4f} × {t_flight} = {range_m} m"
    )


def _reasoning_max_height(step1, vy0, g, h0, t_apex, max_h):
    return (
        f"{step1}\n\n"
        f"Step 2 — Find time to apex (v_y = 0):\n"
        f"  t_apex = v_y0 / g = {vy0:.4f} / {g} = {t_apex} s\n\n"
        f"Step 3 — Compute height at apex:\n"
        f"  h_max = h₀ + v_y0² / (2g)\n"
        f"  h_max = {h0} + {vy0:.4f}² / (2·{g})\n"
        f"  h_max = {max_h} m"
    )


def _reasoning_position(step1, vx, vy0, g, h0, t, answer):
    x_t, y_t = answer
    return (
        f"{step1}\n\n"
        f"Step 2 — Apply parametric equations at t = {t} s:\n"
        f"  x(t) = vₓ · t = {vx:.4f} × {t} = {x_t} m\n"
        f"  y(t) = h₀ + v_y0·t − ½g·t²\n"
        f"       = {h0} + {vy0:.4f}·{t} − ½·{g}·{t}²\n"
        f"       = {y_t} m"
    )


def _reasoning_velocity(step1, vx, vy0, g, t, speed):
    vy_t = round(vy0 - g * t, 4)
    return (
        f"{step1}\n\n"
        f"Step 2 — Find velocity components at t = {t} s:\n"
        f"  vₓ = {vx:.4f} m/s  (constant — no drag)\n"
        f"  v_y(t) = v_y0 − g·t = {vy0:.4f} − {g}·{t} = {vy_t} m/s\n\n"
        f"Step 3 — Compute resultant speed:\n"
        f"  |v| = √(vₓ² + v_y²) = √({vx:.4f}² + {vy_t}²) = {speed} m/s"
    )



# ---------------------------------------------------------------------------
# Layer 4 — Dataset Row Assembler
# 


def generate_dataset_row(max_attempts: int = 100) -> dict:
    """
    Run the full pipeline with rejection sampling.

    Returns
    -------
    dict compatible with blip2_qwen3.py forward():
        "image"        — path to rendered PNG
        "text_input"   — problem statement string
        "reasoning"    — step-by-step reasoning string
        "final_answer" — answer string with units
        "ground_truth" — full solution dict
        "render_metadata" — dict describing what was shown in the diagram
    """
    for attempt in range(max_attempts):
        params = sample_projectile_params()
        if not validate_projectile_params(params):
            continue

        solution = solve_projectile_motion(params)
        render_result = render_projectile_diagram(solution)
        text_fields = build_projectile_template(solution)

        return {
            "image": render_result["image_path"],
            "text_input": text_fields["problem"],
            "reasoning": text_fields["reasoning"],
            "final_answer": text_fields["final_answer"],
            "ground_truth": solution,
            "render_metadata": render_result["render_metadata"],
        }

    raise RuntimeError(
        f"Could not generate a valid projectile scenario after {max_attempts} attempts. "
        "Check parameter ranges and validator thresholds."
    )


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import json
    import os
    import shutil

    parser = argparse.ArgumentParser(description="Projectile motion dataset generator")
    parser.add_argument(
        "--generate", type=int, default=None, metavar="N",
        help="Generate N rows and save JSONL + images to --out-dir",
    )
    parser.add_argument(
        "--out-dir", type=str, default="data-pipeline/projectile_dataset",
        help="Output directory (default: data-pipeline/projectile_dataset)",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------ #
    # Dataset generation mode                                             #
    # ------------------------------------------------------------------ #
    if args.generate is not None:
        out_dir = args.out_dir
        img_dir = os.path.join(out_dir, "images")
        os.makedirs(img_dir, exist_ok=True)
        jsonl_path = os.path.join(out_dir, "projectile_dataset.jsonl")

        print(f"Generating {args.generate} rows -> {jsonl_path}\n")
        log_every = max(1, args.generate // 10)
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for i in range(args.generate):
                row = generate_dataset_row()

                # Move temp PNG into the dataset images folder
                dst = os.path.join(img_dir, f"projectile_{i:05d}.png")
                shutil.move(row["image"], dst)
                row["image"] = dst

                # Drop numpy trajectory arrays before serialising
                row.pop("ground_truth")

                f.write(json.dumps(row) + "\n")

                if (i + 1) % log_every == 0:
                    print(f"  {i + 1}/{args.generate} rows written...")

        print(f"\nDone. JSONL -> {jsonl_path}  |  Images -> {img_dir}")

    # ------------------------------------------------------------------ #
    # Smoke-test mode (default, no flags)                                 #
    # ------------------------------------------------------------------ #
    else:
        print("Generating 10 dataset rows...\n")
        for i in range(10):
            row = generate_dataset_row()
            gt = row["ground_truth"]
            p = gt["params"]
            print(
                f"[{i+1:02d}] angle={p['launch_angle_deg']}deg "
                f"v0={p['initial_speed_mps']} m/s "
                f"h0={p['launch_height_m']} m | "
                f"q={p['target_question_type']!s:<20} "
                f"ans={row['final_answer']}"
            )
            assert "image" in row and "text_input" in row, "Missing blip2 contract keys"
            assert os.path.exists(row["image"]), "Image file not written"

        print("\nAll 10 rows generated successfully.")

        # Known-value sanity check: 45deg, 20 m/s, h0=0 -> range ~40.82 m
        fixed_params = {
            "launch_angle_deg": 45,
            "initial_speed_mps": 20.0,
            "launch_height_m": 0.0,
            "gravity_mps2": 9.8,
            "target_question_type": "range",
            "include_diagram_labels": True,
            "show_grid": True,
            "frame_origin_mode": "launch_point",
        }
        sol = solve_projectile_motion(fixed_params)
        expected_range = 20**2 * math.sin(math.radians(90)) / 9.8
        assert (
            abs(sol["range_m"] - expected_range) < 0.01
        ), f"Range mismatch: got {sol['range_m']}, expected ~{expected_range:.2f}"
        print(
            f"\nSanity check passed: 45deg/20 m/s/h0=0 -> range={sol['range_m']} m "
            f"(expected ~{expected_range:.2f} m)"
        )
