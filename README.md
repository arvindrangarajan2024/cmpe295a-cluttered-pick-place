# CMPE-295A: Voice-Commanded Mobile Pick-and-Place in Cluttered Kitchens (MuJoCo)

MuJoCo + MuJoCo Studio simulation, paired clutter-level benchmark, RGB-D/segmentation dataset generator, spoken-command parser, and evaluation suite for:

> **Reassessing Errors in Voice-Commanded Robotic Pick-and-Place in Cluttered Environments**  
> SP27 CMPE-295A Sec 33 — Arvind Rangarajan, Adam Sabry, Sheetal Sattiraju, Talina Shrotriya

![Standalone Studio Preview](docs/preview_studio.png)

## Highlights

- **Full Modern Kitchen Environment**: Island with sage cabinets & brass hardware, rear cabinets, subway-tile backsplash, stainless French-door refrigerator, oven & 4-burner stove, chimney range hood, sink & gooseneck faucet, espresso machine, daylight window, framed art, and pendant lights.
- **Mobile Manipulator with Zero-Gap Telescoping Torso**: Holonomic floor-driving base (`j_base_x`, `j_base_y`, `j_base_yaw`), telescoping stainless steel torso lift (`j_torso_z`), reinforced 5-DOF articulated arm with closed-form elbow-up top-down IK, and coupled symmetric parallel-jaw gripper with wrist camera (`wrist_cam`).
- **Whole-Kitchen Access**: Automatically drives around the kitchen island, raises/lowers its torso between the island (`0.78 m`) and rear counter (`0.90 m`), and picks/delivers any item across the entire kitchen (`red_mug`, paired distractors, `milk_carton`, `espresso_cup`, `cooking_pot`, `pepper_shaker`, `electric_kettle`, `dish_soap`, `yellow_sponge`, and `spice_jar_*`).
- **Collision-Free Placement**: Checks live obstacle footprints before every drop so it never places one item on top of another unless explicitly requested (e.g., `"put the red mug on top of the yellow can"`).
- **Strict Spoken-Command Parser**: Enforces exact color and noun matching, rejects wrong-color and out-of-list queries with low confidence and helpful alternatives, and flags ambiguous requests (e.g., `"mug"`, `"spice jar"`).
- **Paired Clutter Levels (`L0`–`L3`)**: Target, destination, pose, lighting, and surface remain identical across clutter levels for paired comparisons and 95% Wilson CIs.

| Full Kitchen | Robust Arm (Max Lift) |
| :---: | :---: |
| ![Kitchen](docs/preview_kitchen.png) | ![Arm Close-Up](docs/preview_arm.png) |

## Repository Structure

| File | Team Role | Purpose |
| :--- | :--- | :--- |
| `scene_builder.py` | Arvind Rangarajan | Procedural `MjSpec` kitchen, mobile robot, paired `L0`–`L3` scenes, obstacle-avoiding aisle path planner, and cameras (`rgbd_cam`, `wrist_cam`). |
| `commands.py` | Arvind / Adam | Spoken-command templates, Whisper-style ASR noise injection, and strict color/noun parser with ambiguity & unknown-object rejection. |
| `generate_dataset.py` | Arvind / Talina | Exports lossless RGB PNGs, metric depth (`.npy`), body-ID instance masks (`.npy`), exact `target_occlusion_ratio`, camera `K`/`T_world_cam`, and `annotations.jsonl`. |
| `metrics.py` | All | Success rate with Wilson 95% CIs, paired Δ CI, wrong-object grasp rate, failure-detection recall & FPR, clarifications, mask IoU, and WER. |
| `run_benchmark.py` | All | Paired batch evaluation comparing `open_loop` vs. `verified` modes across `L0`–`L3`. |
| `sim_plugin.py` | Sheetal / Talina | Live pick-and-place controller, mobile navigation, collision-free drop-spot finder, and verifier loop with fault injection. |
| `viewer_plugin.py` | All | Dear ImGui control panel inside MuJoCo Studio. |
| `run_standalone.sh` | All | One-command launcher for standalone WebViewer in Google Chrome. |
| `scene.xml` | All | Baked default `L2` full-kitchen scene with mobile robot and graspable items. |

## Quick Start

### 1. Install Dependencies (Python 3.11+ recommended)

```bash
python3 -m venv ~/.venvs/mujoco-studio
~/.venvs/mujoco-studio/bin/pip install -r requirements.txt
```

### 2. Run Standalone in Browser (Google Chrome)

```bash
./run_standalone.sh
```

*(Note: Safari can render blank due to WebGL2/WASM + `COOP`/`COEP` handling; `run_standalone.sh` opens Google Chrome automatically.)*

### 3. Generate a Paired Synthetic RGB-D Dataset

```bash
~/.venvs/mujoco-studio/bin/python generate_dataset.py \
  --out dataset_sample --episodes 5 --levels L0 L1 L2 L3 --width 640 --height 480
```

*(On Linux/HPC GPUs, prefix with `MUJOCO_GL=egl` for full depth precision.)*

### 4. Run the Paired Evaluation Benchmark

```bash
~/.venvs/mujoco-studio/bin/python run_benchmark.py \
  --episodes 20 --out results_paired.json
```
