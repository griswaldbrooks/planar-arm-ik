# planar-arm-ik

A small, focused robotics library for a 3-DOF planar arm, built to exercise the
full modern Python robotics stack:

- **URDF** — the robot is described in [`urdf/planar_arm.urdf`](urdf/planar_arm.urdf)
  and parsed by a minimal chain-walking parser ([`arm_kinematics.urdf`](src/arm_kinematics/urdf.py)).
- **NumPy** — analytic forward kinematics and the position Jacobian
  ([`arm_kinematics.kinematics_np`](src/arm_kinematics/kinematics_np.py)).
- **PyTorch** — *differentiable* forward kinematics
  ([`arm_kinematics.kinematics_torch`](src/arm_kinematics/kinematics_torch.py)),
  verified against the NumPy implementation and against autograd.
- **ROS 2 (Jazzy)** — an `rclpy` node publishing `sensor_msgs/JointState`
  ([`arm_kinematics.ros.joint_state_node`](src/arm_kinematics/ros/joint_state_node.py)),
  plus an IK solver node that turns `geometry_msgs/PoseStamped` targets into
  joint solutions ([`arm_kinematics.ros.ik_node`](src/arm_kinematics/ros/ik_node.py)).
- **Inverse kinematics** — gradient-descent IK with random restarts, batched
  through the differentiable PyTorch forward kinematics
  ([`arm_kinematics.ik`](src/arm_kinematics/ik.py)).
- **[pixi](https://pixi.sh)** — one command gets you Python, PyTorch, *and a full
  ROS 2 Jazzy runtime* (via [RoboStack](https://robostack.github.io/)) with no
  system ROS install.

## Conventions

All joints are revolute about **z**; link *i* extends along its local **x** axis.
The end-effector pose is `(x, y, θ)` in the base frame, where `θ` is the sum of
the joint angles.

```
        l2      l3
      ●────●━━━━▶ (x, y, θ)
 l1  /q2   q3
    ●
    |q1
   ─┴─ base
```

## Quick start

```bash
# Install pixi (once): https://pixi.sh/latest/#installation
pixi install        # solves Python + NumPy + PyTorch + ROS 2 Jazzy
pixi run test       # run the test suite
pixi run lint       # ruff
```

Run the joint-state publisher:

```bash
pixi run python -m arm_kinematics.ros.joint_state_node
# in another terminal:
pixi run ros2 topic echo /joint_states
```

Run the IK solver node:

```bash
pixi run python -m arm_kinematics.ros.ik_node
# in another terminal:
pixi run ros2 topic pub /target_pose geometry_msgs/msg/PoseStamped \
  "{pose: {position: {x: 0.5, y: 0.2}}}"
pixi run ros2 topic echo /ik_solution
```

## Layout

```
urdf/planar_arm.urdf          robot description (3R planar chain + fixed tool)
urdf/planar_arm_4dof.urdf     redundant 4R planar chain + fixed tool
src/arm_kinematics/
  urdf.py                     minimal URDF parser -> PlanarArm
  kinematics_np.py            analytic FK + Jacobian (NumPy)
  kinematics_torch.py         differentiable FK (PyTorch, batched)
  ik.py                       gradient-descent IK, batched over random restarts
  ros/joint_state_node.py     JointState publisher node (rclpy)
  ros/ik_node.py              IK solver node: PoseStamped -> JointState (rclpy)
tests/                        pytest suite (also runs in CI via setup-pixi)
docs/                         exercise docs — see below
```

## The code-review exercise

This repository doubles as a **code-review interview exercise**. Two pull
requests implement the *same feature* (a gradient-descent IK solver + ROS 2 IK
node): one is written well, one is written badly — but **both pass the full
test suite**. The exercise is to review the bad one.

- [`docs/EXERCISE.md`](docs/EXERCISE.md) — instructions for the reviewer.
- [`docs/MENTOR_GUIDE.md`](docs/MENTOR_GUIDE.md) — how to run the session.
- [`docs/REVIEW_GUIDE.md`](docs/REVIEW_GUIDE.md) — **the answer key. Don't open
  it until you've finished your review.**
