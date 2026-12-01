# RobotArmRL — Teaching a 2-Joint Robot Arm to Reach a Moving Target

This project started as a course group project in reinforcement learning. A 2-joint robot arm in a custom 2D simulation learns to move its fingertip onto a moving goal using **DDPG** (Deep Deterministic Policy Gradient). On top of the baseline, the group added a **curiosity-driven exploration** module (an Intrinsic Curiosity Module, ICM). I separately studied how DDPG hyperparameters affect performance and published the results as a sole-author paper.

## Publication

**Yile Ma.** "Optimizing Robotic Arm Control Using Deep Deterministic Policy Gradient: An Exploration of Hyperparameter Tuning." *ITM Web of Conferences*, vol. 73, 01005 (IWADI 2024), 2025. [Paper](https://www.itm-conferences.org/articles/itmconf/abs/2025/04/itmconf_iwadi2024_01005/itmconf_iwadi2024_01005.html) · DOI: [10.1051/itmconf/20257301005](https://doi.org/10.1051/itmconf/20257301005)

Key result: varying learning rate, batch size, and replay memory size, the best setting (learning rate 0.001, batch size 50, memory 30,000) reached a **76% success rate** with an average of **0.07 s per goal**.

```bibtex
@article{ma2025ddpg,
  author  = {Ma, Yile},
  title   = {Optimizing Robotic Arm Control Using Deep Deterministic Policy Gradient: An Exploration of Hyperparameter Tuning},
  journal = {ITM Web of Conferences},
  volume  = {73},
  pages   = {01005},
  year    = {2025},
  doi     = {10.1051/itmconf/20257301005}
}
```

<!-- Demo: add a GIF of the arm reaching the goal here -->

## What We Built

- **Environment** (`final/env.py`): a 2-joint arm rendered with pyglet. The state includes joint positions and the fingertip-to-goal distance. The reward is the negative distance to the goal (a dense reward instead of a sparse hit/miss signal), and an episode ends once the fingertip stays on the goal for 50 steps.
- **DDPG agent** (`final/rl.py`): actor-critic networks in TensorFlow with target networks (soft update, τ = 0.01), a replay buffer of 30,000 transitions, batch size 75, and γ = 0.9.
- **Curiosity module (our extension)**: a forward model predicts the next state from the current state and action. Its prediction error is added to the reward as an intrinsic bonus (scaled by 0.01), which pushes the agent to explore states it cannot yet predict.
- **Evaluation** (`final/test_performance_other.py`): runs 100 test episodes with random goals and reports the success rate and average time to reach the goal.

## Repository Layout

| Path | Contents |
|---|---|
| `train-robot-arm-from-scratch-master/` | Our modified version (curiosity module + evaluation), trained checkpoints |
| `train-robot-arm-from-scratch-master_origin/` | Original baseline code, kept for comparison |
| `part1/` to `part5/`, `final/` | Step-by-step build-up from a basic environment to the final moving-goal task |
| `Introduction.pptx`, `Final Presentation G3.pptx` | Project slides |

## Run Locally

```bash
pip install "tensorflow<2" numpy pyglet matplotlib    # TF1-style API (tf.variable_scope); needs an older Python, e.g. 3.7
cd train-robot-arm-from-scratch-master
python -m final.main     # set ON_TRAIN = False in final/main.py to load the checkpoint and watch the trained arm
```

## Acknowledgements

The baseline environment and DDPG implementation come from MorvanZhou's tutorial *[Train a robot arm from scratch](https://mofanpy.com/tutorials/machine-learning/ML-practice/RL-build-arm-from-scratch1/)*. Our group added the curiosity-driven exploration module, reward and termination changes, and the evaluation script.
