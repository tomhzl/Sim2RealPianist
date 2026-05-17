#!/bin/bash

# 确保在脚本所在目录执行
cd "$(dirname "$0")"

WANDB_DIR=/tmp/robopianist/ MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 python train.py \
    --root_dir ./results/ \
    --warmstart_steps 0 \
    --max_steps 5000000 \
    --eval_interval 100000 \
    --save_interval 100000 \
    --discount 0.8 \
    --agent_config.critic_dropout_rate 0.01 \
    --agent_config.critic_layer_norm \
    --agent_config.hidden_dims 256 256 256 \
    --trim_silence \
    --gravity_compensation \
    --reduced_action_space \
    --control_timestep 0.05 \
    --n_steps_lookahead 10 \
    --environment_name "RoboPianist-debug-SimpleTwinkleTwinkle-v0" \
    --stretch_factor 1.5 \
    --action_reward_observation \
    --primitive_fingertip_collisions \
    --eval_episodes 1 \
    --camera_id "piano/back" \
    --tqdm_bar \
    --project "robopianist-rl-cuda" \
    --entity "thucsthzl" \
    --mode "online" \
    --disable_forearm_reward \
    --epsilon_greedy 0.01 \
    --domain_randomization \
    --domain_randomization_range 0.2 \
    # --disable_fingering_reward \
    # --checkpoint_path ./results/1e-5_power/checkpoint_1000000 \


    # CMajorScaleTwoHands