from pathlib import Path
from typing import Optional, Tuple
import tyro
from dataclasses import dataclass, asdict
import wandb
import time
import random
import numpy as np
from tqdm import tqdm

import sac
import specs
import replay

from robopianist import suite
import dm_env_wrappers as wrappers
import robopianist.wrappers as robopianist_wrappers
import socket
import pickle
from collections import deque

@dataclass(frozen=True)
class Args:
    root_dir: str = "/tmp/robopianist"
    seed: int = 42
    max_steps: int = 1_000_000
    warmstart_steps: int = 5_000
    log_interval: int = 1_000
    eval_interval: int = 10_000
    eval_episodes: int = 1
    batch_size: int = 256
    discount: float = 0.99
    tqdm_bar: bool = False
    replay_capacity: int = 1_000_000
    project: str = "robopianist"
    entity: str = ""
    name: str = ""
    tags: str = ""
    notes: str = ""
    mode: str = "disabled"
    environment_name: str = "RoboPianist-debug-TwinkleTwinkleRousseau-v0"
    n_steps_lookahead: int = 10
    trim_silence: bool = False
    gravity_compensation: bool = False
    reduced_action_space: bool = False
    control_timestep: float = 0.05
    stretch_factor: float = 1.0
    shift_factor: int = 0
    wrong_press_termination: bool = False
    disable_fingering_reward: bool = False
    disable_forearm_reward: bool = False
    disable_colorization: bool = False
    disable_hand_collisions: bool = False
    primitive_fingertip_collisions: bool = False
    frame_stack: int = 1
    clip: bool = True
    record_dir: Optional[Path] = None
    record_every: int = 1
    record_resolution: Tuple[int, int] = (480, 640)
    camera_id: Optional[str | int] = "piano/back"
    action_reward_observation: bool = False
    agent_config: sac.SACConfig = sac.SACConfig()
    save_interval: int = 10_000
    eval_only : bool = False
    checkpoint_path: Optional[Path] = None
    eval_episodes: int = 0
    epsilon_greedy: Optional[float] = 0.0
    connect: bool = False
    port: int = 5005
    domain_randomization: bool = False
    domain_randomization_range: float = 0.1
    observation_delay: bool = False


def prefix_dict(prefix: str, d: dict) -> dict:
    return {f"{prefix}/{k}": v for k, v in d.items()}


def get_env(args: Args, record_dir: Optional[Path] = None):
    env = suite.load(
        environment_name=args.environment_name,
        seed=args.seed,
        stretch=args.stretch_factor,
        shift=args.shift_factor,
        task_kwargs=dict(
            n_steps_lookahead=args.n_steps_lookahead,
            trim_silence=args.trim_silence,
            gravity_compensation=args.gravity_compensation,
            reduced_action_space=args.reduced_action_space,
            control_timestep=args.control_timestep,
            wrong_press_termination=args.wrong_press_termination,
            disable_fingering_reward=args.disable_fingering_reward,
            disable_forearm_reward=args.disable_forearm_reward,
            disable_colorization=args.disable_colorization,
            disable_hand_collisions=args.disable_hand_collisions,
            primitive_fingertip_collisions=args.primitive_fingertip_collisions,
            change_color_on_activation=True,
        ),
    )

    # --- 新增：备份原始关节限位 ---
    physics = env
    while hasattr(physics, 'environment'):
        physics = physics.environment
    
    # 将原始范围存入环境对象，方便随时调用
    env.original_jnt_ranges = physics.physics.model.ptr.jnt_range.copy()
    env.original_damping = physics.physics.model.dof_damping.copy()
    env.original_friction = physics.physics.model.geom_friction.copy()
    env.original_armature = physics.physics.model.dof_armature.copy()


    if record_dir is not None:
        env = robopianist_wrappers.PianoSoundVideoWrapper(
            environment=env,
            record_dir=record_dir,
            record_every=args.record_every,
            camera_id=args.camera_id,
            height=args.record_resolution[0],
            width=args.record_resolution[1],
        )
        env = wrappers.EpisodeStatisticsWrapper(
            environment=env, deque_size=args.record_every
        )
        env = robopianist_wrappers.MidiEvaluationWrapper(
            environment=env, deque_size=args.record_every
        )
    else:
        env = wrappers.EpisodeStatisticsWrapper(environment=env, deque_size=1)
    if args.action_reward_observation:
        env = wrappers.ObservationActionRewardWrapper(env)
    env = wrappers.ConcatObservationWrapper(env)
    if args.frame_stack > 1:
        env = wrappers.FrameStackingWrapper(
            env, num_frames=args.frame_stack, flatten=True
        )
    env = wrappers.CanonicalSpecWrapper(env, clip=args.clip)
    env = wrappers.SinglePrecisionWrapper(env)
    env = wrappers.DmControlWrapper(env)
    return env

def randomize_env(env, perturbation_ratio=0.1):
    """
    直接修改底层 MuJoCo 模型的物理参数
    """
    # 拿到底层的 mujoco model 和 data
    # 注意：由于使用了多个 Wrapper，需要递归找到最底层的 dm_control 环境
    physics = env
    while hasattr(physics, 'environment'):
        physics = physics.environment
    
    mj_model = physics.physics.model.ptr
    
    # 1. 随机化关节阻尼 (Damping)
    # mj_model.dof_damping 是一个 array，对应所有自由度
    num_dof = mj_model.nv
    damping_range = (1.0 - perturbation_ratio, 1.0 + perturbation_ratio) # 原始值的 0.9 到 2 倍
    mj_model.dof_damping[:] = env.original_damping * np.random.uniform(*damping_range, size=num_dof)
    
    # 2. 随机化关节摩擦力 (Armature)
    armature_range = (1.0 - perturbation_ratio, 1.0 + perturbation_ratio)
    mj_model.dof_armature[:] = env.original_armature * np.random.uniform(*armature_range, size=num_dof)
    
    # 3. 随机化摩擦系数 (Friction)
    # geom_friction 包含 [sliding, torsional, rolling]
    friction_range = (1.0 - perturbation_ratio, 1.0 + perturbation_ratio)
    mj_model.geom_friction[:] = env.original_friction * np.random.uniform(*friction_range, size=mj_model.geom_friction.shape)
    return 

def randomize_joint_limits(env, perturbation_ratio=0.1):
    physics = env
    while hasattr(physics, 'environment'):
        physics = physics.environment
    mj_model = physics.physics.model.ptr
    
    original_ranges = env.original_jnt_ranges
    
    # 定义你要筛选的前缀
    TARGET_PREFIXES = ("rh_shadow_hand/rh", "lh_shadow_hand/lh")
    FIXED_THRESHOLD = 0.001 
    
    # print("\n--- 正在随机化指定的灵巧手关节 ---")
    
    for i in range(mj_model.njnt):
        # 1. 获取并提取关节名称
        name_start = mj_model.name_jntadr[i]
        name = ""
        idx = name_start
        while idx < len(mj_model.names) and mj_model.names[idx] != 0:
            name += chr(mj_model.names[idx])
            idx += 1
            
        # 2. 筛选逻辑：只有以指定前缀开头的关节才会被处理
        if not name.startswith(TARGET_PREFIXES):
            continue
            
        # 基于备份的原始范围进行随机
        base_min, base_max = original_ranges[i]
        range_span = base_max - base_min
        
        if range_span < 0.001:
            continue
            
        # 生成基于基准的扰动
        offset_min = np.random.uniform(-range_span * perturbation_ratio, 0)
        offset_max = np.random.uniform(0, range_span * perturbation_ratio)
        
        mj_model.jnt_range[i][0] = base_min + offset_min
        mj_model.jnt_range[i][1] = base_max + offset_max
        
        # print(f"[{name}] | Range: {base_min:.2f}~{base_max:.2f} -> {mj_model.jnt_range[i][0]:.2f}~{mj_model.jnt_range[i][1]:.2f}")

    physics.physics.forward()

def print_observation_structure(env):
    # 递归寻找最底层的 dm_control 环境来查看原始字典键值
    inner_env = env
    while hasattr(inner_env, 'environment'):
        if hasattr(inner_env, 'observation_spec') and callable(inner_env.observation_spec):
            spec = inner_env.observation_spec()
            if isinstance(spec, dict):
                print("--- 原始观测字典结构 ---")
                total_dim = 0
                for k, v in spec.items():
                    shape = v.shape
                    size = np.prod(shape)
                    total_dim += size
                    print(f"Key: {k:25} | Shape: {str(shape):10} | Size: {size}")
                print(f"总维度: {total_dim}")
        inner_env = inner_env.environment


def main(args: Args) -> None:
    
    if args.name:
        run_name = args.name
    else:
        run_name = f"SAC-{args.environment_name}-{args.seed}-{time.time()}"

    # Create experiment directory.
    experiment_dir = Path(args.root_dir) / run_name
    if not args.eval_only:
        experiment_dir.mkdir(parents=True)

    # Seed RNGs.
    random.seed(args.seed)
    np.random.seed(args.seed)

    if not args.eval_only:
        wandb.init(
            project=args.project,
            entity=args.entity or None,
            tags=(args.tags.split(",") if args.tags else []),
            notes=args.notes or None,
            config=asdict(args),
            mode=args.mode,
            name=run_name,
        )

    env = get_env(args)
    if args.domain_randomization:
        randomize_env(env, perturbation_ratio=args.domain_randomization_range)
        randomize_joint_limits(env, perturbation_ratio=args.domain_randomization_range)

    # print_observation_structure(env)
    # print(f"最终策略输入维度: {env.observation_spec().shape}")
    #print(env.action_spec().name)
    eval_env = get_env(args, record_dir=experiment_dir / "eval")
    if args.domain_randomization:
        randomize_env(eval_env, perturbation_ratio=args.domain_randomization_range)
        randomize_joint_limits(eval_env, perturbation_ratio=args.domain_randomization_range)
    
    spec = specs.EnvironmentSpec.make(env)
    if args.checkpoint_path is None:
        agent = sac.SAC.initialize(
            spec=spec,
            config=args.agent_config,
            seed=args.seed,
            discount=args.discount,
        )
    else:
        agent = sac.SAC.load(args.checkpoint_path, args.seed, spec, args.agent_config)
    eval_actions = []
    rewards = []
    if args.eval_only:
        # print(eval_env.action_spec())
        # 打印 qpos 中每一位对应的关节名称
        with open(experiment_dir / "joint_names.txt", "w") as f:
            for i in range(eval_env.physics.model.nq):
                joint_name = eval_env.physics.model.id2name(i, 'joint')
                f.write(f"Index {i}: {joint_name}\n")
        if args.connect:
            assert args.port is not None and args.port > 0
            server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            server_socket.bind(("127.0.0.1", args.port))
            server_socket.listen(1)
            print("Server is listening on", args.port)

            conn, addr = server_socket.accept()
            print("Connected to server on", args.port)
        # print(eval_env.action_spec())
        assert args.checkpoint_path is not None
        agent = sac.SAC.load(args.checkpoint_path, args.seed, spec, args.agent_config)
        print(f"Successfully restored agent from {args.checkpoint_path}")
        print(f"control_timestep: {eval_env.control_timestep()}")
        
        # Evaluate the agent.
        for i in range(args.eval_episodes):
            eval_actions = []
            rewards = []
            joint_qpos_list = []
            print(f"Evaluating episode {i}...")
            timestep = eval_env.reset()
            while not timestep.last():
                action = agent.eval_actions(timestep.observation)
                joint_qpos = eval_env.physics.data.qpos.copy()
                if args.connect:
                    data = pickle.dumps({"action": action.tolist(), "terminal": False})
                    conn.sendall(len(data).to_bytes(4, 'big') + data)
                timestep = eval_env.step(action)
                rewards.append(timestep.reward)
                eval_actions.append(action)
                joint_qpos_list.append(joint_qpos)
        
            np.save(experiment_dir / f"actions_{i}.npy", np.array(eval_actions))
            np.save(experiment_dir / f"joint_qpos_{i}.npy", np.array(joint_qpos_list))
            # np.save(experiment_dir / f"rewards_{i}.npy", np.array(rewards))
            print(f"Successfully saved actions_{i}.npy and joint_qpos_{i}.npy")
        
        return

    MAX_DELAY = 10
    obs_buffer = deque(maxlen=MAX_DELAY + 1)
    replay_buffer = replay.Buffer(
        state_dim=spec.observation_dim,
        action_dim=spec.action_dim,
        max_size=args.replay_capacity,
        batch_size=args.batch_size,
    )

    # Initialize action storage for final eval
    last_eval_actions = []

    timestep = env.reset()
    for _ in range(MAX_DELAY + 1):
        obs_buffer.append(timestep.observation)
    replay_buffer.insert(timestep, None)

    start_time = time.time()
    for i in tqdm(range(1, args.max_steps + 1), disable=not args.tqdm_bar):
        # Act.
        rand = random.random()
        if i < args.warmstart_steps or rand < args.epsilon_greedy:
            action = spec.sample_action(random_state=env.random_state)
        else:
            if args.observation_delay:
                delay = random.randint(0, MAX_DELAY)
                agent, action = agent.sample_actions(obs_buffer[-delay - 1])
            else:
                agent, action = agent.sample_actions(timestep.observation)
        
        # Observe.
        timestep = env.step(action)
        obs_buffer.append(timestep.observation)
        replay_buffer.insert(timestep, action)

        # Reset episode.
        if timestep.last():
            wandb.log(prefix_dict("train", env.get_statistics()), step=i)
            if args.domain_randomization:
                randomize_env(env, perturbation_ratio=args.domain_randomization_range)
                randomize_joint_limits(env, perturbation_ratio=args.domain_randomization_range)
            timestep = env.reset()
            replay_buffer.insert(timestep, None)

        # Train.
        if i >= args.warmstart_steps:
            if replay_buffer.is_ready():
                transitions = replay_buffer.sample()
                agent, metrics = agent.update(transitions)
                if i % args.log_interval == 0:
                    wandb.log(prefix_dict("train", metrics), step=i)

        # Eval.
        if i % args.eval_interval == 0:
            # Clear previous eval actions and store only the latest eval
            for _ in range(args.eval_episodes):
                timestep = eval_env.reset()
                while not timestep.last():
                    action = agent.eval_actions(timestep.observation)
                    timestep = eval_env.step(action)
                    # Store evaluation actions
            log_dict = prefix_dict("eval", eval_env.get_statistics())
            music_dict = prefix_dict("eval", eval_env.get_musical_metrics())
            wandb.log(log_dict | music_dict, step=i)
            video = wandb.Video(str(eval_env.latest_filename), fps=4, format="mp4")
            wandb.log({"video": video, "global_step": i})
            #eval_env.latest_filename.unlink()


        if i % args.log_interval == 0:
            wandb.log({"train/fps": int(i / (time.time() - start_time))}, step=i)

        # Save checkpoint.
        if i % args.save_interval == 0:
            checkpoint_path = experiment_dir / f"checkpoint_{i}"
            agent.save(checkpoint_path)
            print(f"[*] Checkpoint saved at step {i} to {checkpoint_path}")
    


if __name__ == "__main__":
    main(tyro.cli(Args, description=__doc__))
