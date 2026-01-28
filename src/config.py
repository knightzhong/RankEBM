# src/config.py
# -*- coding: utf-8 -*-
import os
import yaml


class Config:
    # 基本配置
    TASK_NAME = 'TFBind8-Exact-v0'
    SEED = 42
    DEVICE = 'cuda'

    # Flow Matching training config
    HIDDEN_DIM = 1024
    DROPOUT = 0.15
    FM_BATCH_SIZE = 256
    FM_EPOCHS = 150
    FM_LR = 1e-3
    INFERENCE_STEPS = 50
    NUM_TEST_SAMPLES = 128

    # Rank-Conditioned EBM Proxy config
    PROXY_HIDDEN_DIM = 512
    PROXY_NUM_BLOCKS = 6
    PROXY_DROPOUT = 0.1
    PROXY_LR = 1e-3
    PROXY_EPOCHS = 200  # 增加训练轮数，让代理模型学得更好
    PROXY_BATCH_SIZE = 256
    PROXY_SIGMA = 0.2  # 增大sigma，减小eps/sigma的尺度，使EBM loss更稳定
    PROXY_LAMBDA_RANK = 2.0  # 增加rank loss权重，强化排序学习
    PROXY_LAMBDA_SMOOTH = 0.2  # 增加平滑正则化
    PROXY_SMOOTH_DELTA = 0.01
    PROXY_MAX_PAIRS = 8192

    # Proxy trajectory generation
    PROXY_NUM_POINTS = 8192
    PROXY_TRAJ_STEPS = 100
    PROXY_STEP_SIZE = 0.01  # 减小步长从0.05到0.01，避免过度移动


def _read_yaml(config_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    return data or {}


def _apply_if_present(value, attr_name):
    if value is not None:
        setattr(Config, attr_name, value)


def _apply_model_config(model_cfg):
    fm_cfg = model_cfg.get('FM', {})
    fm_params = fm_cfg.get('params', {})
    fm_opt = fm_cfg.get('optimizer', {})

    _apply_if_present(fm_params.get('hidden_dim'), 'HIDDEN_DIM')
    _apply_if_present(fm_params.get('dropout'), 'DROPOUT')
    _apply_if_present(fm_params.get('ode_steps'), 'INFERENCE_STEPS')
    _apply_if_present(fm_opt.get('lr'), 'FM_LR')

    proxy_cfg = model_cfg.get('proxy', {})
    proxy_params = proxy_cfg.get('params', {})
    proxy_opt = proxy_cfg.get('optimizer', {})
    proxy_traj = proxy_cfg.get('trajectory', {})

    _apply_if_present(proxy_params.get('hidden_dim'), 'PROXY_HIDDEN_DIM')
    _apply_if_present(proxy_params.get('num_blocks'), 'PROXY_NUM_BLOCKS')
    _apply_if_present(proxy_params.get('dropout'), 'PROXY_DROPOUT')
    _apply_if_present(proxy_params.get('sigma'), 'PROXY_SIGMA')
    _apply_if_present(proxy_params.get('lambda_rank'), 'PROXY_LAMBDA_RANK')
    _apply_if_present(proxy_params.get('lambda_smooth'), 'PROXY_LAMBDA_SMOOTH')
    _apply_if_present(proxy_params.get('smooth_delta'), 'PROXY_SMOOTH_DELTA')
    _apply_if_present(proxy_params.get('max_pairs'), 'PROXY_MAX_PAIRS')

    _apply_if_present(proxy_opt.get('lr'), 'PROXY_LR')
    _apply_if_present(proxy_opt.get('batch_size'), 'PROXY_BATCH_SIZE')
    _apply_if_present(proxy_opt.get('n_epochs'), 'PROXY_EPOCHS')

    _apply_if_present(proxy_traj.get('num_points'), 'PROXY_NUM_POINTS')
    _apply_if_present(proxy_traj.get('num_steps'), 'PROXY_TRAJ_STEPS')
    _apply_if_present(proxy_traj.get('step_size'), 'PROXY_STEP_SIZE')


def _apply_training_config(training_cfg):
    _apply_if_present(training_cfg.get('batch_size'), 'FM_BATCH_SIZE')
    _apply_if_present(training_cfg.get('n_epochs'), 'FM_EPOCHS')


def _apply_testing_config(testing_cfg):
    _apply_if_present(testing_cfg.get('num_candidates'), 'NUM_TEST_SAMPLES')


def load_config(config_path):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    cfg = _read_yaml(config_path)

    _apply_if_present(cfg.get('seed'), 'SEED')
    _apply_if_present(cfg.get('device'), 'DEVICE')

    task_cfg = cfg.get('task', {})
    _apply_if_present(task_cfg.get('name'), 'TASK_NAME')

    model_cfg = cfg.get('model', {})
    _apply_model_config(model_cfg)

    training_cfg = cfg.get('training', {})
    _apply_training_config(training_cfg)

    testing_cfg = cfg.get('testing', {})
    _apply_testing_config(testing_cfg)

    return Config
