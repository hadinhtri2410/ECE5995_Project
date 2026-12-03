"""Original PPO (Schulman et al. 2017) for the time-varying tag POMDP.

    agent.py         actor-critic network, PPO clipped objective, GAE
    wrappers.py      observation features (one-hot, optional frame stack / time), env batch
    policy.py        PPOPolicy: plugs a trained checkpoint into tag_env.evaluate()
    train.py         training script            python -m ppo.train --env ModeTag-A-v0
    evaluate_ppo.py  benchmark on EVAL_SEEDS    python -m ppo.evaluate_ppo runs/*/model.pt
    plot.py          learning curves            python -m ppo.plot runs
"""
