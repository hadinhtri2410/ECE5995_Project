"""Original PPO (Schulman et al. 2017) for the time-varying tag POMDP.

See ppo/README.md for the experiment design, commands and output files.

    agent.py          actor-critic network, PPO clipped objective, GAE
    wrappers.py       observation features (one-hot, frame stack, time, direction), env batch
    memory.py         external k-slot memory ("memory as an action")
    envs.py           extra env ids (ModeTag-Bspline-v0, -Spread-v0, -Flee-v0)
    policy.py         PPOPolicy: plugs a trained checkpoint into tag_env.evaluate()
    train.py          training script            python -m ppo.train --env ModeTag-A-v0
    evaluate_ppo.py   benchmark on EVAL_SEEDS    python -m ppo.evaluate_ppo "runs/*/model.pt"
    eval_baselines.py baselines on any env id    python -m ppo.eval_baselines --env ModeTag-Bspline-v0
    table.py          all results in one table   python -m ppo.table
    plot.py           learning curves            python -m ppo.plot runs
    analyse_tracking.py  opponent tracking stats   python -m ppo.analyse_tracking
"""
