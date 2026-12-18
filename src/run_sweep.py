import statistics
import csv
from pathlib import Path

from config import ExperimentConfig, DQNConfig, WorldConfig
from run_experiment import run_experiment

SWEEP_CONFIGS = {
    "standard": {},
    "low_lr": {"dqn": DQNConfig(learning_rate=0.0005)},
    "high_gamma": {"dqn": DQNConfig(gamma=0.95)},
    "more_food": {"world": WorldConfig(initial_food=60)},
}


def run_sweep():
    summary = []
    for name, parameters in SWEEP_CONFIGS.items():
        config = ExperimentConfig(seed=123, **parameters)
        results = run_experiment(config, name)
        mean_food = statistics.mean(result["food_count"] for result in results.values())
        mean_deaths = statistics.mean(
            result["death_count"] for result in results.values()
        )
        mean_reward = statistics.mean(
            result["total_reward"] for result in results.values()
        )
        summary.append(
            {
                "config_name": name,
                "training_seed": config.seed,
                "mean_food": mean_food,
                "mean_deaths": mean_deaths,
                "mean_reward": mean_reward,
            }
        )

    return summary


def save_summary(summary):
    path = Path(f"results/sweep.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "config_name",
                "training_seed",
                "mean_food",
                "mean_deaths",
                "mean_reward",
            ],
        )
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    summary = run_sweep()
    save_summary(summary)
