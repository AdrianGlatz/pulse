from config import ExperimentConfig
from simulation import create_simulation
import visualisation


def main():
    config = ExperimentConfig()
    simulation = create_simulation(config)
    brain = simulation.organisms[0].brain
    brain.load("results/dqn_seed_123.pt")
    brain.eval()
    visualisation.visualize_world(simulation)


if __name__ == "__main__":
    main()
