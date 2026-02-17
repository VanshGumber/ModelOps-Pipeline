import yaml

from scripts.logger import setup_logger
from scripts.generate import generate_data
from scripts.train import train_models
from scripts.select import select_best


def main():

    logger = setup_logger()
    logger.info("Pipeline started")

    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    logger.info("Generating dataset")

    df = generate_data(
        n_samples=config["data"]["n_samples"],
        seed=config["data"]["seed"],
        temp_range=tuple(config["data"]["temp_range"]),
        pressure_range=tuple(config["data"]["pressure_range"]),
        composition=config["data"]["composition"],
        save_path=config["paths"]["data"]
    )

    logger.info(f"Dataset generated with {len(df)} samples")

    logger.info("Training models")

    results_df, trained = train_models(
        df,
        test_size=config["train"]["test_size"],
        seed=config["train"]["seed"],
        save_path=config["paths"]["results"]
    )

    logger.info("Training complete")
    logger.info(f"Models evaluated: {len(results_df)}")

    logger.info("Running TOPSIS model selection")

    ranked, best_model = select_best(
        results_df,
        trained,
        weights=config["topsis"]["weights"],
        impacts=config["topsis"]["impacts"],
        config=config
    )

    logger.info(f"Best model selected: {best_model}")
    logger.info("Pipeline finished successfully")


if __name__ == "__main__":
    main()
