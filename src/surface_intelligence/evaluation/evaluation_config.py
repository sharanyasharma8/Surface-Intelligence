"""Apply preprocessing and batching settings stored with a checkpoint."""


def evaluation_config(config: dict, checkpoint_config: dict) -> dict:
    result = dict(config)
    result["training"] = dict(config["training"])
    checkpoint_training = checkpoint_config.get("training", {})
    for key in ("image_size", "batch_size", "workers"):
        if key in checkpoint_training:
            result["training"][key] = checkpoint_training[key]
    return result
