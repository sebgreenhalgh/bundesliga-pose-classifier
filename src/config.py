import os

CONFIG_FILE = os.path.join(os.path.dirname(__file__), "config.txt")

if not os.path.exists(CONFIG_FILE):
    raise FileNotFoundError(f"Config file not found at: {CONFIG_FILE}")

# Load raw key-value pairs
raw_config = {}
with open(CONFIG_FILE, "r", encoding="utf-8") as f:

    for line in f:
        line = line.strip()
        if line and not line.startswith("#"):
            if "=" not in line:
                raise ValueError(f"Invalid config line (missing '='): {line}")
            key, value = line.split("=", 1)
            raw_config[key.strip()] = value.strip()

# Resolve variables like ${BASE_DIR}
def resolve_vars(value, context):
    while "${" in value:
        start = value.index("${") + 2
        end = value.index("}", start)
        var_name = value[start:end]
        if var_name not in context:
            raise KeyError(f"Variable {var_name} not found in config for substitution.")
        value = value.replace(f"${{{var_name}}}", context[var_name])
    return value



# Expand paths and values
# Expand paths and values
config = {}
for key, val in raw_config.items():
    resolved_val = resolve_vars(val, raw_config)
    # <-- ADD THIS LINE TO EXPAND USER DIRECTORY (~) IN PATHS
    resolved_val = os.path.expanduser(resolved_val)
    config[key] = resolved_val

# Paths
BASE_DIR = config["BASE_DIR"]
DATASET_PATH = config["DATASET_PATH"]
PROCESSED_PATH = config["PROCESSED_PATH"]
FINAL_MODEL_DIR = config["FINAL_MODEL_DIR"]
BEST_MODEL_PATH = config["BEST_MODEL_PATH"]
SAVED_MODEL_PATH = config["SAVED_MODEL_PATH"]
TENSORBOARD_LOGS = config["TENSORBOARD_LOGS"]
REPORTS_DIR = config.get("REPORTS_DIR", os.path.join(BASE_DIR, "reports"))
MODEL_SAVE_PATH = config.get("MODEL_SAVE_PATH")
STRATIFIED_TRAIN_PATH = config["STRATIFIED_TRAIN_PATH"]
STRATIFIED_VAL_PATH = config["STRATIFIED_VAL_PATH"]
VAL_DIR = config["STRATIFIED_VAL_PATH"]

# Image & training params
# Define default sizes per backbone
DEFAULT_IMAGE_SIZES = {
    "mobilenet": (224, 224),
    "efficientnet": (256, 256),
}

# Use IMAGE_SIZE from config.txt if present, else fallback to model-specific default
BACKBONE = config.get("BACKBONE", "mobilenet").lower()
if BACKBONE.lower() == "efficientnet":
    IMAGE_SIZE = (260, 260)
elif BACKBONE.lower() == "mobilenet":
    IMAGE_SIZE = (224, 224)
else:
    IMAGE_SIZE = tuple(map(int, config.get("IMAGE_SIZE", "224,224").split(",")))

BATCH_SIZE = int(config.get("BATCH_SIZE", 32))
VAL_SPLIT = float(config.get("VAL_SPLIT", 0.2))
EPOCHS = int(config.get("EPOCHS", 50))
USE_MIXED_PRECISION = config.get("USE_MIXED_PRECISION", "False").lower() == "true"

# Class names
CLASS_NAMES = config.get("CLASS_NAMES", "").split(",")

# Default training config
DEFAULT_LEARNING_RATE = float(config.get("DEFAULT_LEARNING_RATE", 0.001))
DEFAULT_LOSS_FUNCTION = config.get("DEFAULT_LOSS_FUNCTION", "categorical_crossentropy")

DEFAULT_METRICS = config.get("DEFAULT_METRICS", "accuracy").split(",")
DEFAULT_OPTIMIZER = config.get("DEFAULT_OPTIMIZER", "adam")


# Optional: Hyperparameter tuning space
LEARNING_RATE_OPTIONS = [float(x) for x in config.get("LEARNING_RATE_OPTIONS", "1e-3").split(",")]
NUM_LAYERS_OPTIONS = [int(x) for x in config.get("NUM_LAYERS_OPTIONS", "3").split(",")]
UNITS_PER_LAYER_OPTIONS = [int(x) for x in config.get("UNITS_PER_LAYER_OPTIONS", "128").split(",")]
DROPOUT_RATE_OPTIONS = [float(x) for x in config.get("DROPOUT_RATE_OPTIONS", "0.3").split(",")]
ACTIVATION_OPTIONS = config.get("ACTIVATION_OPTIONS", "relu").split(",")
OPTIMIZER_OPTIONS = config.get("OPTIMIZER_OPTIONS", "adam").split(",")

# Optional getter
def get_config():
    return config

def parse_augmentation_params(param_str):
    param_dict = {}
    for pair in param_str.split(","):
        if ":" not in pair or not pair.strip():
            continue  # Skip empty or malformed entries
        key, value = pair.split(":", 1)
        value = value.strip()
        if value.lower() in ["true", "false"]:
            value = value.lower() == "true"
        else:
            try:
                value = float(value) if "." in value else int(value)
            except ValueError:
                pass
        param_dict[key.strip()] = value
    return param_dict


AUGMENTATION_PARAMS = parse_augmentation_params(config.get("AUGMENTATION_PARAMS", ""))
FINE_TUNE_OPTIMIZER = config.get("FINE_TUNE_OPTIMIZER", "adam").lower()
