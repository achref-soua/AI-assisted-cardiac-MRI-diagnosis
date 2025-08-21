import os

# Data configuration
DATA_PATH = "/kaggle/input/challenge/"
TRAIN_FOLDERS = [os.path.join(DATA_PATH, "Train", f"{i:03d}") for i in range(1, 101)]
MRI_TYPES = ["ED", "ES"]
CHANNELS = list(range(10))
IMG_SHAPE = (128, 128)

# Model configuration
INPUT_SHAPE = (128, 128, 1)
N_CLASSES = 4
BATCH_SIZE = 8
EPOCHS = 50

# Training configuration
TEST_SIZE = 0.2
VAL_SPLIT = 0.2
LEARNING_RATE = 0.01
EARLY_STOPPING_PATIENCE = 10
LR_SCHEDULER_FACTOR = 0.95
LR_SCHEDULER_PATIENCE = 10

# Paths
CHECKPOINT_PATH = "best_model_segnet.h5"