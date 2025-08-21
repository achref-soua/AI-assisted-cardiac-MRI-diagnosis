import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from models.segnet_sam import segnet_sam
from utils.data_loader import load_all_data, normalize_image
from utils.visualization import visualize_predictions
import config

def combined_loss(y_true, y_pred, alpha=0.5):
    ce_loss = tf.keras.losses.categorical_crossentropy(y_true, y_pred)
    dice_loss = 1 - dice_coef(y_true, y_pred)
    return alpha * ce_loss + (1 - alpha) * dice_loss

def dice_coef(y_true, y_pred, smooth=1):
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return (2 * intersection + smooth) / (tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth)

def scheduler(epoch, lr):
    if epoch < 10:
        return lr
    else:
        return lr * config.LR_SCHEDULER_FACTOR

def train_segmentation():
    # Load and prepare data
    X, y = load_all_data(config.TRAIN_FOLDERS, config.MRI_TYPES, config.CHANNELS)
    X_train, X_val, y_train, y_val = train_test_split(
        np.array([x[0] for x in data]), 
        np.array([x[1] for x in data]), 
        test_size=config.TEST_SIZE
    )
    
    X_train = X_train.reshape(X_train.shape + (1,))
    y_train_onehot = tf.keras.utils.to_categorical(y_train, num_classes=config.N_CLASSES)
    y_val_onehot = tf.keras.utils.to_categorical(y_val, num_classes=config.N_CLASSES)

    # Model setup
    model = segnet_sam(input_shape=config.INPUT_SHAPE, n_classes=config.N_CLASSES)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss=combined_loss,
        metrics=[dice_coef]
    )

    # Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=config.EARLY_STOPPING_PATIENCE),
        tf.keras.callbacks.ModelCheckpoint(config.CHECKPOINT_PATH, monitor='val_loss', save_best_only=True),
        tf.keras.callbacks.LearningRateScheduler(scheduler)
    ]

    # Training
    history = model.fit(
        X_train, y_train_onehot,
        batch_size=config.BATCH_SIZE,
        epochs=config.EPOCHS,
        validation_data=(X_val, y_val_onehot),
        callbacks=callbacks
    )

    # Visualization
    visualize_predictions(model, config.TRAIN_FOLDERS[69], "ED", channel=0)

if __name__ == "__main__":
    train_segmentation()