import tensorflow as tf
from models.classification_model import create_classification_model
from utils.data_loader import load_classification_data
import config

def train_classification():
    # Load classification data
    X_train, X_test, y_train, y_test = load_classification_data()
    
    # Create and compile model
    model = create_classification_model()
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # Train model
    history = model.fit(
        X_train, y_train,
        batch_size=32,
        epochs=50,
        validation_data=(X_test, y_test),
        callbacks=[
            tf.keras.callbacks.EarlyStopping(patience=10),
            tf.keras.callbacks.ModelCheckpoint('best_classification_model.h5', save_best_only=True)
        ]
    )

if __name__ == "__main__":
    train_classification()