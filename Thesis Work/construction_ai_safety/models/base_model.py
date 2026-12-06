"""
============================================================
 base_model.py - Fast CNN with MobileNetV2 Transfer Learning
 AI Construction Site Safety System
============================================================

Architecture:
  MobileNetV2 (pretrained on ImageNet) → frozen base
  → GlobalAveragePooling2D
  → Dense(128, ReLU) + BatchNorm + Dropout
  → Dense(1, Sigmoid)  [binary classification]

Two-phase training:
  Phase 1: Train only the custom head (base frozen)
  Phase 2: Fine-tune top layers of MobileNetV2
"""

import os
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import MobileNetV2

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class SafetyCNN:
    """
    Fast CNN classifier using MobileNetV2 as the backbone.
    Designed for binary classification of construction site hazards.
    """

    def __init__(self, model_key, img_size=config.IMG_SIZE):
        """
        Args:
            model_key: Key from config.MODELS (e.g., 'hardhat', 'vest')
            img_size:  Tuple (height, width) for input images
        """
        self.model_key = model_key
        self.model_config = config.MODELS[model_key]
        self.img_size = img_size
        self.input_shape = (img_size[0], img_size[1], 3)
        self.model = None
        self.history = None

        print(f"\n{'='*60}")
        print(f"  Initializing: {self.model_config['name']}")
        print(f"  Classes: {self.model_config['classes']}")
        print(f"  Input shape: {self.input_shape}")
        print(f"{'='*60}\n")

    def build(self):
        """
        Build the model architecture.
        Phase 1 config: MobileNetV2 base is fully frozen.
        """
        # ── Load MobileNetV2 pretrained on ImageNet ──
        base_model = MobileNetV2(
            input_shape=self.input_shape,
            include_top=False,           # Remove ImageNet classification head
            weights="imagenet",
        )
        base_model.trainable = False     # Freeze all base layers

        # ── Build custom classification head ──
        inputs = layers.Input(shape=self.input_shape)

        # Preprocessing: scale pixel values to [-1, 1] for MobileNetV2
        x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)

        # Pass through frozen base
        x = base_model(x, training=False)

        # Classification head
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(128, activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(config.DROPOUT_RATE)(x)
        outputs = layers.Dense(1, activation="sigmoid")(x)

        self.model = models.Model(inputs, outputs)
        self.base_model = base_model

        # Compile for Phase 1
        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=config.LEARNING_RATE),
            loss="binary_crossentropy",
            metrics=["accuracy", tf.keras.metrics.Precision(), tf.keras.metrics.Recall()],
        )

        total_params = self.model.count_params()
        trainable_params = sum(
            tf.keras.backend.count_params(w) for w in self.model.trainable_weights
        )
        print(f"  Total parameters:     {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        print(f"  Frozen parameters:    {total_params - trainable_params:,}\n")

        return self.model

    def get_callbacks(self, phase="phase1"):
        """Return training callbacks for the given phase."""
        cb = [
            callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=config.PATIENCE,
                restore_best_weights=True,
                verbose=1,
            ),
            callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1,
            ),
            callbacks.ModelCheckpoint(
                filepath=self.model_config["save_path"],
                monitor="val_accuracy",
                save_best_only=True,
                verbose=1,
            ),
        ]
        return cb

    def train_phase1(self, train_ds, val_ds, epochs=config.EPOCHS):
        """
        Phase 1: Train only the classification head (base frozen).
        This is fast and prevents catastrophic forgetting.
        """
        print(f"\n{'─'*60}")
        print(f"  PHASE 1: Training classification head")
        print(f"  Base model: FROZEN | Epochs: {epochs}")
        print(f"{'─'*60}\n")

        self.history = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs,
            callbacks=self.get_callbacks("phase1"),
        )
        return self.history

    def train_phase2(self, train_ds, val_ds, epochs=config.FINE_TUNE_EPOCHS):
        """
        Phase 2: Unfreeze top layers of MobileNetV2 and fine-tune
        with a much lower learning rate.
        """
        print(f"\n{'─'*60}")
        print(f"  PHASE 2: Fine-tuning top layers")
        print(f"  Unfreezing from layer {config.FINE_TUNE_AT_LAYER} onward")
        print(f"{'─'*60}\n")

        # Unfreeze the base model from a specific layer
        self.base_model.trainable = True
        for layer in self.base_model.layers[:config.FINE_TUNE_AT_LAYER]:
            layer.trainable = False

        fine_tune_trainable = sum(
            tf.keras.backend.count_params(w) for w in self.model.trainable_weights
        )
        print(f"  Trainable parameters after unfreeze: {fine_tune_trainable:,}\n")

        # Recompile with lower learning rate
        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=config.FINE_TUNE_LR),
            loss="binary_crossentropy",
            metrics=["accuracy", tf.keras.metrics.Precision(), tf.keras.metrics.Recall()],
        )

        # Continue training from where Phase 1 left off
        total_epochs = (self.history.epoch[-1] + 1) + epochs if self.history else epochs

        history_fine = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=total_epochs,
            initial_epoch=self.history.epoch[-1] + 1 if self.history else 0,
            callbacks=self.get_callbacks("phase2"),
        )
        return history_fine

    def train(self, train_ds, val_ds):
        """Full two-phase training pipeline."""
        self.build()
        self.train_phase1(train_ds, val_ds)
        self.train_phase2(train_ds, val_ds)
        print(f"\n  ✓ Model saved to: {self.model_config['save_path']}")
        return self.model

    def load(self, path=None):
        """Load a previously saved model."""
        load_path = path or self.model_config["save_path"]
        if os.path.exists(load_path):
            self.model = tf.keras.models.load_model(load_path)
            print(f"  ✓ Loaded model from: {load_path}")
        else:
            raise FileNotFoundError(f"No saved model at: {load_path}")
        return self.model

    def predict(self, image):
        """
        Predict on a single preprocessed image.

        Args:
            image: numpy array of shape (H, W, 3), values 0-255

        Returns:
            dict with 'class', 'label', 'confidence', 'severity'
        """
        import numpy as np

        if self.model is None:
            self.load()

        # Resize and add batch dimension
        img = tf.image.resize(image, self.img_size)
        img = tf.expand_dims(img, axis=0)

        # Predict
        prob = self.model.predict(img, verbose=0)[0][0]

        # Class 0 = first class, Class 1 = second class
        class_idx = int(prob >= 0.5)
        confidence = prob if class_idx == 1 else 1 - prob

        return {
            "model": self.model_key,
            "class": self.model_config["classes"][class_idx],
            "label": self.model_config["labels"][class_idx],
            "confidence": float(confidence),
            "probability": float(prob),
            "severity": self.model_config["severity"] if class_idx == 1 else "LOW",
            "is_hazard": self._is_hazard(class_idx),
        }

    def _is_hazard(self, class_idx):
        """Determine if the prediction indicates a hazard."""
        hazard_classes = {"no_hardhat", "no_vest", "fall_risk"}
        predicted_class = self.model_config["classes"][class_idx]
        return predicted_class in hazard_classes

    def evaluate(self, test_ds):
        """Evaluate model on a test dataset."""
        results = self.model.evaluate(test_ds, verbose=1)
        metrics = dict(zip(self.model.metrics_names, results))
        print(f"\n  Evaluation Results for {self.model_config['name']}:")
        for name, value in metrics.items():
            print(f"    {name}: {value:.4f}")
        return metrics

    def summary(self):
        """Print model summary."""
        if self.model:
            self.model.summary()
        else:
            print("Model not built yet. Call build() first.")
