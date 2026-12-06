"""
============================================================
 data_loader.py - Dataset Loading & Augmentation
 AI Construction Site Safety System
============================================================

Handles:
  - Loading images from directory structure
  - Data augmentation for training robustness
  - Train/validation split
  - tf.data pipeline for performance
"""

import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import config


def get_data_generators(model_key):
    """
    Create train and validation data generators for a specific model.

    Expected directory structure:
        data/train/hardhat/       ← images of workers WITH hard hats
        data/train/no_hardhat/    ← images of workers WITHOUT hard hats
        data/val/hardhat/
        data/val/no_hardhat/

    Args:
        model_key: Key from config.MODELS

    Returns:
        (train_generator, val_generator)
    """
    model_cfg = config.MODELS[model_key]
    classes = model_cfg["classes"]

    print(f"\n  Loading data for: {model_cfg['name']}")
    print(f"  Classes: {classes}")
    print(f"  Train dir: {model_cfg['train_dir']}")
    print(f"  Val dir:   {model_cfg['val_dir']}")

    # ── Training data with augmentation ──
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=config.AUGMENTATION["rotation_range"],
        width_shift_range=config.AUGMENTATION["width_shift_range"],
        height_shift_range=config.AUGMENTATION["height_shift_range"],
        shear_range=config.AUGMENTATION["shear_range"],
        zoom_range=config.AUGMENTATION["zoom_range"],
        horizontal_flip=config.AUGMENTATION["horizontal_flip"],
        brightness_range=config.AUGMENTATION["brightness_range"],
        fill_mode=config.AUGMENTATION["fill_mode"],
    )

    # ── Validation data (no augmentation, only rescale) ──
    val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_generator = train_datagen.flow_from_directory(
        model_cfg["train_dir"],
        target_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        class_mode="binary",
        classes=classes,
        shuffle=True,
        seed=42,
    )

    val_generator = val_datagen.flow_from_directory(
        model_cfg["val_dir"],
        target_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        class_mode="binary",
        classes=classes,
        shuffle=False,
    )

    print(f"  Training samples:   {train_generator.samples}")
    print(f"  Validation samples: {val_generator.samples}")
    print(f"  Class indices:      {train_generator.class_indices}")

    return train_generator, val_generator


def get_tf_dataset(model_key):
    """
    Create high-performance tf.data.Dataset pipeline.
    Uses prefetching and caching for speed.

    Args:
        model_key: Key from config.MODELS

    Returns:
        (train_ds, val_ds)
    """
    model_cfg = config.MODELS[model_key]
    classes = model_cfg["classes"]

    train_ds = tf.keras.utils.image_dataset_from_directory(
        model_cfg["train_dir"],
        labels="inferred",
        label_mode="binary",
        class_names=classes,
        image_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        seed=42,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        model_cfg["val_dir"],
        labels="inferred",
        label_mode="binary",
        class_names=classes,
        image_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
    )

    # ── Data augmentation layer (applied on GPU if available) ──
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomBrightness(0.2),
        tf.keras.layers.RandomContrast(0.2),
    ])

    # Apply augmentation to training data only
    train_ds = train_ds.map(
        lambda x, y: (data_augmentation(x, training=True), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    # Optimize pipeline
    train_ds = train_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

    return train_ds, val_ds


def load_single_image(image_path):
    """
    Load and preprocess a single image for prediction.

    Args:
        image_path: Path to the image file

    Returns:
        numpy array of shape (224, 224, 3), values 0-255
    """
    import numpy as np

    img = tf.io.read_file(image_path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, config.IMG_SIZE)
    return img.numpy()


def load_image_from_frame(frame):
    """
    Preprocess a video frame (OpenCV BGR format) for prediction.

    Args:
        frame: OpenCV frame (BGR, numpy array)

    Returns:
        numpy array of shape (224, 224, 3), values 0-255 (RGB)
    """
    import cv2
    import numpy as np

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (config.IMG_WIDTH, config.IMG_HEIGHT))
    return resized.astype(np.float32)
