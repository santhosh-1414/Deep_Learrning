import os
import pickle
import random
from typing import Tuple, List

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, f1_score
from tensorflow.keras.utils import to_categorical

# loading data
def _unpickle(file_path: str):
    """read a pickled cifar file"""
    with open(file_path, 'rb') as f:
        return pickle.load(f, encoding='bytes')


def load_cifar100(data_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """load cifar‑100 train/test sets as numpy arrays"""
    train_dict = _unpickle(os.path.join(data_dir, 'train'))
    test_dict = _unpickle(os.path.join(data_dir, 'test'))
    meta_dict = _unpickle(os.path.join(data_dir, 'meta'))

    x_train = train_dict[b'data']
    y_train = np.array(train_dict[b'fine_labels'])
    x_test = test_dict[b'data']
    y_test = np.array(test_dict[b'fine_labels'])
    label_names = [name.decode('utf-8') for name in meta_dict[b'fine_label_names']]

    # reshape to (n, 32, 32, 3)
    x_train = x_train.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    x_test = x_test.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)

    return x_train, y_train, x_test, y_test, label_names

def make_dataset(images: np.ndarray,
                 labels: np.ndarray,
                 img_size: tuple = (224, 224),
                 batch_size: int = 32,
                 training: bool = True,
                 num_classes: int = 100):
    """build a tf.data pipeline that resizes + normalises on‑the‑fly.
    keeps RAM usage low – good for big architectures.
    """
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        ds = ds.shuffle(len(images))

    def _prep(img, lab):
        img = tf.image.resize(img, img_size)
        img = tf.cast(img, tf.float32) / 255.0  # normalise
        lab = tf.one_hot(lab, num_classes)
        return img, lab

    ds = ds.map(_prep, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


# Preprocessing
def normalize(images: np.ndarray) -> np.ndarray:
    """scale pixels to [0, 1] as float32"""
    return images.astype('float32') / 255.0


def one_hot(labels: np.ndarray, num_classes: int = 100) -> np.ndarray:
    """one‑hot encode label vector"""
    return to_categorical(labels, num_classes)


def resize_images(images: np.ndarray, size: tuple = (224, 224)) -> np.ndarray:
    """resize images to given (height, width) using tf.image.resize.
    outputs numpy array in same dtype range.
    """
    import tensorflow as tf  # local import to avoid forcing tf on callers that don't need it
    return tf.image.resize(images, size).numpy()


# Visualisation
def show_samples(images: np.ndarray, labels: np.ndarray, label_names: List[str], n: int = 10):
    """show n random images with labels"""
    plt.figure(figsize=(15, 2))
    for i in range(n):
        idx = random.randint(0, len(images) - 1)
        plt.subplot(1, n, i + 1)
        plt.imshow(images[idx])
        plt.title(label_names[labels[idx]])
        plt.axis('off')
    plt.tight_layout()
    plt.show()


def plot_history(history, save_path: str = None):
    """plot accuracy and loss curves from a keras history object"""
    plt.figure(figsize=(12, 4))

    # accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='train')
    plt.plot(history.history['val_accuracy'], label='val')
    plt.title('accuracy')
    plt.legend()

    # loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='train')
    plt.plot(history.history['val_loss'], label='val')
    plt.title('loss')
    plt.legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()



# evaluation helpers
def evaluate(model, x_test: np.ndarray, y_test_cat: np.ndarray):
    """return test accuracy and f1
    assumes y_test_cat is one‑hot
    """
    y_pred_prob = model.predict(x_test)
    y_pred = y_pred_prob.argmax(axis=1)
    y_true = y_test_cat.argmax(axis=1)

    acc = np.mean(y_pred == y_true)
    f1 = f1_score(y_true, y_pred, average='weighted')

    print(f"accuracy: {acc:.4f} | f1: {f1:.4f}")

    return acc, f1


def confusion_and_report(model, x_test: np.ndarray, y_test_cat: np.ndarray, label_names: List[str]):
    """print confusion matrix and classification report"""
    y_pred = model.predict(x_test).argmax(axis=1)
    y_true = y_test_cat.argmax(axis=1)

    cm = confusion_matrix(y_true, y_pred)
    cr = classification_report(y_true, y_pred, target_names=label_names)

    return cm, cr

