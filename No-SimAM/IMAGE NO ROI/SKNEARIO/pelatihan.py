"""
Beberapa hal yang perlu di pahami:
Bagian Penentuan bobot kelas nanti di dalemin lagi tapi intinya sebenarnya hanya mengikuti rumnus saja
Bagaimana proses dari batch
Bagaimana proses penyimpanan dari periodic weight dan mengapa menggunakan hal seperti itu
Bagaiman proses dari checkpoint itu bekerja
Bagaimana proses dan penggunaan dari function estimate_class_weights()
"""

import json
import time

import matplotlib.pyplot as plt
import mlx.core as mx
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix
from tqdm import tqdm

from NeuralNetwork import NeuralNetwork


def load_history_checkpoint(config, fold):
    history = {"train_loss": [], "train_acc": [], "train_miou": []}
    path = config.SAVE_DIR / f"history_metrics_fold{fold}.npz"

    try:
        with np.load(path, allow_pickle=False) as data:
            for key in history:
                history[key] = list(data.get(key, np.array([])))
            cumulative_time = float(data.get("cumulative_time", np.array(0.0)))
        return history, len(history["train_loss"]), cumulative_time
    except (OSError, ValueError, KeyError) as error:
        print(f"Gagal memuat history Fold {fold}: {error}")
        return history, 0, 0.0

def save_history(config, history, fold, cumulative_time):
    path = config.SAVE_DIR / f"history_metrics_fold{fold}.npz"
    np.savez(path, **{key: np.array(value) for key, value in history.items()},
             cumulative_time=np.array(cumulative_time))
    times_path = config.SAVE_DIR / "training_times.json"
    times = {}
    if times_path.exists():
        try:
            times = json.loads(times_path.read_text())
        except (OSError, ValueError):
            pass
    times[f"fold_{fold}"] = cumulative_time
    times_path.write_text(json.dumps(times, indent=4))

def estimate_class_weights(config, dataset):
    counts = np.zeros(config.NUM_CLASSES, dtype=np.float64)

    for index in range(len(dataset)):
        _, labels = dataset[index]
        counts += np.bincount(np.asarray(labels).ravel(), minlength=config.NUM_CLASSES)

    frequencies = counts / (counts.sum() + 1e-8)
    weights = 1.0 / np.log(1.02 + frequencies)

    if config.AMPLIFY_CLASS is not None:
        weights[config.AMPLIFY_CLASS] *= config.AMPLIFY_FACTOR
        ## normalisasi tersebut membuat jumlah seluruh bobot sama dengan jumlah kelas, sehingga rata-rata bobot menjadi 1
    return mx.array(weights * config.NUM_CLASSES / weights.sum(), dtype=mx.float32)


def train(config, fold, train_dataset, train_loader, resume=None):

    if resume is None:
        resume = config.RESUME_TRAINING

    if config.MLX_MEMORY_LIMIT is not None:
        mx.set_memory_limit(int(config.MLX_MEMORY_LIMIT))
    
    ## Membuat Directory
    config.SAVE_DIR.mkdir(parents=True, exist_ok=True)

    ## Inisialisasi Awal
    model_class = getattr(config, "MODEL_CLASS", NeuralNetwork)
    model = model_class(config.PATCH_SIZE ** 2 * 3, config.NUM_CLASSES, config.HIDDEN_DIMS)
    periodic = config.SAVE_DIR / f"periodic_checkpoint_fold{fold}.npz"
    best = config.SAVE_DIR / f"best_model_custom_fold{fold}.npz"
    history = {"train_loss": [], "train_acc": [], "train_miou": []}

    start_epoch, cumulative_time, best_loss = 0, 0.0, float("inf")

    if resume:
        history, start_epoch, cumulative_time = load_history_checkpoint(config, fold)

        if history["train_loss"]:
            best_loss = min(history["train_loss"])
            
        if not model.load_weights(periodic) and not model.load_weights(best):
            raise FileNotFoundError(
                f"Checkpoint Fold {fold} tidak ditemukan atau tidak sesuai arsitektur. "
                "Periksa SAVE_DIR dan HIDDEN_DIMS; gunakan folder baru dan "
                "RESUME_TRAINING=False untuk training dari nol."
            )

        print(f"Fold {fold}: melanjutkan berdasarkan history mulai epoch {start_epoch + 1}. "
              "Pastikan history dan checkpoint berasal dari epoch yang sama.")

    if start_epoch >= config.EPOCHS:
        print(f"Fold {fold} telah mencapai {config.EPOCHS} epoch.")
        return history

    ## Perlu di pahami bagaimana cara kerja dari batch ada proses training ini.
    num_batches = int(np.ceil(len(train_dataset) / config.BATCH_SIZE))

    if config.CLASS_WEIGHTS is None:
        class_weights = estimate_class_weights(config, train_dataset)

    else:
        class_weights = mx.array(config.CLASS_WEIGHTS, dtype=mx.float32)

    print(f"Bobot kelas: {np.asarray(class_weights).round(4).tolist()}")

    window_size = getattr(config, "EARLY_STOPPING_WINDOW", 25)
    min_delta = getattr(config, "EARLY_STOPPING_DELTA", 1e-3)

    for epoch in range(start_epoch, config.EPOCHS):

        epoch_start = time.time()
        train_loss = 0.0
        epoch_cm = np.zeros((config.NUM_CLASSES, config.NUM_CLASSES), dtype=np.int64)
        
        for images, labels in tqdm(train_loader(), total=num_batches, leave=False,
                                   desc=f"Fold {fold}, epoch {epoch + 1}/{config.EPOCHS}"):
            images_flat = mx.reshape(images, (-1, images.shape[-1]))
            labels_flat = mx.reshape(labels, (-1,))
            onehot = mx.eye(config.NUM_CLASSES)[labels_flat]
            pixel_weight = class_weights[labels_flat]

            probabilities = model.forward(images_flat)
            model.backward(images_flat, onehot, learning_rate=config.LEARNING_RATE,
                           pixel_weight=pixel_weight)
            probabilities = mx.array(probabilities)

            loss = mx.mean(-mx.sum(onehot * mx.log(probabilities + 1e-8), axis=1)
                           * pixel_weight)
            predicted = mx.argmax(probabilities, axis=1)
            
            mx.eval(loss, predicted)
            train_loss += loss.item()
            epoch_cm += confusion_matrix(np.array(labels_flat), np.array(predicted),
                                         labels=range(config.NUM_CLASSES))

        average_loss = train_loss / num_batches

        ## Accuracy Matriks
        accuracy = np.trace(epoch_cm) / (epoch_cm.sum() + 1e-8)

        ## mIoU Matriks
        intersection = np.diag(epoch_cm)
        union = epoch_cm.sum(axis=0) + epoch_cm.sum(axis=1) - intersection
        miou = np.mean(intersection / (union + 1e-8))

        history["train_loss"].append(average_loss)
        history["train_acc"].append(accuracy)
        history["train_miou"].append(miou)

        cumulative_time += time.time() - epoch_start

        print(f"Fold {fold} | Epoch {epoch + 1} | Loss {average_loss:.4f} | "
              f"Accuracy {accuracy:.4f} | mIoU {miou:.4f} | {cumulative_time:.2f}s")

        save_history(config, history, fold, cumulative_time)
        if average_loss < best_loss:
            best_loss = average_loss
            model.save_weights(best)

        if config.CHECKPOINT_INTERVAL > 0 and (epoch + 1) % config.CHECKPOINT_INTERVAL == 0:
            model.save_weights(periodic)

        current = epoch + 1

        if current >= 2 * window_size and current % window_size == 0:
            previous = np.mean(history["train_loss"][-2 * window_size:-window_size])
            recent = np.mean(history["train_loss"][-window_size:])
            if abs(previous - recent) < min_delta:
                print(f"Early stopping pada epoch {current}")
                break

    if best.exists():
        model.load_weights(best)
    normalized = epoch_cm.astype(float) / (epoch_cm.sum(axis=1)[:, None] + 1e-8)
    plt.figure(figsize=(10, 8))
    sns.heatmap(normalized, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=range(config.NUM_CLASSES), yticklabels=range(config.NUM_CLASSES))
    plt.title(f"Normalized Confusion Matrix - Fold {fold}")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.savefig(config.SAVE_DIR / f"confusion_matrix_custom_fold{fold}.png", bbox_inches="tight")
    plt.close()
    return history
