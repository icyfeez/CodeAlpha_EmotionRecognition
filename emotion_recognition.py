"""
CodeAlpha ML Internship - Task 2: Emotion Recognition from Speech
Recognises 8 emotions in speech clips from the RAVDESS dataset using
MFCC features and a 1D Convolutional Neural Network (PyTorch).

Run:  python emotion_recognition.py
Expects the RAVDESS audio in ./data/ravdess (Actor_01 ... Actor_24).
Outputs go to ./outputs (metrics, charts, saved model).
"""
import json
import random
from pathlib import Path

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "ravdess"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

SEED = 42
SR = 22050          # sample rate
DURATION = 3.0      # seconds of audio used per clip
N_MFCC = 40
EPOCHS = 60

EMOTIONS = {"01": "neutral", "02": "calm", "03": "happy", "04": "sad",
            "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised"}
LABELS = list(EMOTIONS.values())

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)


# -------------------------------------------------- 1. Feature extraction
def load_clip(path: Path) -> np.ndarray:
    """Load a clip, skip the silent start, pad/trim to a fixed length."""
    y, _ = librosa.load(path, sr=SR, offset=0.5, duration=DURATION)
    return librosa.util.fix_length(y, size=int(SR * DURATION))


def mfcc(y: np.ndarray) -> np.ndarray:
    return librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC)          # (40, 130)


def augment(y: np.ndarray) -> np.ndarray:
    """Simple augmentation: light background noise + random time shift."""
    y = y + 0.005 * np.random.randn(len(y)) * np.max(np.abs(y))
    return np.roll(y, np.random.randint(-SR // 5, SR // 5))


def build_dataset():
    files = sorted(DATA.glob("Actor_*/*.wav"))
    # File name: modality-channel-EMOTION-intensity-statement-repetition-actor.wav
    labels = [LABELS.index(EMOTIONS[f.name.split("-")[2]]) for f in files]
    print(f"Found {len(files)} clips from {len({f.parent for f in files})} actors")
    return files, np.array(labels)


# ----------------------------------------------------------- 2. CNN model
class EmotionCNN(nn.Module):
    def __init__(self, n_classes=8):
        super().__init__()
        def block(c_in, c_out):
            return nn.Sequential(nn.Conv1d(c_in, c_out, 5, padding=2),
                                 nn.BatchNorm1d(c_out), nn.ReLU(), nn.MaxPool1d(2))
        self.features = nn.Sequential(block(N_MFCC, 64), block(64, 128), block(128, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                  nn.Dropout(0.4), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def main():
    files, y = build_dataset()
    idx_train, idx_test = train_test_split(np.arange(len(files)), test_size=0.2,
                                           stratify=y, random_state=SEED)

    print("Extracting MFCC features ...")
    clips = [load_clip(f) for f in files]
    X = np.stack([mfcc(c) for c in clips]).astype(np.float32)
    # one augmented copy of every training clip
    X_aug = np.stack([mfcc(augment(clips[i])) for i in idx_train]).astype(np.float32)

    X_train = np.concatenate([X[idx_train], X_aug]); y_train = np.concatenate([y[idx_train], y[idx_train]])
    X_test, y_test = X[idx_test], y[idx_test]

    # normalise each MFCC coefficient with training statistics
    mean = X_train.mean(axis=(0, 2), keepdims=True); std = X_train.std(axis=(0, 2), keepdims=True) + 1e-6
    X_train = (X_train - mean) / std; X_test = (X_test - mean) / std

    # ---------------------------------------- 3a. Baseline: MLP on mean MFCC
    mlp = MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=600, random_state=SEED)
    sc = StandardScaler().fit(X_train.mean(axis=2))
    mlp.fit(sc.transform(X_train.mean(axis=2)), y_train)
    mlp_pred = mlp.predict(sc.transform(X_test.mean(axis=2)))
    baseline = {"accuracy": accuracy_score(y_test, mlp_pred),
                "macro_f1": f1_score(y_test, mlp_pred, average="macro")}
    print(f"Baseline MLP  accuracy {baseline['accuracy']:.3f}  macro-F1 {baseline['macro_f1']:.3f}")

    # -------------------------------------------------- 3b. Train the CNN
    model = EmotionCNN()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = nn.CrossEntropyLoss()
    Xtr, ytr = torch.tensor(X_train), torch.tensor(y_train)
    Xte, yte = torch.tensor(X_test), torch.tensor(y_test)

    history = {"train_acc": [], "test_acc": [], "train_loss": []}
    best_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(Xtr)); correct, total_loss = 0, 0.0
        for i in range(0, len(Xtr), 32):
            b = perm[i:i + 32]
            out = model(Xtr[b]); loss = loss_fn(out, ytr[b])
            opt.zero_grad(); loss.backward(); opt.step()
            total_loss += loss.item() * len(b); correct += (out.argmax(1) == ytr[b]).sum().item()
        sched.step()
        model.eval()
        with torch.no_grad():
            test_acc = (model(Xte).argmax(1) == yte).float().mean().item()
        history["train_acc"].append(correct / len(Xtr))
        history["train_loss"].append(total_loss / len(Xtr))
        history["test_acc"].append(test_acc)
        best_acc = max(best_acc, test_acc)
        if epoch % 10 == 0:
            print(f"epoch {epoch:3d}  loss {history['train_loss'][-1]:.3f}  "
                  f"train acc {history['train_acc'][-1]:.3f}  test acc {test_acc:.3f}")

    # final evaluation uses the last epoch (no peeking at the best test score)
    model.eval()
    with torch.no_grad():
        pred = model(Xte).argmax(1).numpy()
    report = classification_report(y_test, pred, target_names=LABELS, output_dict=True)
    results = {
        "clips": len(files), "train_clips_with_aug": len(X_train), "test_clips": len(X_test),
        "cnn_accuracy": accuracy_score(y_test, pred), "cnn_macro_f1": f1_score(y_test, pred, average="macro"),
        "mlp_baseline": baseline, "per_class_f1": {k: report[k]["f1-score"] for k in LABELS},
        "epochs": EPOCHS,
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    print(classification_report(y_test, pred, target_names=LABELS, digits=3))
    torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std}, OUT / "emotion_cnn.pt")

    # --------------------------------------------------------- 4. Charts
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ep = range(1, EPOCHS + 1)
    ax.plot(ep, history["train_acc"], label="Training accuracy", color="#1f6f8b", lw=2)
    ax.plot(ep, history["test_acc"], label="Test accuracy", color="#e58f3a", lw=2)
    ax.set(xlabel="Epoch", ylabel="Accuracy", title="CNN Training Progress", ylim=(0, 1))
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "training_curve.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=LABELS,
                                            cmap="Blues", colorbar=False, ax=ax, xticks_rotation=45)
    ax.set_title("Confusion Matrix: Emotion CNN (test set)")
    fig.tight_layout(); fig.savefig(OUT / "confusion_matrix.png", dpi=200); plt.close(fig)

    # waveform + MFCC of one example clip
    ex = files[idx_test[0]]
    yy = load_clip(ex)
    fig, axs = plt.subplots(2, 1, figsize=(7, 4.6))
    librosa.display.waveshow(yy, sr=SR, ax=axs[0], color="#1f6f8b")
    axs[0].set(title=f"Waveform ({EMOTIONS[ex.name.split('-')[2]]} clip)", xlabel="")
    m = mfcc(yy)
    m = (m - m.mean(axis=1, keepdims=True)) / (m.std(axis=1, keepdims=True) + 1e-6)  # per-coefficient scale
    img = librosa.display.specshow(m, sr=SR, x_axis="time", ax=axs[1], cmap="magma")
    axs[1].set(title="40 MFCC coefficients (normalised per coefficient)", ylabel="MFCC index")
    fig.colorbar(img, ax=axs[1], format="%+.1f")
    fig.tight_layout(); fig.savefig(OUT / "waveform_mfcc.png", dpi=200); plt.close(fig)

    print(f"\nCNN test accuracy: {results['cnn_accuracy']:.3f}  (best epoch {best_acc:.3f})")


if __name__ == "__main__":
    main()
