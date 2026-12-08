# CodeAlpha – Task 2: Emotion Recognition from Speech

Recognises **8 emotions** (neutral, calm, happy, sad, angry, fearful, disgust, surprised) from short speech
clips using **MFCC features** and a **1D Convolutional Neural Network** in PyTorch.
Built during the CodeAlpha Machine Learning internship (20 Sep – 20 Oct 2026).

## Dataset
[RAVDESS](https://zenodo.org/records/1188976) speech audio: 1,440 clips, 24 actors, 8 emotions.
Download `Audio_Speech_Actors_01-24.zip` and extract it to `data/ravdess/` (folders `Actor_01` … `Actor_24`).

## Approach
1. Load each clip at 22,050 Hz, skip 0.5 s of silence, pad/trim to 3 s
2. Extract 40 MFCCs → a 40 × 130 matrix per clip
3. Augment training clips with light noise + random time shift (doubles the training set)
4. Train a 1D CNN: 3 conv blocks (Conv1D + BatchNorm + ReLU + MaxPool) → global average pool → dropout → 8 classes
5. Compare with an MLP baseline trained on mean MFCC values

## Results (288 test clips, stratified 80/20 split)

| Model | Accuracy | Macro F1 |
|---|---|---|
| MLP baseline (mean MFCC) | 69.4% | 0.682 |
| **1D CNN** | **85.1%** | **0.844** |

Best recognised: disgust and angry. Hardest: happy and neutral (confused with fearful and calm).
Note: the split is random, so actors appear in both train and test sets.

Charts in `outputs/`: training curve, confusion matrix, waveform + MFCC example.

## Run
```bash
pip install -r requirements.txt
python emotion_recognition.py
```
