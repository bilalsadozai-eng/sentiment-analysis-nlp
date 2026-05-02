"""
Optional bonus: Bidirectional LSTM on raw strings (minimal manual preprocessing).

Install:
    pip install -r requirements-lstm.txt

Example:
    python src/lstm_bonus.py --limit 6000 --epochs 2 --batch_size 64

Expect several minutes on CPU; GPU accelerates noticeably.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import tensorflow as tf
from datasets import load_dataset
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split


def load_texts(limit: int | None) -> tuple[list[str], np.ndarray]:
    ds = load_dataset("imdb")
    full = pd.concat([ds["train"].to_pandas(), ds["test"].to_pandas()], ignore_index=True)
    full = full.sample(frac=1.0, random_state=21).reset_index(drop=True)
    texts = full["text"].astype(str).tolist()
    labels = full["label"].to_numpy(dtype=np.float32)

    if limit is not None and limit < len(texts):
        texts = texts[:limit]
        labels = labels[:limit]
    return texts, labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=8000, help="How many labeled reviews to train on.")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=96)
    parser.add_argument("--max_tokens", type=int, default=500, help="Truncate/pad vocabulary indices.")
    parser.add_argument("--vocab_cap", type=int, default=15000)
    args = parser.parse_args()

    os.makedirs("outputs", exist_ok=True)

    texts, y = load_texts(args.limit)
    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        y,
        test_size=0.2,
        stratify=y,
        random_state=101,
    )

    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=args.vocab_cap,
        output_sequence_length=args.max_tokens,
    )
    train_ds = tf.data.Dataset.from_tensor_slices(x_train)
    vectorizer.adapt(train_ds.batch(1024))

    vocab_words = vectorizer.vocabulary_size()
    embed_dim = 96

    string_in = tf.keras.Input(shape=(), dtype=tf.string)
    x = vectorizer(string_in)
    x = tf.keras.layers.Embedding(input_dim=vocab_words, output_dim=embed_dim)(x)
    x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(88, dropout=0.22))(x)
    probs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs=string_in, outputs=probs)

    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])

    x_train_tf = tf.constant(x_train)
    x_test_tf = tf.constant(x_test)

    ckpt = tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join("outputs", "lstm_bonus_best.keras"),
        save_best_only=True,
        monitor="val_accuracy",
        mode="max",
    )

    history = model.fit(
        x_train_tf,
        y_train,
        validation_split=0.12,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[
            ckpt,
            tf.keras.callbacks.EarlyStopping(patience=1, restore_best_weights=True, monitor="val_accuracy"),
        ],
        verbose=1,
    )

    loss, acc = model.evaluate(x_test_tf, y_test, verbose=0)
    preds = model.predict(x_test_tf, batch_size=args.batch_size, verbose=0).reshape(-1)
    y_hat = (preds >= 0.5).astype(int)

    print("\n[Hold-out] Loss {:.5f}  Accuracy {:.4f}".format(loss, acc))
    print(classification_report(y_test.astype(int), y_hat.astype(int), digits=4))

    curve = pd.DataFrame(history.history)
    curve.to_csv(os.path.join("outputs", "lstm_training_history.csv"), index=False)


if __name__ == "__main__":
    main()
