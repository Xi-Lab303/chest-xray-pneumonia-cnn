"""Reproduce the educational chest X-ray CNN baseline. See README.md."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

CLASSES = ("NORMAL", "PNEUMONIA")
EXTENSIONS = {".jpg", ".jpeg", ".png"}
SEED = 42
IMAGE_SIZE = (150, 150)
TARGET_SENSITIVITY = 0.90
# A fixed operating-point grid, independent of validation and test labels.
THRESHOLDS = np.round(np.arange(0.30, 0.91, 0.05), 2)
REFERENCE_THRESHOLD = 0.50


def image_digest(path: Path) -> str:
    """Compare decoded native-resolution grayscale pixels, not JPEG metadata."""
    with Image.open(path) as image:
        gray = image.convert("L")
        return hashlib.sha256(f"{gray.width}x{gray.height}:".encode() + gray.tobytes()).hexdigest()


def index_images(root: Path, patient_file: Path | None = None):
    records, hashes, removed, indexed = {}, {}, [], set()
    mapping = {}
    if patient_file:
        with patient_file.open(newline="", encoding="utf-8-sig") as file:
            for item in csv.DictReader(file):
                path, ident = item["path"], item["patient_id"].strip()
                if not ident or path in mapping:
                    raise ValueError(f"Missing patient ID or repeated map row for {path}")
                mapping[path] = ident
    # Prefer retained test copies; only overlap checking sees these files before training.
    for partition in ("test", "train"):
        records[partition] = []
        for label, name in enumerate(CLASSES):
            folder = root / partition / name
            paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
            if not paths:
                raise ValueError(f"No supported images in {folder}")
            for path in paths:
                rel = path.relative_to(root).as_posix()
                indexed.add(rel)
                digest = image_digest(path)
                patient = mapping.get(rel)
                if patient_file and patient is None:
                    raise ValueError(f"Patient mapping does not cover {rel}")
                if digest in hashes:
                    old = hashes[digest]
                    if label != old["label"]:
                        raise ValueError(f"Duplicate pixels with conflicting labels: {rel}, {old['path']}")
                    if patient_file and patient != old["patient"]:
                        raise ValueError(f"Duplicate pixels with conflicting patient IDs: {rel}, {old['path']}")
                    removed.append({"excluded": rel, "retained": old["path"]})
                    continue
                row = {"path": rel, "label": label, "patient": patient, "digest": digest}
                records[partition].append(row)
                hashes[digest] = row
    if patient_file and set(mapping) != indexed:
        raise ValueError("Patient map must cover exactly the indexed training and test files.")
    if patient_file:
        test_patients = {row["patient"] for row in records["test"]}
        kept = []
        for row in records["train"]:
            if row["patient"] in test_patients:
                removed.append({"excluded": row["path"], "retained": "patient in exploratory test"})
            else:
                kept.append(row)
        records["train"] = kept
    return records, removed


def class_counts(rows):
    return {name: sum(row["label"] == idx for row in rows) for idx, name in enumerate(CLASSES)}


def partition_train(rows, grouped=False):
    y = np.array([row["label"] for row in rows])
    ix = np.arange(len(rows))
    if not grouped:
        a, b = train_test_split(ix, test_size=0.20, stratify=y, random_state=SEED)
    else:
        patient_ids = [row["patient"] for row in rows]
        candidates = [
            (a, b) for a, b in GroupShuffleSplit(
                n_splits=100, test_size=0.20, random_state=SEED
            ).split(ix, y, groups=patient_ids)
            if np.unique(y[a]).size == np.unique(y[b]).size == 2
        ]
        if not candidates:
            raise ValueError("No patient-disjoint split with both classes on both sides.")
        a, b = min(candidates, key=lambda pair: abs(len(pair[1])/len(y) - .20)
                   + abs(float(y[pair[1]].mean() - y.mean())))
    return [rows[i] for i in a], [rows[i] for i in b]


def evaluate(y, scores, threshold):
    y, scores = np.asarray(y), np.asarray(scores)
    if y.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Labels and finite model scores must align.")
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return {
        "threshold": float(threshold), "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "accuracy": float((tn + tp) / len(y)), "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp), "precision": tp / (tp + fp) if tp + fp else None,
    }


def select_threshold(y, scores, target=TARGET_SENSITIVITY):
    rows = [evaluate(y, scores, t) for t in THRESHOLDS]
    eligible = [r for r in rows if r["sensitivity"] >= target and r["specificity"] > 0]
    if not eligible:
        return None
    return max(eligible, key=lambda r: (r["specificity"], r["sensitivity"], r["threshold"]))


def scores_table(y, scores, threshold):
    return {
        **evaluate(y, scores, threshold),
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
    }


def dataset(tf, root, rows, train=False, batch_size=32):
    paths = [str(root / r["path"]) for r in rows]
    labels = [r["label"] for r in rows]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if train:
        ds = ds.shuffle(len(rows), seed=SEED, reshuffle_each_iteration=True)

    def decode(path, label):
        im = tf.io.decode_image(tf.io.read_file(path), channels=1, expand_animations=False)
        im.set_shape([None, None, 1])
        im = tf.image.resize(im, IMAGE_SIZE)
        return im, tf.cast(label, tf.float32)

    return ds.map(decode, num_parallel_calls=2).batch(batch_size).prefetch(1)


def model_for(tf):
    l = tf.keras.layers
    inputs = l.Input((*IMAGE_SIZE, 1))
    seq = [inputs, l.Rescaling(1 / 255)]
    for filters in (32, 64, 128):
        seq.extend((l.Conv2D(filters, 3, padding="same", activation="relu"), l.MaxPooling2D()))
    seq.extend((l.GlobalAveragePooling2D(), l.Dropout(.3), l.Dense(1, activation="sigmoid")))
    model = tf.keras.Sequential(seq, name="cnn_baseline")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(name="roc_auc")],
    )
    return model


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    if args.epochs < 1:
        raise ValueError("--epochs must be positive.")
    root, out = args.data.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    records, removed = index_images(root, args.patient_map)
    train, validation = partition_train(records["train"], bool(args.patient_map))
    test = records["test"]
    partitions = {"train": train, "validation": validation, "exploratory_test": test}
    for name, rows in partitions.items():
        if min(class_counts(rows).values()) == 0:
            raise ValueError(f"{name} must contain both classes after the overlap audit.")
    assert len({r["digest"] for rows in partitions.values() for r in rows}) == sum(
        len(rows) for rows in partitions.values()
    )
    audit = {
        "counts": {name: class_counts(rows) for name, rows in partitions.items()},
        "exact_decoded_grayscale_duplicates_checked": True,
        "patient_separation": "verified against supplied IDs" if args.patient_map else "unverified",
        "excluded_count": len(removed),
        "original_val_folder_used": False,
        "test_status": "exploratory; previously inspected",
        "split_seed": SEED,
    }
    write_json(out / "split_audit.json", audit)
    if removed:
        write_csv(out / "excluded_images.csv", removed)
    print(json.dumps(audit, indent=2))
    if args.audit_only:
        return

    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    train_ds, val_ds = dataset(tf, root, train, True), dataset(tf, root, validation)
    counts = class_counts(train)
    majority_label = int(counts["PNEUMONIA"] > counts["NORMAL"])
    class_weight = {i: len(train) / (2 * counts[name]) for i, name in enumerate(CLASSES)}
    trained = model_for(tf)
    best = out / "best.keras"
    training = trained.fit(
        train_ds, validation_data=val_ds, epochs=args.epochs, class_weight=class_weight,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(str(best), monitor="val_roc_auc", mode="max", save_best_only=True),
            tf.keras.callbacks.EarlyStopping(monitor="val_roc_auc", mode="max", patience=4),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=.5, patience=2, min_lr=1e-6),
            tf.keras.callbacks.CSVLogger(str(out / "history.csv")),
        ],
        verbose=2,
    )
    model = tf.keras.models.load_model(best)
    ys_val = [r["label"] for r in validation]
    val_scores = model.predict(val_ds, verbose=0).ravel()
    locked = select_threshold(ys_val, val_scores)
    threshold_record = {
        "chosen_on": "validation", "target_sensitivity": TARGET_SENSITIVITY,
        "candidate_grid": THRESHOLDS.tolist(), "requires_nonzero_specificity": True,
        "checkpoint": best.name, "validation_selected": locked,
        "threshold_status": "selected" if locked else "no eligible validation threshold",
        "reference_threshold": REFERENCE_THRESHOLD,
    }
    write_json(out / "threshold.json", threshold_record)
    threshold = locked["threshold"] if locked else REFERENCE_THRESHOLD
    test_ds = dataset(tf, root, test)
    ys_test = [r["label"] for r in test]
    test_scores = model.predict(test_ds, verbose=0).ravel()
    for name, y, scores in [("validation", ys_val, val_scores), ("exploratory_test", ys_test, test_scores)]:
        write_csv(out / f"{name}_predictions.csv", [
            {"row": i, "actual": int(label), "model_score": float(score), "prediction": int(score >= threshold)}
            for i, (label, score) in enumerate(zip(y, scores, strict=True))
        ])
    results = {
        "evaluation": "exploratory; prior work inspected this test set",
        "label_encoding": {"0": "NORMAL", "1": "PNEUMONIA"},
        "confusion_matrix_orientation": "rows=actual, columns=predicted; labels [NORMAL, PNEUMONIA]",
        "checkpoint_rule": "maximum validation ROC-AUC",
        "best_checkpoint_epoch": 1 + int(np.argmax(training.history["val_roc_auc"])),
        "epochs_requested": args.epochs, "epochs_completed": len(training.epoch),
        "operating_point": "validation-selected" if locked else "predeclared 0.50 reference; target not met",
        "selected_threshold": locked["threshold"] if locked else None,
        "image_size": IMAGE_SIZE, "class_weight": class_weight, "seed": SEED,
        "training_software": {"tensorflow": tf.__version__, "numpy": np.__version__},
        "validation": scores_table(ys_val, val_scores, threshold),
        "exploratory_test": scores_table(ys_test, test_scores, threshold),
        "exploratory_test_reference_threshold_0_50": evaluate(ys_test, test_scores, REFERENCE_THRESHOLD),
        "exploratory_test_constant_majority_accuracy": sum(i == majority_label for i in ys_test) / len(ys_test),
    }
    write_json(out / "metrics.json", results)
    print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="directory with train/ and test/ class folders")
    parser.add_argument("--output", type=Path, required=True, help="fresh, private results directory")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--patient-map", type=Path, help="optional verified CSV with path,patient_id columns")
    parser.add_argument("--audit-only", action="store_true", help="audit and split without training")
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be a fresh or empty directory.")
    if args.threads < 1:
        parser.error("--threads must be positive.")
    run(args)


if __name__ == "__main__":
    main()
