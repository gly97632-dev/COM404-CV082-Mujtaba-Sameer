"""Weather recognition: handcrafted SVM versus an ImageNet-initialized CNN.
Original AI-assisted implementation. No external project code is copied.
"""
import argparse
import hashlib
import json
import csv
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
LABELS = ["cloudy", "rain", "shine", "sunrise"]
FOLDERS = ["cloud", "rain", "shine", "sunrise"]
SIDE = 96
SEED = 82

def read_images(path):
    images, labels, names = [], [], []
    seen = set()
    duplicates = 0
    counts = [0] * len(LABELS)
    for index, folder in enumerate(FOLDERS):
        for f in sorted((path / folder).glob("*")):
            if f.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            bgr = cv2.imread(str(f))
            if bgr is None:
                raise ValueError(f"Unreadable image: {f}")
            rgb = cv2.cvtColor(cv2.resize(bgr, (SIDE, SIDE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            counts[index] += 1
            key = hashlib.sha256(rgb.tobytes()).hexdigest()
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            images.append(rgb)
            labels.append(index)
            names.append(f"{folder}/{f.name}")
    return np.array(images), np.array(labels), names, counts, duplicates

def normalized_hist(arr, bins, upper):
    h = np.histogram(arr, bins=bins, range=(0, upper))[0]
    return h / max(h.sum(), 1)

def describe(rgb):
    # Global HSV histograms: hue, saturation, value.
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    color = np.concatenate([normalized_hist(hsv[:, :, k], 16, limit)
                            for k, limit in enumerate([180, 256, 256])])
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Contrast: spread, percentile range and average gradient strength.
    contrast = np.array([gray.std(), np.percentile(gray, 90)-np.percentile(gray, 10),
                         np.abs(np.diff(gray, axis=0)).mean(),
                         np.abs(np.diff(gray, axis=1)).mean()]) / 255
    # Uniform 8-neighbour LBP: count ones for <=2 transitions, else bin 9.
    center = gray[1:-1, 1:-1]
    shifted = [gray[:-2,:-2],gray[:-2,1:-1],gray[:-2,2:],gray[1:-1,2:],
               gray[2:,2:],gray[2:,1:-1],gray[2:,:-2],gray[1:-1,:-2]]
    bits = np.stack([n >= center for n in shifted], axis=-1)
    transitions = np.count_nonzero(bits != np.roll(bits, 1, axis=-1), axis=-1)
    codes = np.where(transitions <= 2, bits.sum(axis=-1), 9)
    # Four spatial cells retain coarse information about sky/ground texture.
    lbp = np.concatenate([normalized_hist(cell, 10, 10) for row in np.array_split(codes,2,axis=0)
                          for cell in np.array_split(row,2,axis=1)])
    return np.concatenate([color, contrast, lbp])

def svm_experiment(features, labels, train, val, test):
    # Select regularization on validation only.
    best = None
    for c in (1, 5, 20):
        model = make_pipeline(StandardScaler(), SVC(C=c, gamma="scale", kernel="rbf"))
        model.fit(features[train], labels[train])
        score = accuracy_score(labels[val], model.predict(features[val]))
        if best is None or score > best[0]:
            best = (score, c, model)
    _, c, model = best
    xs, ys = features[test], labels[test]
    predictions = model.predict(xs)
    base = accuracy_score(ys, predictions)
    rng = np.random.default_rng(SEED)
    importance = {}
    # Joint permutation of each feature family preserves its internal correlation.
    for key, part in [("Colour", slice(0,48)), ("Contrast", slice(48,52)), ("LBP", slice(52,92))]:
        drops = []
        for _ in range(20):
            changed = xs.copy()
            changed[:, part] = xs[rng.permutation(len(xs)), part]
            drops.append(float(base - accuracy_score(ys, model.predict(changed))))
        importance[key] = {"mean_drop": float(np.mean(drops)), "std": float(np.std(drops))}
    return predictions, c, float(best[0]), importance

def cnn_experiment(images, labels, train, val, test, weights):
    import tensorflow as tf
    from tensorflow import keras
    keras.utils.set_random_seed(SEED)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    if weights == "imagenet":
        # Use the identical official no-top 128-resolution checkpoint that
        # was used in this experiment; its convolutional weights support 96px input.
        weights = keras.utils.get_file(
            "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_128_no_top.h5",
            origin="https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v2/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_128_no_top.h5",
            file_hash="31150c34687a0e3f78a2bd0a8009ac321b966d10f3b184be4ff34c752f9dbe7f",
            hash_algorithm="sha256")
    base = keras.applications.MobileNetV2(input_shape=(SIDE,SIDE,3), include_top=False, weights=weights)
    # Cache the early feature maps for speed. Train the suffix of MobileNetV2.
    pivot = base.get_layer("block_15_add").output
    trunk = keras.Model(base.input, pivot)
    tail = keras.Model(pivot, base.output)
    trunk.trainable = False
    processed = images.astype(np.float32)/127.5 - 1
    cached = trunk.predict(processed, batch_size=32, verbose=0)
    tail.trainable = False
    inp = keras.Input(shape=cached.shape[1:])
    x = tail(inp, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(.2)(x)
    out = keras.layers.Dense(4, activation="softmax")(x)
    model = keras.Model(inp, out)
    loss = "sparse_categorical_crossentropy"
    model.compile(optimizer=keras.optimizers.Adam(.001), loss=loss, metrics=["accuracy"])
    warm = model.fit(cached[train], labels[train], validation_data=(cached[val], labels[val]),
                     epochs=5, batch_size=32, verbose=2)
    tail.trainable = True
    for layer in tail.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(.00015), loss=loss, metrics=["accuracy"])
    fine = model.fit(cached[train], labels[train], validation_data=(cached[val], labels[val]),
                     epochs=7, batch_size=32, verbose=2,
                     callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)])
    pred = model.predict(cached[test], verbose=0).argmax(axis=1)
    return pred, {"warmup": warm.history, "fine_tune": fine.history}

def make_plots(images, labels, names, test, ps, pc, importance):
    fig, axes = plt.subplots(1,2,figsize=(8.5,3.8), layout="constrained")
    for ax, title, pred in zip(axes, ["Handcrafted SVM", "Fine-tuned CNN"], [ps,pc]):
        cm = confusion_matrix(labels[test], pred, labels=np.arange(4))
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(1,cm.max()))
        ax.set(xticks=range(4), yticks=range(4), xticklabels=LABELS, yticklabels=LABELS,
               xlabel="Predicted", ylabel="Actual", title=title)
        for i in range(4):
            for j in range(4):
                ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j] > cm.max()*.55 else "#223344")
    fig.savefig(OUT/"confusion_matrices.png",dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5,2.7),layout="constrained")
    keys=list(importance); avg=[100*importance[k]["mean_drop"] for k in keys]
    std=[100*importance[k]["std"] for k in keys]
    ax.barh(keys, avg,xerr=std,color=["#367590","#E1AA58","#6E9F91"],capsize=3)
    ax.axvline(0,color="#333333",lw=.8)
    ax.set(xlabel="Test accuracy drop (percentage points)",title="SVM: grouped permutation importance")
    fig.savefig(OUT/"feature_importance.png",dpi=150);plt.close(fig)
    wrong=np.flatnonzero((ps!=labels[test]) | (pc!=labels[test]))
    # Prefer errors on which the classifiers disagree, ordered by manifest index.
    ranked=sorted(wrong,key=lambda i: (ps[i]==pc[i],i))[:6]
    fig, axes=plt.subplots(2,3,figsize=(8.5,5.2),layout="constrained")
    for ax in axes.flat: ax.axis("off")
    for ax, i in zip(axes.flat,ranked):
        idx=test[i]; ax.imshow(images[idx])
        ax.set_title(f"True: {LABELS[labels[idx]]}\nSVM: {LABELS[ps[i]]} | CNN: {LABELS[pc[i]]}",fontsize=9)
    fig.savefig(OUT/"example_errors.png",dpi=130);plt.close(fig)
    fig, axes=plt.subplots(1,3,figsize=(8.5,2.65),layout="constrained")
    for ax in axes.flat: ax.axis("off")
    for ax,i in zip(axes.flat,ranked[:3]):
        ax.imshow(images[test[i]])
        ax.set_title(f"True: {LABELS[labels[test[i]]]}\nSVM: {LABELS[ps[i]]} | CNN: {LABELS[pc[i]]}",fontsize=11)
    fig.savefig(OUT/"error_strip.png",dpi=135);plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=HERE/"data")
    p.add_argument("--weights",default="imagenet")
    args=p.parse_args()
    OUT.mkdir(exist_ok=True)
    images, labels, names, counts, duplicates=read_images(args.data)
    print("Class counts:",counts,"Exact resized duplicates removed:",duplicates,flush=True)
    train, temp=train_test_split(np.arange(len(labels)),test_size=.30,stratify=labels,random_state=SEED)
    val,test=train_test_split(temp,test_size=.5,stratify=labels[temp],random_state=SEED)
    features=np.stack([describe(im) for im in images])
    ps,c,v,importance=svm_experiment(features,labels,train,val,test)
    print("SVM",accuracy_score(labels[test],ps),"C",c,flush=True)
    pc,history=cnn_experiment(images,labels,train,val,test,args.weights)
    print("CNN",accuracy_score(labels[test],pc),flush=True)
    result={"classes":LABELS,"source_counts":counts,"duplicates_removed":duplicates,
            "split":{"train":len(train),"validation":len(val),"test":len(test)},
            "split_seed":SEED,"svm_c":c,"svm_validation_accuracy":v,
            "svm_accuracy":float(accuracy_score(labels[test],ps)),
            "cnn_accuracy":float(accuracy_score(labels[test],pc)),
            "svm_confusion":confusion_matrix(labels[test],ps,labels=np.arange(4)).tolist(),
            "cnn_confusion":confusion_matrix(labels[test],pc,labels=np.arange(4)).tolist(),
            "feature_importance":importance,"training_history":history}
    (OUT/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    with open(OUT/"split.csv","w",newline="") as f:
        writer=csv.writer(f);writer.writerow(["file","split","label","SVM_prediction","CNN_prediction"])
        for split,indices in [("train",train),("validation",val),("test",test)]:
            for i,idx in enumerate(indices):
                writer.writerow([names[idx],split,LABELS[labels[idx]],LABELS[ps[i]] if split=="test" else "",LABELS[pc[i]] if split=="test" else ""])
    make_plots(images,labels,names,test,ps,pc,importance)
if __name__=="__main__":
    main()
