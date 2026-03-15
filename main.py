
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

print("=" * 55)
print("   IMAGE CLASSIFICATION PROJECT - MNIST Digits")
print("=" * 55)



print("\n[1/6] Data loading...")

digits = load_digits()

X = digits.data          
y = digits.target        

print(f"  Total images   : {X.shape[0]}")
print(f"  Features/Image : {X.shape[1]}  (8x8 pixels)")
print(f"  Classes        : {np.unique(y)}  (digits 0-9)")


print("\n[2/6] Data exploring...")

df = pd.DataFrame(X, columns=[f"pixel_{i}" for i in range(64)])
df['label'] = y

print(f"\n  DataFrame shape : {df.shape}")
print(f"\n  Pehli 3 rows:\n{df[['pixel_0','pixel_1','pixel_2','label']].head(3)}")
print(f"\n  Class distribution:\n{df['label'].value_counts().sort_index().to_string()}")



print("\n[3/6] Data visualizing...")

fig = plt.figure(figsize=(16, 10))
fig.suptitle("Image Classification — Data Exploration", fontsize=16, fontweight='bold', y=0.98)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)


ax_imgs = fig.add_subplot(gs[0, :2])
ax_imgs.axis('off')
ax_imgs.set_title("Sample Images ( one digit have two example)", fontsize=11, pad=8)
for i in range(10):
    for j in range(2):
        idx = np.where(y == i)[0][j]
        inner_ax = fig.add_axes([0.05 + i * 0.088, 0.56 - j * 0.13, 0.075, 0.10])
        inner_ax.imshow(digits.images[idx], cmap='gray_r')
        inner_ax.set_title(str(i), fontsize=8)
        inner_ax.axis('off')


ax_bar = fig.add_subplot(gs[0, 2])
counts = df['label'].value_counts().sort_index()
bars = ax_bar.bar(counts.index, counts.values, color=plt.cm.tab10(np.linspace(0, 1, 10)), edgecolor='white')
ax_bar.set_title("Class Distribution", fontsize=11)
ax_bar.set_xlabel("Digit (0–9)")
ax_bar.set_ylabel("Count")
ax_bar.set_xticks(range(10))
for bar, val in zip(bars, counts.values):
    ax_bar.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                str(val), ha='center', va='bottom', fontsize=8)


ax_avg = fig.add_subplot(gs[1, 0])
avg_images = np.array([digits.images[y == i].mean(axis=0) for i in range(10)])
grid_img = np.block([[avg_images[i] for i in range(5)],
                     [avg_images[i] for i in range(5, 10)]])
ax_avg.imshow(grid_img, cmap='hot')
ax_avg.set_title("Average Image per Digit\n(0-4 top row, 5-9 bottom row)", fontsize=11)
ax_avg.axis('off')


ax_hist = fig.add_subplot(gs[1, 1])
ax_hist.hist(X.flatten(), bins=17, color='steelblue', edgecolor='white', alpha=0.85)
ax_hist.set_title("Pixel Intensity Distribution", fontsize=11)
ax_hist.set_xlabel("Pixel Value (0–16)")
ax_hist.set_ylabel("Frequency")

ax_corr = fig.add_subplot(gs[1, 2])
corr = df.iloc[:, :20].corr()
im = ax_corr.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')
ax_corr.set_title("Pixel Correlation (pehle 20 pixels)", fontsize=11)
ax_corr.set_xticks([]); ax_corr.set_yticks([])
plt.colorbar(im, ax=ax_corr, fraction=0.046, pad=0.04)

plt.savefig("01_data_exploration.png", dpi=150, bbox_inches='tight')
plt.show()
print("  Saved: 01_data_exploration.png")



print("\n[4/6] Preprocessing ho rahi hai...")


X_norm = X / 16.0
print(f"  Normalization : pixel range {X.min():.0f}-{X.max():.0f}  →  {X_norm.min():.2f}-{X_norm.max():.2f}")


X_train, X_test, y_train, y_test = train_test_split(
    X_norm, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print(f"  Training set  : {X_train.shape[0]} samples")
print(f"  Testing set   : {X_test.shape[0]} samples")



print("\n[5/6] Models training...")

models = {
    "SVM (RBF)"     : SVC(kernel='rbf', C=10, gamma=0.001, probability=True, random_state=42),
    "KNN (k=5)"     : KNeighborsClassifier(n_neighbors=5),
    "Random Forest" : RandomForestClassifier(n_estimators=100, random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = {"model": model, "y_pred": y_pred, "accuracy": acc}
    print(f"  {name:<20} Accuracy: {acc*100:.2f}%")


best_name = max(results, key=lambda k: results[k]["accuracy"])
best_model = results[best_name]["model"]
best_pred  = results[best_name]["y_pred"]
print(f"\n  Best model: {best_name}  ({results[best_name]['accuracy']*100:.2f}%)")



print("\n[6/6] Results visualization...")

fig2, axes = plt.subplots(1, 3, figsize=(18, 5))
fig2.suptitle(f"Model Evaluation — Best: {best_name}", fontsize=14, fontweight='bold')

ax1 = axes[0]
names  = list(results.keys())
accs   = [results[n]["accuracy"] * 100 for n in names]
colors = ['#2ecc71' if n == best_name else '#3498db' for n in names]
bars2  = ax1.bar(names, accs, color=colors, edgecolor='white', width=0.5)
ax1.set_ylim(90, 101)
ax1.set_ylabel("Accuracy (%)")
ax1.set_title("Model Comparison")
for bar, val in zip(bars2, accs):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
             f"{val:.2f}%", ha='center', va='bottom', fontsize=10, fontweight='bold')


ax2 = axes[1]
cm = confusion_matrix(y_test, best_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=digits.target_names)
disp.plot(ax=ax2, cmap='Blues', colorbar=False)
ax2.set_title(f"Confusion Matrix\n({best_name})")


ax3 = axes[2]
ax3.axis('off')
ax3.set_title("Sample Predictions", fontsize=11)
wrong_idx = np.where(best_pred != y_test)[0][:5]
correct_idx = np.where(best_pred == y_test)[0][:5]

for col, idx in enumerate(list(correct_idx) + list(wrong_idx)):
    inner = fig2.add_axes([0.67 + col * 0.058, 0.55, 0.05, 0.10]) if col < 5 else \
            fig2.add_axes([0.67 + (col-5) * 0.058, 0.32, 0.05, 0.10])
    inner.imshow(X_test[idx].reshape(8, 8), cmap='gray_r')
    color = 'green' if best_pred[idx] == y_test[idx] else 'red'
    inner.set_title(f"P:{best_pred[idx]}\nA:{y_test[idx]}", fontsize=7, color=color)
    inner.axis('off')

fig2.text(0.69, 0.67, "Correct ✓", fontsize=9, color='green')
fig2.text(0.69, 0.44, "Wrong ✗",   fontsize=9, color='red')

plt.tight_layout()
plt.savefig("02_model_evaluation.png", dpi=150, bbox_inches='tight')
plt.show()
print("  Saved: 02_model_evaluation.png")


print(f"\n  Classification Report ({best_name}):")
print("  " + "-" * 50)
print(classification_report(y_test, best_pred,
      target_names=[str(i) for i in range(10)]))



print("\n" + "=" * 55)
print("  LIVE PREDICTION — 5 random test images")
print("=" * 55)

np.random.seed(7)
sample_indices = np.random.choice(len(X_test), 5, replace=False)

fig3, axes3 = plt.subplots(1, 5, figsize=(12, 3))
fig3.suptitle("Live Predictions", fontsize=13, fontweight='bold')

for i, idx in enumerate(sample_indices):
    pred  = best_model.predict(X_test[idx].reshape(1, -1))[0]
    proba = best_model.predict_proba(X_test[idx].reshape(1, -1))[0]
    conf  = proba[pred] * 100
    actual = y_test[idx]
    correct = pred == actual

    axes3[i].imshow(X_test[idx].reshape(8, 8), cmap='gray_r')
    color = '#27ae60' if correct else '#e74c3c'
    mark  = "✓" if correct else "✗"
    axes3[i].set_title(
        f"Pred: {pred} {mark}\nActual: {actual}\nConf: {conf:.1f}%",
        fontsize=9, color=color, fontweight='bold'
    )
    axes3[i].axis('off')
    print(f"  Image {i+1}: Predicted={pred}  Actual={actual}  "
          f"Confidence={conf:.1f}%  {'✓ Correct' if correct else '✗ Wrong'}")

plt.tight_layout()
plt.savefig("03_live_predictions.png", dpi=150, bbox_inches='tight')
plt.show()
print("\n  Saved: 03_live_predictions.png")

print("\n" + "=" * 55)
print("  PROJECT COMPLETE!")
print(f"  Best Model : {best_name}")
print(f"  Accuracy   : {results[best_name]['accuracy']*100:.2f}%")
print("  3 plots saved successfully.")
print("=" * 55)