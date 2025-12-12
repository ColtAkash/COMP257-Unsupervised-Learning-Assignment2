from sklearn.datasets import fetch_olivetti_faces
import matplotlib.pyplot as plt

olivetti_faces = fetch_olivetti_faces(shuffle=True, random_state=42)
X_Akash = olivetti_faces.data
y_Akash = olivetti_faces.target
images = olivetti_faces.images

# Display sample images
fig, axes = plt.subplots(2, 5, figsize=(10, 5))
for i, ax in enumerate(axes.flat):
    ax.imshow(images[i], cmap='gray')
    ax.set_title(f"Label: {y_Akash[i]}")
    ax.axis("off")
plt.tight_layout()
plt.suptitle("Sample Olivetti Faces")
plt.show()

from sklearn.model_selection import train_test_split
from collections import Counter
import numpy as np

# Step 1: train+val (90%) vs test (10%)
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X_Akash, y_Akash, test_size=0.1, random_state=42, stratify=y_Akash)

# Step 2: train (80%) vs validation (10%)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.111111, random_state=42, stratify=y_train_val)

# Plot class distributions
classes = np.arange(40)
train_counts = np.array([Counter(y_train)[c] for c in classes])
val_counts = np.array([Counter(y_val)[c] for c in classes])
test_counts = np.array([Counter(y_test)[c] for c in classes])

plt.figure(figsize=(12, 6))
plt.plot(classes, train_counts, marker='o', label="Train")
plt.plot(classes, val_counts, marker='s', label="Validation")
plt.plot(classes, test_counts, marker='^', label="Test")
plt.xlabel("Person ID")
plt.ylabel("Number of images")
plt.title("Class distribution (Stratified Sampling)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.show()

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# PCA retaining 99% variance
pca = PCA(n_components=0.99, svd_solver='full', random_state=42)
X_train_pca = pca.fit_transform(X_train_scaled)
X_val_pca = pca.transform(X_val_scaled)
X_test_pca = pca.transform(X_test_scaled)

print("Original features:", X_train.shape[1])
print("Reduced features after PCA:", X_train_pca.shape[1])

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

cluster_range = range(10, 50, 1)  # 10,20,30,40,50
silhouette_scores = []

for k in cluster_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
    labels = kmeans.fit_predict(X_train_pca)
    score = silhouette_score(X_train_pca, labels) if len(set(labels))>1 else -1
    silhouette_scores.append(score)
    print(f"k={k}, Silhouette score={score:.4f}")


optimal_k = cluster_range[np.argmax(silhouette_scores)]
print(f"Optimal number of clusters: {optimal_k}")

# Plot silhouette scores vs number of clusters
plt.figure(figsize=(10, 5))
plt.plot(cluster_range, silhouette_scores, marker='o', linestyle='-')
plt.axvline(optimal_k, color='red', linestyle='--', label=f"Optimal k={optimal_k}")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Scores for Different K-Means Clusters")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

def plot_cluster_samples(cluster_labels, X_images, cluster_num, n_samples=5):
    indices = np.where(cluster_labels == cluster_num)[0]
    selected_indices = np.random.choice(indices, min(n_samples, len(indices)), replace=False)
    plt.figure(figsize=(15, 3))
    for i, idx in enumerate(selected_indices):
        plt.subplot(1, n_samples, i+1)
        plt.imshow(X_images[idx].reshape(64,64), cmap='gray')
        plt.axis('off')
    plt.suptitle(f"Sample Images from K-Means Cluster {cluster_num}")
    plt.show()

# Visualize first 3 clusters
kmeans_optimal = KMeans(n_clusters=optimal_k, random_state=42, n_init='auto')
cluster_labels = kmeans_optimal.fit_predict(X_train_pca)
for cluster_num in range(min(3, optimal_k)):
    plot_cluster_samples(cluster_labels, X_train, cluster_num)

from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score

clf = SVC(kernel='linear', random_state=42)
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(clf, X_train_pca, y_train, cv=kf, scoring='accuracy')
print("CV scores:", cv_scores)
print("Mean CV accuracy:", cv_scores.mean())

# Train on full training set and evaluate validation
clf.fit(X_train_pca, y_train)
y_val_pred = clf.predict(X_val_pca)
val_accuracy = accuracy_score(y_val, y_val_pred)
print("Validation accuracy:", val_accuracy)

X_train_reduced = kmeans_optimal.transform(X_train_pca)
X_val_reduced = kmeans_optimal.transform(X_val_pca)
X_test_reduced = kmeans_optimal.transform(X_test_pca)

clf_kmeans = SVC(kernel='linear', random_state=42)
clf_kmeans.fit(X_train_reduced, y_train)
y_val_kmeans_pred = clf_kmeans.predict(X_val_reduced)
val_kmeans_accuracy = accuracy_score(y_val, y_val_kmeans_pred)
print("Validation accuracy (K-Means reduced):", val_kmeans_accuracy)

from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

X_dbscan = X_train_pca
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_dbscan)

eps_range = np.arange(10, 18, 1)
min_samples_range = range(3, 8)  

best_labels = None
best_eps = None
best_min_samples = None
max_clusters = 0

for eps in eps_range:
    for min_samples in min_samples_range:
        db = DBSCAN(eps=eps, min_samples=min_samples, metric='euclidean')
        labels = db.fit_predict(X_scaled)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = np.sum(labels == -1)
        print(f"eps={eps}, min_samples={min_samples} -> Clusters: {n_clusters}, Noise: {n_noise}")
        
        if n_clusters > max_clusters:
            max_clusters = n_clusters
            best_labels = labels
            best_eps = eps
            best_min_samples = min_samples

print(f"\nBest DBSCAN params: eps={best_eps}, min_samples={best_min_samples}, clusters={max_clusters}")


def plot_dbscan_clusters(labels, X_images, n_samples=5):
    unique_clusters = np.unique(labels)
    cluster_ids = [c for c in unique_clusters if c != -1]  # exclude noise

    fig, axes = plt.subplots(len(cluster_ids), n_samples, figsize=(n_samples*2, len(cluster_ids)*2))
    if len(cluster_ids) == 1:
        axes = np.expand_dims(axes, 0)  # ensure 2D axes if only one cluster

    for row, cluster_num in enumerate(cluster_ids):
        indices = np.where(labels == cluster_num)[0]
        selected_indices = np.random.choice(indices, min(n_samples, len(indices)), replace=False)
        
        for col in range(n_samples):
            ax = axes[row, col]
            if col < len(selected_indices):
                idx = selected_indices[col]
                ax.imshow(X_images[idx].reshape(64, 64), cmap='gray')
            ax.axis('off')
            if col == 0:
                ax.set_ylabel(f"Cluster {cluster_num}", rotation=0, labelpad=30, fontsize=12, va='center')

    plt.suptitle(f"Olivetti Faces: DBSCAN Clusters (eps={best_eps}, min_samples={best_min_samples})", fontsize=16)
    plt.tight_layout()
    plt.show()

if best_labels is not None:
    plot_dbscan_clusters(best_labels, X_train, n_samples=5)
else:
    print("No clusters found with the selected DBSCAN parameters.")
    
from sklearn.decomposition import PCA

pca_2d = PCA(n_components=2)
X_2d = pca_2d.fit_transform(X_scaled)

plt.figure(figsize=(8, 6))
unique_labels = np.unique(best_labels)
colors = plt.cm.get_cmap('tab20', len(unique_labels))

for label in unique_labels:
    idx = best_labels == label
    plt.scatter(X_2d[idx, 0], X_2d[idx, 1], 
                label=f"Cluster {label}", alpha=0.6)

plt.legend()
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.title(f"DBSCAN Clusters Visualization (eps={best_eps}, min_samples={best_min_samples})")
plt.show()
