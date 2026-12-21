# Model Guide — How This Project Works

This document explains, step by step, every piece of code in `Question1.ipynb`
(Isoko Supermarket customer segmentation) and `Question2.ipynb` (Rwandan health
centres). It also answers the three big questions:

1. **How does the "model" actually work?**
2. **How can we still predict accurately when someone brings *other* types of
   information?**
3. **How do we know the accuracy of these models?**

---

## TL;DR (read this first)

This project uses **unsupervised learning**. That is the single most important
fact for understanding everything below.

- There is **no label / target column** (nobody told the computer "this customer
  is a rich loyalist"). The algorithms only look at the input features and group
  similar rows together.
- Therefore there is **no "accuracy" in the classification sense** (no
  `accuracy_score`, no train/test split, no predicted-vs-true table). Instead we
  measure **how good the grouping is** using *internal* metrics such as
  **silhouette score**, **inertia (elbow)**, **Adjusted Rand Index (ARI)** and
  **explained variance (PCA)**.
- The "model" is really three things bundled together:
  1. a **scaler** (`StandardScaler`) that puts all features on the same scale,
  2. a **clusterer** (`KMeans`) that assigns each row to a group,
  3. optionally a **PCA** that compresses features for visualization.
- To "predict" a new record, you **re-use the exact same scaler and KMeans**:
  `cluster = kmeans.predict(scaler.transform(new_row))`. The new row must have the
  **same feature columns, in the same order, with the same units**.
- If someone brings **new types of information** (categorical columns, text, new
  measurements), you cannot just feed it in blindly. You must extend the
  preprocessing (encode / impute / engineer features), **retrain** the scaler +
  model on the new feature set, and then reuse that combined *pipeline*. Details
  in [Section 6](#6-how-to-predict-on-new--other-types-of-information).

---

## 1. The two datasets

### 1.1 `isoko_customers.csv` (Question 1)

Supermarket loyalty-programme records. 305 rows × 10 columns.

| Column | Meaning | Type |
|---|---|---|
| `CustomerID` | Customer code | identifier (not a feature) |
| `Gender` | Female / Male | categorical |
| `Age` | Age in years | numeric |
| `District` | Gasabo / Kicukiro / Nyarugenge | categorical |
| `MonthlyIncome_RWF` | Estimated monthly income | numeric |
| `VisitsPerMonth` | Shop visits per month | numeric |
| `AvgBasket_RWF` | Average amount spent per visit | numeric |
| `MoMoPayment_Percent` | Share of payments by Mobile Money (%) | numeric |
| `Distance_km` | Home-to-shop distance | numeric |
| `Membership_Months` | Months since joining loyalty programme | numeric |

### 1.2 `health_centres_rwanda.csv` (Question 2)

Simulated health-centre capacity data. 200 rows × 5 numeric features:
`Beds`, `Staff`, `PatientsPerDay`, `DistanceToKigali_km`, `EquipmentScore`.

> Note: `Question2.ipynb` actually *generates* this file at runtime with
> `np.random.default_rng(42)`, then clusters it. The seed `42` makes the
> "random" data reproducible.

---

## 2. Big picture: what "unsupervised" means and why there is no accuracy

Picture two kinds of machine learning:

| | Supervised | Unsupervised (this project) |
|---|---|---|
| Data | features **+ answer** (label) | features **only** |
| Goal | predict the answer | discover structure / groups |
| Example | "is this email spam?" | "what natural groups exist?" |
| Evaluation | accuracy, precision, recall, F1 | silhouette, inertia, ARI, explained variance |
| Can we say "90% accurate"? | yes | **no** — there is no ground truth |

The algorithms here are **descriptive**, not **predictive-with-labels**. They
answer *"which rows look alike?"*. You can still assign a **new** row to a
group, but you cannot say whether that assignment is "correct" in an absolute
sense — only whether it is *consistent with the groups we found*.

This is why, later, "accuracy" is replaced by "quality of the clustering" and
"stability of the clustering".

---

## 3. Question 1 — cell-by-cell walkthrough

Below, `### CELL n` matches the cell indices in `Question1.ipynb`.

### CELL 3 — Load the data

```python
import pandas as pd, numpy as np
df = pd.read_csv('isoko_customers.csv') if False else pd.read_csv('/home/songa/Documents/CLASS/ML/CAT/isoko_customers.csv')
print('Shape:', df.shape)
print('Rows:', df.shape[0], 'Columns:', df.shape[1])
```

- `import pandas as pd, numpy as np` — pandas handles tables (DataFrames),
  numpy handles arrays/math.
- `pd.read_csv(...)` loads the CSV into a DataFrame `df`.
- The `if False ... else ...` is a leftover toggle: it ignores the relative path
  and uses the **absolute** path. In practice this should point to
  `notebooks/isoko_customers.csv`; a brittle absolute path is a common source of
  "file not found" errors. Prefer `pd.read_csv('notebooks/isoko_customers.csv')`.
- `df.shape` → `(305, 10)` means 305 rows, 10 columns.
- `df.shape[0]` is rows, `df.shape[1]` is columns.

### CELL 5 — Explore structure and quality

```python
print(df.info())
print(df.describe(include='all'))
print('Missing values:')
print(df.isna().sum())
print('Duplicate CustomerID:', df['CustomerID'].duplicated().sum())
```

- `df.info()` — column names, non-null counts, and dtypes. It reveals the
  missing values immediately.
- `df.describe(include='all')` — count, mean, std, min, quartiles, max for
  numeric columns and count/unique/top/freq for text columns. This is how you
  spot skew and outliers (e.g. income mean ≫ median ⇒ right-skewed).
- `df.isna().sum()` — counts missing per column. The report found: `Age` 6,
  `MonthlyIncome_RWF` 8, `Distance_km` 5 missing.
- `df['CustomerID'].duplicated().sum()` — counts repeated IDs (report: 5), i.e.
  the same customer appearing more than once.

**Two patterns observed:** income and basket spend are right-skewed (a few big
spenders), and visits-per-month tends to fall as distance rises.

### CELL 6 — Distribution plots

```python
import matplotlib.pyplot as plt
num_cols = ['Age','MonthlyIncome_RWF','VisitsPerMonth','AvgBasket_RWF',
            'MoMoPayment_Percent','Distance_km','Membership_Months']
df[num_cols].hist(bins=20, figsize=(12,8)); plt.tight_layout(); plt.show()
```

- `hist(bins=20)` draws a histogram (bar chart of value frequencies) for every
  numeric column. This visually confirms the skew seen in `describe()`.
- `plt.tight_layout()` avoids overlapping labels; `plt.show()` renders.

### CELL 9 — Clean the data

```python
df = df.drop_duplicates().copy()
df = df.drop_duplicates(subset='CustomerID', keep='first').copy()
for c in ['Age','MonthlyIncome_RWF','Distance_km']:
    df[c] = df[c].fillna(df[c].median())
```

- `drop_duplicates()` removes rows that are **exact copies** of another row.
- `drop_duplicates(subset='CustomerID', keep='first')` removes rows sharing a
  `CustomerID`, keeping the first. This prevents double-counting one customer.
  (305 → 300 rows.)
- `fillna(df[c].median())` fills missing numbers with the **median**
  (middle value). Median is chosen over mean because these columns are skewed,
  so the mean is dragged by extreme values; the median is **robust to outliers**.
  Why not drop rows? Because losing rows loses information and the missingness is
  small.

### CELL 12 — Select features and standardize

```python
features = ['Age','MonthlyIncome_RWF','VisitsPerMonth','AvgBasket_RWF',
            'MoMoPayment_Percent','Distance_km','Membership_Months']
X = df[features].copy()
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
Xscaled = scaler.fit_transform(X)
```

- We keep only the **numeric behavioural** features. `CustomerID`, `Gender`,
  `District` are dropped: IDs are meaningless for distances, and K-Means uses
  Euclidean distance which is defined on numbers, not categories.
- `StandardScaler` transforms each feature to **mean 0, standard deviation 1**:

  ```
  z = (x - mean) / std
  ```

  **Why?** Income is ~hundreds of thousands, visits is single digits. Without
  scaling, income would dominate the distance and the clusters would just be
  "income bands". Scaling gives every feature a fair vote.
- `fit_transform` learns mean/std (`fit`) and applies the transform in one call.
  **`fit` on training data only; later use `transform` (not `fit_transform`) on
  new data** so new data is scaled with the *same* numbers.

### CELL 16 — Choose K: elbow + silhouette

```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
inertias=[]; sils=[]
K=range(2,11)
for k in K:
    km=KMeans(n_clusters=k, random_state=42, n_init=10)
    lab=km.fit_predict(Xscaled)
    inertias.append(km.inertia_)
    sils.append(silhouette_score(Xscaled, lab))
...
```

- `KMeans(n_clusters=k, random_state=42, n_init=10)` creates a K-Means model
  for `k` groups. `random_state=42` makes the random initialization reproducible;
  `n_init=10` runs 10 different initializations and keeps the best (avoids a bad
  local optimum).
- `fit_predict(Xscaled)` runs K-Means and returns the cluster label for each row.
- **inertia** (`km.inertia_`) = sum of squared distances from each point to its
  own cluster centre (WCSS). Lower is tighter, but it always drops as `k` grows,
  so we look for the **"elbow"** — the point where extra clusters stop buying much
  improvement.
- **silhouette score** measures how well-separated the clusters are. For each
  point: `s = (b - a) / max(a, b)`, where `a` = mean distance to points in its own
  cluster, `b` = mean distance to the nearest other cluster. Range −1 to +1;
  higher is better (>0.5 is decent). It is averaged over all points.
- Report: silhouette k=2 **0.451**, k=3 **0.551**, k=4 **0.540**, k=5 **0.479**.
  The elbow pointed at 3–4. **k=4 was chosen** because it is both
  statistically reasonable and **business-actionable** (four marketable
  segments). This is a justified judgement call, not a pure formula.

### CELL 18 — Fit final K-Means and count customers

```python
k=4
km=KMeans(n_clusters=k, random_state=42, n_init=10)
df['Cluster']=km.fit_predict(Xscaled)
print(df['Cluster'].value_counts().sort_index())
```

- Fit the chosen `k=4` model and write the label back into `df['Cluster']`.
- `value_counts()` shows segment sizes: **63, 87, 60, 90** (total 300).

### CELL 20 — Profile each cluster

```python
prof = df.groupby('Cluster')[features].mean().round(1)
prof['Size']=df['Cluster'].value_counts().sort_index()
print(prof)
```

- `groupby('Cluster').mean()` computes the average of every feature **within**
  each cluster. Reading these means is how you *name* a segment.
- The report's segments:
  - Cluster 0 — oldest, highest income/basket, far but loyal → **High-value loyalists**.
  - Cluster 1 — mid income/spend → **Mid-income regulars**.
  - Cluster 2 — most frequent visits, low spend, close, long membership → **Frequent low-spend**.
  - Cluster 3 — youngest, newest, low income/spend, high MoMo → **Young new joiners**.
- Each name maps to a recommended action (loyalty rewards, cross-sell, volume
  discounts, MoMo/delivery promotions).

### CELL 23 — Hierarchical clustering dendrogram

```python
from scipy.cluster.hierarchy import dendrogram, linkage
Z = linkage(Xscaled, method='ward')
dendrogram(Z, truncate_mode='level', p=5)
```

- **Hierarchical (agglomerative) clustering** is a second, independent method.
  It starts with every point as its own cluster, then repeatedly merges the two
  closest clusters.
- `linkage(..., method='ward')` defines "closest": **Ward** merges the pair that
  increases total within-cluster variance the least.
- The **dendrogram** is a tree; the height where two branches join = the distance
  at which they merged. A large vertical gap tells you where to **cut** the tree.
  Cutting to give 4 branches aligns with the K-Means answer.

### CELL 26 — Compare K-Means vs hierarchical (ARI)

```python
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
agg = AgglomerativeClustering(n_clusters=4, linkage='ward')
labels_h = agg.fit_predict(Xscaled)
print('ARI:', adjusted_rand_score(df['Cluster'], labels_h))
```

- **Adjusted Rand Index (ARI)** compares two labelings of the same rows. `1.0`
  = identical groupings, `0` = random agreement, negative = worse than random.
  Report: **ARI = 1.0**, so the two methods found the *same* four groups. This is
  strong evidence the segments are real and not an artefact of one algorithm.

### CELL 29 — PCA variance explained

```python
from sklearn.decomposition import PCA
pca = PCA(); pca.fit(Xscaled)
ev = pca.explained_variance_ratio_
cum = np.cumsum(ev)
n = np.argmax(cum>=0.8)+1
```

- **PCA** finds new axes ("principal components") that are linear combinations of
  the original features, ordered by how much **variance** (information) they
  capture. It is used to compress and to visualize.
- `explained_variance_ratio_` = fraction of total variance per component.
  Report: `0.456, 0.423, 0.033, ...`, cumulative `0.879` after **2 components**.
  ⇒ 2 components keep ≥80% of the information, so a 2-D plot is faithful.
- `np.cumsum` gives the running total; `np.argmax(cum>=0.8)+1` finds the first
  index reaching 80% (note the `+1` because indices start at 0).

### CELL 31 — Plot clusters in 2-D

```python
pca2 = PCA(n_components=2)
X2 = pca2.fit_transform(Xscaled)
plt.scatter(X2[:,0], X2[:,1], c=df['Cluster'], cmap='tab10', s=20)
```

- Project the 7-D scaled data down to 2-D with PCA, then colour points by
  cluster. If the colours form distinct blobs, the clusters are well separated
  (the report: "reasonable separation").

### CELL 34 — PCA loadings (feature contributions)

```python
loadings = pd.DataFrame(pca2.components_.T, index=features, columns=['PC1','PC2'])
print(loadings.abs().sort_values('PC1', ascending=False))
```

- `components_` holds, for each component, the **weight** of each original
  feature. A big absolute weight = that feature drives the component.
- Report: PC1 is dominated by income/basket → named **"Spending power"**;
  PC2 by engagement/distance → **"Engagement/distance"**. Naming components makes
  the math interpretable to a manager.

### CELL 37 — Manager report (text only)

This is the business translation: 4 segments + recommended actions + limitations
(simulated data; K-Means assumes roughly spherical clusters and ignores
categorical variables like Gender/District).

---

## 4. Question 2 — cell-by-cell walkthrough

### CELL 4 — Generate the dataset

```python
rng=np.random.default_rng(42)
n=200
df=pd.DataFrame({
 'Beds': rng.integers(5,80,size=n),
 'Staff': rng.integers(3,60,size=n),
 'PatientsPerDay': rng.integers(20,300,size=n),
 'DistanceToKigali_km': rng.uniform(5,250,size=n).round(1),
 'EquipmentScore': rng.integers(1,10,size=n),
})
df.to_csv('.../health_centres_rwanda.csv', index=False)
```

- `np.random.default_rng(42)` creates a reproducible random generator (seed 42).
- `rng.integers(low, high, size=n)` = random integers; `rng.uniform(low, high)`
  = random decimals. Together they build 5 numeric capacity features for 200
  facilities.
- `to_csv(..., index=False)` saves without the row-number index column.

### CELL 7 — Scale, cluster (k=3), profile

```python
features=['Beds','Staff','PatientsPerDay','DistanceToKigali_km','EquipmentScore']
X=df[features]; Xs=StandardScaler().fit_transform(X)
for k in range(2,9):
    km=KMeans(n_clusters=k,random_state=42,n_init=10); lab=km.fit_predict(Xs)
    inertias.append(km.inertia_); sils.append(silhouette_score(Xs,lab))
k=3
df['Cluster']=KMeans(n_clusters=k,random_state=42,n_init=10).fit_predict(Xs)
print(df.groupby('Cluster')[features].mean().round(1))
```

Same recipe as Question 1: scale → elbow + silhouette → pick `k=3` → profile
with group means. The three segments are roughly: high-capacity/urban (referral
hubs), medium (training/equipment upgrade), low-capacity/remote (mobile clinics,
priority funding).

### CELL 8 — PCA on the health data

Identical to Question 1's PCA cells: compute cumulative explained variance,
check how many components reach 80%, plot the 2-D projection coloured by cluster,
and print the loadings. This confirms the 3 segments are visible in 2-D and shows
which features separate them.

---

## 5. How the algorithms actually work (the math, briefly)

### 5.1 K-Means

1. Choose `k` and place `k` centroids (initially by a smart random scheme,
   k-means++).
2. **Assign** each point to the nearest centroid (Euclidean distance).
3. **Update** each centroid to the mean of the points assigned to it.
4. Repeat 2–3 until assignments stop changing.

Objective it minimizes: **inertia** = Σ (distance from point to its centroid)².
This is why scaling matters (distance is unit-sensitive) and why it prefers
roughly spherical, similar-sized clusters.

Assigning a **new** point is just step 2: nearest centroid wins:
`label = argmin_k ||x − centroid_k||²`.

### 5.2 Hierarchical (Ward)

Start with `n` singleton clusters; repeatedly merge the pair whose merger adds
the least within-cluster variance, until one cluster remains. The merge history is
the dendrogram; cut it at a chosen height to get `k` clusters. No need to set `k`
up front; good for seeing the full nesting structure.

### 5.3 PCA

Center (and, since we scaled, standardize) the data. Compute the covariance
matrix and its eigenvectors/eigenvalues. The eigenvectors are the principal
components; eigenvalues give how much variance each explains. Project data onto
the top components to reduce dimensions. It finds the directions of **maximum
variance**, which are not necessarily the directions that separate clusters best,
but are excellent for compression/visualization.

### 5.4 Metrics formulas (one line each)

- **Inertia (WCSS):** Σ‖xᵢ − μ_cluster(i)‖² — lower = tighter, but falls with k.
- **Silhouette:** mean of `(b − a)/max(a,b)` per point — higher = better separated.
- **ARI:** agreement between two labelings, corrected for chance — 1 = identical.
- **Explained variance ratio:** eigenvalueᵢ / Σ eigenvalues — share of information.

---

## 6. How to predict on new / other types of information

This is the core practical question. The rules depend on how different the new
data is.

### 6.1 Case A — New records with the **same** columns and units

This is the easy and correct case. Save the fitted **scaler + model**, then
`transform` + `predict` (never re-`fit` on new data):

```python
import joblib, pandas as pd

# --- once, after training ---
joblib.dump(scaler, 'scaler.joblib')
joblib.dump(km, 'kmeans.joblib')
medians = df[features].median()          # save imputation values too
joblib.dump(medians, 'medians.joblib')

# --- later, for a new customer ---
scaler = joblib.load('scaler.joblib')
km     = joblib.load('kmeans.joblib')
medians= joblib.load('medians.joblib')

new = pd.DataFrame([{
    'Age': 29, 'MonthlyIncome_RWF': 250000, 'VisitsPerMonth': 6,
    'AvgBasket_RWF': 12000, 'MoMoPayment_Percent': 60,
    'Distance_km': 2.5, 'Membership_Months': 10,
}])

new = new[features]                      # enforce SAME order
new = new.fillna(medians)                # handle missing like training
new_scaled = scaler.transform(new)       # transform, NOT fit_transform
cluster = km.predict(new_scaled)
print('This customer belongs to segment', cluster[0])
```

**Key discipline that guarantees sane predictions:**

1. **Same feature set, same order, same units.** Reorder with `new[features]`.
2. **Same preprocessing.** Use the saved scaler (and saved medians/encoders).
   Re-fitting a new scaler would produce a different scale → wrong clusters.
3. **Same missing-value handling.** Impute new NaNs with the *training* medians.
4. **Bounded input checks.** Reject values outside the training ranges
   (e.g. age 250) — the model has never seen them and would extrapolate badly.

### 6.2 Case B — New **numeric** columns are added

You cannot `predict` with a model trained on 7 features using 9 features. Options:

- **Add them and retrain** the scaler + KMeans on the combined feature set
  (best if the new columns are genuinely informative). Then save the new pipeline.
- Or **ignore** them and keep using the old 7-feature model (fine if they add
  little, but you lose possible signal).

### 6.3 Case C — New **categorical** information (Gender, District, etc.)

K-Means needs numbers. Encode categories, then train a **single pipeline** so
preprocessing and model travel together:

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans

num_cols = ['Age','MonthlyIncome_RWF','VisitsPerMonth','AvgBasket_RWF',
            'MoMoPayment_Percent','Distance_km','Membership_Months']
cat_cols = ['Gender','District']

pre = ColumnTransformer([
    ('num', Pipeline([('imp', SimpleImputer(strategy='median')),
                      ('sc',  StandardScaler())]), num_cols),
    ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                      ('oh',  OneHotEncoder(handle_unknown='ignore'))]), cat_cols),
])

pipe = Pipeline([('pre', pre), ('km', KMeans(n_clusters=4,
                                              random_state=42, n_init=10))])
pipe.fit(df[num_cols + cat_cols])
joblib.dump(pipe, 'segmenter.joblib')

# new data (any category values):
label = pipe.predict(new_df[num_cols + cat_cols])
```

- `OneHotEncoder(handle_unknown='ignore')` prevents a crash if a new District
  appears later — it encodes unseen categories as all-zeros. Be aware: that row
  then carries no district information, so validate/re-fit if new categories are
  common.
- Using a **Pipeline** guarantees the exact training preprocessing is reused on
  new data — this is the recommended production pattern.

### 6.4 Case D — Completely different information (text, images, free-form)

You must convert it to numeric vectors first, then retrain:

- **Text** → TF-IDF or sentence embeddings → numeric matrix → (optionally) reduce
  with PCA → cluster.
- **Images** → CNN embeddings → cluster.
- **Mixed types** → build one feature table (numeric + encoded categorical +
  embeddings), scale, then cluster.

The principle never changes: **everything the clusterer sees must be numeric,
scaled the same way, and come through the same fitted preprocessing.** If the
nature of the data changes enough, the honest answer is **retrain**, because the
old clusters were defined on a different feature space.

### 6.5 Guardrails that keep predictions for new data trustworthy

- **Schema validation:** check columns, dtypes, allowed category values, and
  numeric ranges before predicting. Fail loudly rather than silently mislabel.
- **Persist the whole pipeline**, not loose objects, so scaler + encoder + model
  can never drift apart.
- **Monitor drift:** compare incoming feature distributions to training ones. If
  they shift a lot, cluster meaning changes → retrain.
- **Confidence proxy:** compute the distance from the new point to its nearest
  centroid. Very large distance ⇒ the point is unlike anything seen ⇒ flag it as
  "unassigned / needs review" instead of forcing a label.

```python
# distance-based confidence for a new scaled point
import numpy as np
d = np.linalg.norm(new_scaled - km.cluster_centers_[cluster[0]], axis=1)
# compare d to the training distribution of distances; large => uncertain
print('distance to assigned centroid:', d)
```

---

## 7. How do we know "the accuracy" of these models?

Because there are no labels, we use **proxy quality measures**. There are four
families; use several together — no single number proves a clustering is good.

### 7.1 Internal metrics (how good the grouping looks)

| Metric | What it measures | Good value | In this project |
|---|---|---|---|
| **Silhouette** | separation vs cohesion | closer to +1, >0.5 decent | k=3 → 0.551, k=4 → 0.540 |
| **Inertia / elbow** | within-cluster tightness | look for the bend | elbow at 3–4 |
| **Davies–Bouldin** | avg cluster similarity (lower better) | lower | (not computed, could add) |
| **Calinski–Harabasz** | between/within variance ratio (higher better) | higher | (not computed, could add) |

```python
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
print(silhouette_score(Xscaled, labels))
print(davies_bouldin_score(Xscaled, labels))     # lower is better
print(calinski_harabasz_score(Xscaled, labels))  # higher is better
```

### 7.2 Stability / robustness (do the clusters survive perturbation?)

A clustering you cannot reproduce is not trustworthy. Test it:

- **Bootstrap / subsampling:** re-run K-Means on random 80% samples and compute
  **ARI** against the full-data labels. Consistently high ARI (≈0.8–1.0) ⇒ stable.
- **Different seeds / `n_init`:** already partly handled by `random_state=42` and
  `n_init=10`; try other seeds to confirm.

```python
from sklearn.metrics import adjusted_rand_score
import numpy as np
scores=[]
for seed in range(10):
    idx = np.random.default_rng(seed).choice(len(Xscaled), int(0.8*len(Xscaled)), replace=False)
    lab = KMeans(n_clusters=4, random_state=seed, n_init=10).fit_predict(Xscaled[idx])
    scores.append(adjusted_rand_score(df['Cluster'].values[idx], lab))
print('stability ARI mean/min:', np.mean(scores), np.min(scores))
```

### 7.3 Consensus across methods (do independent algorithms agree?)

Compare K-Means vs Ward hierarchical with **ARI**. Here it was **1.0** — the two
methods produced identical segments, which is strong evidence the structure is
real and not an artefact.

### 7.4 Variance captured by PCA (for the compression step)

Cumulative **explained variance** tells you how much information the reduced
representation keeps. Here 2 components = **87.9%**, so the 2-D visualization is
faithful. This is *not* a clustering-accuracy metric; it validates the
dimensionality reduction.

### 7.5 External / domain validation (the most important one)

- **Business sense:** can a manager act on these segments? Do the profiles map to
  distinct, plausible customer types? If a segment is "everything mixed", the
  labels are useless even with a good silhouette.
- **Actionability:** each cluster should suggest a different action. If two
  clusters get the same recommendation, consider merging (smaller `k`).
- **Hold-out sanity:** assign a fresh sample to clusters and confirm the segment
  proportions and profiles are similar.

### 7.6 What "accuracy" you *cannot* report

Do **not** claim "84% accuracy". There is no labeled test set, so any such number
would be invented. Report instead:

> "Four segments, silhouette 0.54, stable under bootstrap (ARI ≈ …), reproduced
> exactly by hierarchical clustering (ARI = 1.0), and separable in 2 PCA
> components explaining 88% of variance."

That is the correct, honest way to state the model's quality.

---

## 8. Limitations (state these in any report)

1. **Simulated / small data** — both datasets are synthetic; results illustrate
   the method, not real Kigali behaviour.
2. **K-Means assumptions** — spherical, similar-sized clusters; sensitive to
   scaling and outliers; requires choosing `k`.
3. **No categoricals in the base model** — Gender/District are ignored in the
   main clustering (fix with the encoding pipeline in §6.3).
4. **No ground-truth accuracy** — quality is judged by proxy metrics + domain
   reasoning, not labelled correctness.
5. **Median imputation is simple** — it shrinks variance; a model-based imputer
   could be better if missingness were large.
6. **Hardcoded absolute path** in Question 1's loader — use a relative path for
   portability.

---

## 9. Quick reference card

```text
WORKFLOW (both questions)
  load CSV -> explore (info/describe/isna) -> clean (dedupe, median impute)
  -> select numeric features -> StandardScaler
  -> choose k (elbow + silhouette) -> KMeans fit
  -> profile clusters (groupby mean) -> name segments + actions
  -> hierarchical + dendrogram -> ARI compare (expect ~1.0)
  -> PCA variance (>=80%) -> 2-D scatter -> loadings -> name PCs
  -> report with actions + limitations

PREDICT A NEW ROW (same schema)
  save scaler+km+medians -> load -> reorder columns -> fillna(medians)
  -> scaler.transform (NOT fit) -> km.predict -> optional centroid-distance check

OTHER TYPES OF INFO
  new numeric cols  -> add + retrain
  categorical cols  -> OneHotEncoder inside a Pipeline, then fit/predict
  text/images       -> embeddings -> numeric table -> retrain
  always: same preprocessing (pipeline), schema checks, drift monitoring

QUALITY (no labels => no "accuracy")
  internal : silhouette, inertia/elbow, Davies-Bouldin, Calinski-Harabasz
  stability: bootstrap ARI across seeds/subsamples
  consensus: ARI between KMeans and hierarchical
  PCA      : cumulative explained variance (>=80%)
  domain   : do segments make business sense and imply different actions?
```

---

## 10. Technique & tool reference (everything used, explained)

This section is a lookup table for every technique and library you meet in the
notebooks **and** in the deployment code. For each one: what it is, why it is
used here, and how to read it.

### 10.1 pandas — data handling

| Function | What it does | Where it is used |
|---|---|---|
| `pd.read_csv(path)` | Loads a CSV into a DataFrame | Loading Isoko data |
| `df.shape` | `(rows, columns)` | Reporting dataset size |
| `df.info()` | dtypes + non-null counts | Spotting missing values/types |
| `df.describe(include='all')` | Summary stats for numeric + categorical | Spotting skew/outliers |
| `df.isna().sum()` | Count missing per column | Data-quality check |
| `df.duplicated()/.sum()` | Count duplicate rows/values | Finding duplicate IDs |
| `df.drop_duplicates()` | Remove repeated rows | Cleaning |
| `df.drop_duplicates(subset=..., keep='first')` | Remove repeated IDs | Preventing double-counting |
| `df.fillna(value)` | Replace NaNs | (notebook) median imputation |
| `df.groupby('Cluster').mean()` | Aggregate per group | Profiling clusters |
| `df['Cluster'].value_counts()` | Count per cluster | Segment sizes |
| `pd.to_numeric(x, errors='coerce')` | Force numeric, bad→NaN | Robust input cleaning |

**Why it matters:** most real-world ML time is spent here, not on the model.
Garbage rows in → garbage clusters out.

### 10.2 NumPy — numeric helpers

- `np.cumsum(a)` — running total (used for cumulative PCA variance).
- `np.argmax(condition)` — index of the first `True` (used to find how many PCA
  components reach 80%). Remember indices start at 0, hence `+1`.
- `np.percentile(x, 95)` — the 95th percentile (used as the "unusual distance"
  threshold for confidence).
- `np.linalg.norm(v)` — Euclidean length of a vector (distance to a centroid).
- `np.random.default_rng(seed)` — reproducible random generator (Question 2 data).

### 10.3 StandardScaler — why we scale

K-Means groups by **distance**. If one feature is in hundreds of thousands
(income) and another is single digits (visits), the big feature dominates the
distance and the "clusters" are just income bands. `StandardScaler` turns each
column into **z-scores**:

```
z = (x - mean) / standard_deviation     -> mean 0, std 1
```

After scaling every feature has an equal vote. **Critical rule:** `fit` (learn
mean/std) only on training data; later `transform` new data with the *same*
stored mean/std. Re-fitting on new data would shift the scale and silently
change predictions. In `train.py` the scaler lives inside the saved Pipeline, so
this can never go wrong.

### 10.4 SimpleImputer — missing values

Missing values break K-Means (it cannot compute a distance to NaN). Two
strategies are used:

- `strategy='median'` for numeric columns — the middle value, **robust to
  outliers** (why we prefer it over the mean when data is skewed).
- `strategy='most_frequent'` for categorical columns — the mode.

`SimpleImputer` *learns* the fill value during `fit` and stores it, so new rows
with missing fields are filled with the **training** median/mode, not a value
invented from the new batch. That consistency is what the deployment code relies
on (`POST /predict` with `{}` still works).

### 10.5 OneHotEncoder — categories to numbers

K-Means cannot read `"Gasabo"` or `"Female"`. One-hot encoding makes one 0/1
column per category. `handle_unknown='ignore'` means a category never seen in
training becomes an all-zero row instead of crashing the service. This is the
mechanism that lets the model accept **new categorical information** safely
(Section 6.3).

### 10.6 ColumnTransformer + Pipeline — the "no-drift" pattern

- `ColumnTransformer` applies different preprocessing to different columns
  (impute+scale numerics, impute+encode categoricals) and glues the results.
- `Pipeline` chains `[preprocess -> cluster]` into one object with one
  `fit` / `predict`.

**Why this is the single most important deployment idea:** the preprocessing and
the model are saved *together*. You can never accidentally scale new data
differently from training data. The notebook does the steps by hand; the
deployment code wraps them in a Pipeline.

### 10.7 K-Means — the clustering engine

Algorithm:

1. Place `k` centroids (k-means++ spreads the initial guesses smartly).
2. **Assign** each point to its nearest centroid (Euclidean distance).
3. **Update** each centroid to the mean of its assigned points.
4. Repeat 2–3 until assignments stop changing.

Key arguments:

- `n_clusters=k` — how many groups.
- `random_state=42` — makes the random start reproducible.
- `n_init=10` — try 10 different starts, keep the best (avoids a bad local
  optimum).

It minimises **inertia** (within-cluster sum of squares). Consequences: it likes
roughly spherical, similar-sized clusters and is sensitive to scale (hence
scaling) and outliers. `predict(new)` is just step 2 — nearest centroid wins.

### 10.8 Elbow method — choosing k (method 1)

Plot `k` (x-axis) vs **inertia** (y-axis). Inertia always falls as `k` grows
(each extra centroid can only get closer to its points), so the raw number is not
a score. Instead look for the **"elbow"**: the point after which adding clusters
buys little improvement. Here the bend is around **k = 3–4**.

**Honest caveat:** the elbow is visual and sometimes ambiguous. That is exactly
why a second method (silhouette) is used, and why the final choice also considers
business usefulness.

### 10.9 Silhouette — choosing k and measuring separation (method 2)

For each point:

```
a = mean distance to other points in its OWN cluster      (cohesion)
b = mean distance to points in the NEAREST OTHER cluster  (separation)
s = (b - a) / max(a, b)                                    range -1 .. +1
```

The score is the average over all points.

| Silhouette | Interpretation |
|---|---|
| > 0.70 | strong, well-separated structure |
| 0.50 – 0.70 | reasonable, usable structure |
| 0.25 – 0.50 | weak, possibly overlapping |
| < 0.25 | little/no real structure |

This project: k=2 **0.451**, k=3 **0.551**, k=4 **0.540**, k=5 **0.479**.
k=3 is slightly higher, but **k=4 (0.540)** is almost as good *and* gives four
distinct, actionable segments. **That trade-off is the decision to defend.**

### 10.10 Other cluster-validity metrics (worth mentioning)

Not computed in the notebook, but good to know and easy to add:

- **Davies–Bouldin index** — average similarity between each cluster and its most
  similar neighbour. **Lower is better**, 0 is ideal.
- **Calinski–Harabasz index** — ratio of between-cluster to within-cluster
  dispersion. **Higher is better.**

```python
from sklearn.metrics import davies_bouldin_score, calinski_harabasz_score
print(davies_bouldin_score(Xscaled, labels))     # lower is better
print(calinski_harabasz_score(Xscaled, labels))  # higher is better
```

### 10.11 Adjusted Rand Index (ARI) — do two clusterings agree?

ARI compares two labellings of the *same* rows, corrected for chance:

- `1.0` = identical groupings,
- `≈ 0` = random agreement,
- `< 0` = worse than random.

Here ARI between K-Means and hierarchical = **1.0**, i.e. two independent methods
found the exact same segments — strong evidence the structure is real, not an
artefact of one algorithm.

### 10.12 Hierarchical clustering, Ward linkage, dendrogram

Agglomerative ("bottom-up") clustering:

1. Start with every point as its own cluster.
2. Repeatedly **merge** the two closest clusters.
3. Record every merge as a branch in a tree.

- **Ward linkage** defines "closest" as the merge that increases total
  within-cluster variance the least — tends to produce compact, even clusters.
- The **dendrogram** draws the merge tree. The y-axis is the merge **distance**;
  a long vertical branch tells you where to **cut**: cutting so that you get 4
  branches reproduces the K-Means segmentation.

Advantages: no need to pick `k` in advance; shows the full nesting. Cost:
`O(n²)`/`O(n³)`, so it does not scale to huge data.

### 10.13 PCA — compressing and visualising

Principal Component Analysis finds new axes that are **linear combinations** of
the original features, ordered by how much **variance** they capture.

- **Explained variance ratio** per component, cumulative via `np.cumsum`.
  Here the cumulative reaches **0.879 (88%) after 2 components**, so the 2-D
  picture keeps most of the information.
- **Loadings** (`pca.components_`) are the weights of each original feature on
  each component. PC1 ≈ income/basket → named **"Spending power"**; PC2 ≈
  engagement/distance → **"Engagement/distance"**.
- PCA is **unsupervised and linear**; it maximises variance, not class
  separation, so it is for interpretation/visualisation, not a classifier.

### 10.14 Distance-to-centroid confidence (deployment only)

K-Means has no probability output, so "confidence" is approximated by **how far a
new point is from its assigned centroid** in scaled space. During training we
store the 95th percentile of training distances. At prediction time:

- distance ≤ p95 → `confidence = "high"`,
- distance > p95 → `confidence = "low"` + a warning that the point is unlike the
  training data.

This is the honest way to say "I don't know" for unsupervised models.

### 10.15 matplotlib — plots

`hist` (distributions), `plot` (elbow/silhouette/PCA curves), `scatter`
(2-D cluster view). Purely for explanation; no effect on the model.

### 10.16 joblib — saving the model

`joblib.dump(pipeline, "model.joblib")` serialises the fitted Pipeline
(preprocessing + KMeans) to disk; `joblib.load(...)` restores it. This is what
turns an experiment into a deployable artifact. Use joblib (not pickle) for
NumPy-heavy scikit-learn objects.

### 10.17 FastAPI + Pydantic + Uvicorn — serving

- **FastAPI** — web framework that exposes Python functions as HTTP endpoints and
  auto-generates interactive docs at `/docs`.
- **Pydantic** — declares the request schema and validates it (types, ranges).
  Bad input (e.g. `Age: -5`) is rejected with HTTP 422 before touching the model.
- **Uvicorn** — the ASGI server that runs the FastAPI app.

### 10.18 Docker — packaging for deployment

A Dockerfile turns the app + its exact dependency versions + trained model into
one image that runs identically anywhere. This removes "works on my machine"
problems: same Python, same library versions, same code, same model.

### 10.19 pytest + TestClient — proving it works

`pytest` runs the tests in `deploy/test_inference.py`; FastAPI's `TestClient`
calls the API in-process (no server needed). The tests assert the health check,
that a prediction has a valid segment, that missing values are imputed, that
out-of-range input is flagged, and that the saved Pipeline works directly.

---

## 11. Deployment guide

### 11.1 Architecture

```
  notebooks/isoko_customers.csv
            │
            ▼
  deploy/train.py ──► deploy/artifacts/model.joblib   (Pipeline: impute+scale+KMeans)
                 └──► deploy/artifacts/metadata.json  (features, metrics, profiles)
            │
            ▼
  deploy/app.py (FastAPI + Pydantic)  ──loads──►  model.joblib + metadata.json
            │
            ▼
  Uvicorn (HTTP :8000)  ◄── Docker image: isoko-segmenter:1.0.0
            │
            ▼
  clients: CRM batch job / website / Postman / curl / BI tool
```

### 11.2 Files in `deploy/`

| File | Purpose |
|---|---|
| `train.py` | Cleans data, fits Pipeline, saves `model.joblib` + `metadata.json` |
| `app.py` | FastAPI service exposing `/health`, `/model-info`, `/predict`, `/predict/batch` |
| `requirements.txt` | Pinned runtime dependencies |
| `requirements-dev.txt` | Adds pytest/httpx for testing |
| `test_inference.py` | 9 automated tests |
| `Dockerfile` | Builds a self-contained image (trains at build time) |
| `artifacts/model.joblib` | The trained model (generated) |
| `artifacts/metadata.json` | Model card: features, metrics, ranges, profiles (generated) |
| `README.md` | Quickstart + curl examples |

### 11.3 Run it locally

```bash
# 1) train (creates deploy/artifacts/*)
python deploy/train.py

# 2) run the tests
python -m pytest deploy/test_inference.py -v

# 3) start the API
cd deploy && uvicorn app:app --reload --port 8000
#   interactive docs: http://127.0.0.1:8000/docs
```

### 11.4 Build and run with Docker (from the project root!)

```bash
docker build -f deploy/Dockerfile -t isoko-segmenter:1.0.0 .
docker run --rm -p 8000:8000 isoko-segmenter:1.0.0

# smoke test
curl -s http://127.0.0.1:8000/health
```

Why from the project root: the Dockerfile copies both `deploy/` and
`notebooks/isoko_customers.csv`, so the build context must contain both.

### 11.5 API reference

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/` | – | service info, feature list |
| GET | `/health` | – | `status`, `model_version`, `k` |
| GET | `/model-info` | – | full metadata (metrics, profiles, ranges) |
| POST | `/predict` | one customer | segment, name, distance, confidence, warnings |
| POST | `/predict/batch` | up to 1000 customers | list of predictions |

Example request:

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "Age": 29,
    "MonthlyIncome_RWF": 250000,
    "VisitsPerMonth": 6,
    "AvgBasket_RWF": 12000,
    "MoMoPayment_Percent": 60,
    "Distance_km": 2.5,
    "Membership_Months": 10
  }'
```

Example response:

```json
{
  "segment": 3,
  "segment_name": "Young new joiners",
  "distance_to_centroid": 1.2575,
  "confidence": "high",
  "within_expected_range": true,
  "warnings": [],
  "model_version": "1.0.0"
}
```

Missing fields are fine (imputed), and out-of-range values still return a
prediction but with `within_expected_range: false` and a warning.

### 11.6 Adapting the service to new / other information

- **Same schema** — works as-is; this is the normal operating mode.
- **New numeric columns** — add them to `NUMERIC_FEATURES` in `train.py`,
  retrain, rebuild. The API schema (`CustomerFeatures`) gains the optional field.
- **Categorical columns** — run `python train.py --with-categoricals` (Gender,
  District). The Pipeline one-hot encodes them; unseen categories are ignored.
- **Text/images** — convert to embeddings first, add the embedding columns,
  retrain. The API contract does not change in principle (all numeric features).

### 11.7 Production checklist

- [x] Preprocessing + model saved as one Pipeline (no train/serve skew)
- [x] Versioned artifact (`model_version` in metadata and in every response)
- [x] Schema validation + range checks (Pydantic + metadata ranges)
- [x] Health endpoint + Docker `HEALTHCHECK`
- [x] Automated tests
- [x] Confidence flag for unseen points
- [ ] Add authentication / rate limiting before public exposure
- [ ] Log every request (input + segment) for monitoring
- [ ] Monitor feature drift; retrain when distributions shift
- [ ] Re-run silhouette/ARI/stability after each retrain and compare to baseline
- [ ] Use a model registry / object store for versioned artifacts in real prod

### 11.8 Retraining and monitoring (because clusters drift)

Clusters describe *today's* customers. As behaviour changes, segment meaning
changes. Set up:

1. **Drift check** — compare incoming feature distributions to training
   (`numeric_stats` in metadata). Large shift ⇒ retrain.
2. **Stability check** — after retraining, silhouette should stay similar and
   ARI vs the previous run should be high if nothing real changed.
3. **Business check** — do the new segment profiles still make sense and imply
   different actions?

---

## 12. How to answer when asked (deployment, accuracy, decisions)

Short, confident answers you can reuse.

**"Are these models complete?"**
> As coursework, yes — they run the full unsupervised workflow and match the
> report. As production systems, the notebooks alone are not deployable; I
> packaged them into a saved scikit-learn Pipeline (impute + scale + K-Means),
> wrapped it in a FastAPI service, containerised it with Docker, and added tests,
> input validation, a health check, and a confidence flag.

**"How do you deploy it?"**
> I train once with `train.py`, which saves the whole Pipeline plus a metadata
> "model card". The FastAPI app loads that artifact; new customers are transformed
> with the *same* fitted scaler and assigned by nearest centroid. Docker builds a
> self-contained image (it trains at build time), and I run it with Uvicorn behind
> port 8000. For batch use I call `/predict/batch`; for real-time I call
> `/predict`. Every response includes the model version.

**"How do you know the accuracy?"**
> There are no labels, so accuracy in the classification sense does not exist. I
> evaluate with internal validation: silhouette (0.54 at k=4), the elbow in
> inertia, ARI between K-Means and Ward hierarchical (1.0 — they agree
> completely), and PCA explained variance (88% in 2 components). I also check
> stability under resampling and, most importantly, whether the segments make
> business sense and suggest different actions. That combination is the correct
> way to judge an unsupervised model — not an invented "accuracy %".

**"Why k = 4 and not 3, when k=3 has a higher silhouette?"**
> The elbow points to 3–4 and silhouette is nearly flat there (0.551 vs 0.540).
> k=4 gives four distinct, actionable customer segments the manager can act on
> differently, so I chose the slightly lower silhouette for business value. It is
> a documented trade-off, not a purely automatic choice.

**"Why scale the features?"**
> K-Means uses Euclidean distance; unscaled, income (hundreds of thousands) would
> swamp visits (single digits) and clusters would just be income bands.
> StandardScaler gives every feature an equal vote.

**"Why median imputation?"**
> Income and basket are right-skewed with outliers. The mean is pulled by extreme
> values; the median is robust. Only a few values were missing, so imputing keeps
> the rows instead of discarding information.

**"What if someone brings new types of information?"**
> Same-schema records already work. New numeric columns: add and retrain. New
> categorical columns: one-hot encode inside the Pipeline (unseen categories are
> safely ignored) and retrain. Text/images: convert to embeddings, then retrain.
> The invariant is that everything is numeric and goes through the same fitted
> preprocessing; if the feature space changes enough, retraining is the honest
> answer.

**"How do you handle a customer who is unlike anyone in training?"**
> I compute the distance to the assigned centroid in scaled space. If it exceeds
> the 95th percentile of training distances, I return `confidence: "low"` with a
> warning instead of forcing a confident label.

**"What are the limitations?"**
> Simulated/small data; K-Means assumes spherical, similar-sized clusters and is
> sensitive to outliers; categorical variables are excluded in the base model;
> and there is no ground-truth accuracy, so quality is judged by proxy metrics
> plus domain validation.

**"What would you improve next?"**
> Add Davies–Bouldin and Calinski–Harabasz, a bootstrap stability report, DBSCAN
> or Gaussian mixtures for non-spherical clusters, and a categorical-aware
> Pipeline in production. On the ops side: request logging, drift monitoring, a
> model registry, and scheduled retraining.

---

## 13. Traceability — report numbers ↔ code

| Report result | Produced by |
|---|---|
| 305 rows × 10 columns | `Question1.ipynb` CELL 3 |
| Missing: Age 6, Income 8, Distance 5 | CELL 5 (`df.isna().sum()`) |
| 300 rows after cleaning | CELL 9 (dedupe + dedupe ID) |
| Silhouette k=2 0.451, k=3 0.551, k=4 0.540, k=5 0.479 | CELL 16 |
| Cluster sizes 63, 87, 60, 90 | CELL 18 (also `train.py`) |
| Cluster profiles (segment names/actions) | CELL 20 + report |
| ARI vs hierarchical = 1.0 | CELL 26 (also `train.py`) |
| PCA variance 0.456, 0.423 → 0.879 cumulative | CELL 29 (also `train.py`) |
| PC1 "Spending power", PC2 "Engagement/distance" | CELL 34 |
| Deployment metrics in `metadata.json` | `deploy/train.py` |

---

*Files referenced: `notebooks/Question1.ipynb`, `notebooks/Question2.ipynb`,
`notebooks/isoko_customers.csv`, `notebooks/health_centres_rwanda.csv`,
`deploy/train.py`, `deploy/app.py`, `deploy/test_inference.py`,
`deploy/Dockerfile`, `deploy/requirements.txt`, `deploy/artifacts/`.*
