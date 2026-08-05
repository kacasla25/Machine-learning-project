import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv(r"C:\Users\Katarina\PycharmProjects\PythonProject5\projekat\water_potability.csv")
print(df.head())
print(df.info())
print(df.describe())



nedostajucevr = pd.DataFrame({
    'Column': df.columns,
    'Non-Null Count': df.notnull().sum().values,
    'Null Count': df.isnull().sum().values,
    'Data Type': df.dtypes.values
})

print(nedostajucevr)

df.fillna(df.median(), inplace=True)
print(df.isnull().sum())

ciljna = pd.DataFrame({
    'Class': df['Potability'].value_counts().index,
    'Count': df['Potability'].value_counts().values,
    'Percentage (%)': (df['Potability'].value_counts(normalize=True).values * 100).round(2)
})

print(ciljna)

df.hist(figsize=(15, 10))
plt.tight_layout()
plt.show()

X = df.drop('Potability', axis=1)
y = df['Potability']

scalerboxplot = StandardScaler()
Xboxscaled = scalerboxplot.fit_transform(X)

Xboxscaled = pd.DataFrame(Xboxscaled, columns=X.columns)

plt.figure(figsize=(14, 6))
Xboxscaled.boxplot()
plt.title("Boxplot standardizovanih promenljivih")
plt.show()

plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True)
plt.title("Correlation Matrix")
plt.show()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
skalirani = round(X_scaled.describe(), 2)
print(skalirani)


pca = PCA()
pca.fit(X_scaled)

objasnjenavarijansa = pd.DataFrame({
    'Principal Component': [f'PC{i}' for i in range(1, 10)],
    'Explained Variance (%)': (pca.explained_variance_ratio_ * 100).round(2)
})
print(objasnjenavarijansa)

kumvar = np.cumsum(pca.explained_variance_ratio_)

kumtable = pd.DataFrame({
    'Broj komponenti': range(1, len(kumvar) + 1),
    'Kumulativna varijansa (%)': (kumvar * 100).round(2)
})
print(kumtable)


pca_final = PCA(n_components=8)
X_pca = pca_final.fit_transform(X_scaled)
print("Oblik podataka nakon PCA:", X_pca.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X_pca,
    y,
    test_size=0.2,
    random_state=42
)

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)


lr = LogisticRegression(
    random_state=42,
    class_weight='balanced'
)

lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr))
print(confusion_matrix(y_test, y_pred_lr))

results_lr = pd.DataFrame({
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-score'],
    '0': [0.52, 0.64, 0.52, 0.58],
    '1': [0.52, 0.39, 0.52, 0.44]
})

print(results_lr)

dt = DecisionTreeClassifier(
    random_state=42,
    max_depth=5
)

dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)


print("Accuracy:", accuracy_score(y_test, y_pred_dt))
print(classification_report(y_test, y_pred_dt))
print(confusion_matrix(y_test, y_pred_dt))

results_dt = pd.DataFrame({
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-score'],
    '0': [0.65, 0.67, 0.90, 0.76],
    '1': [0.65, 0.58, 0.24, 0.34]
})

print(results_dt)

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)


print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))
print(confusion_matrix(y_test, y_pred_rf))

results_rf = pd.DataFrame({
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-score'],
    '0': [0.68, 0.69, 0.91, 0.78],
    '1': [0.68, 0.66, 0.30, 0.42]
})

print(results_rf)

poredjenje = pd.DataFrame({
    'Model': [
        'Logistička regresija',
        'Drvo odlučivanja',
        'Slučajna šuma'
    ],
    'Accuracy': [0.52, 0.65, 0.68]
})

print(poredjenje)

nedostajucevr.to_excel("nedostajucevr.xlsx", index=False)
ciljna.to_excel("ciljna.xlsx", index=False)
skalirani.to_excel("skalirani.xlsx")
objasnjenavarijansa.to_excel("objasnjenavarijansa.xlsx", index=False)
kumtable.to_excel("kumtable.xlsx", index=False)

results_lr.to_excel("regresija.xlsx", index=False)
results_dt.to_excel("drvoodlucivanja.xlsx", index=False)
results_rf.to_excel("slucajnasuma.xlsx", index=False)
poredjenje.to_excel("poredjenje.xlsx", index=False)