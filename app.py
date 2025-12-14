from flask import Flask, render_template, request
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from datetime import datetime, timedelta

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import io
import base64

app = Flask(__name__)

# =============================
# LOAD & PREPROCESS DATA
# =============================
df = pd.read_excel("iklim-01-10-2025.xlsx")

# Preprocessing
df.replace(8888, 0, inplace=True)
for col in df.columns:
    if df[col].dtype != 'object':
        mean_value = df.loc[df[col] != 9999, col].mean()
        df[col].replace(9999, mean_value, inplace=True)


#Penanggalan
df['tanggal'] = pd.to_datetime(
    df['TANGGAL'],
    format='%d-%m-%Y',
    errors='coerce'
)

# Optional: buang baris tanggal invalid
df = df.dropna(subset=['tanggal'])

# Format untuk tampilan
df['tanggal'] = df['tanggal'].dt.strftime('%d %b %Y')


# Label
df['kelas_hujan'] = df['RR'].apply(lambda x: 1 if x > 0 else 0)

features = ['TAVG', 'RH_AVG', 'SS', 'FF_AVG']
X = df[features]
y = df['kelas_hujan']

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Model
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

akurasi = accuracy_score(y_test, knn.predict(X_test))

y_pred = knn.predict(X_test)

cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(4, 4))
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Tidak Hujan", "Hujan"]
)
disp.plot(ax=ax, cmap="Blues")
plt.title("Confusion Matrix KNN")
plt.tight_layout()

img = io.BytesIO()
plt.savefig(img, format="png")
plt.close(fig)
img.seek(0)

cm_image = base64.b64encode(img.getvalue()).decode()

akurasi = accuracy_score(y_test, y_pred)



# =============================
# ROUTES
# =============================
@app.route("/", methods=["GET", "POST"])
def index():
    hasil = None

    if request.method == "POST":
        tavg = float(request.form["tavg"])
        rh = float(request.form["rh"])
        ss = float(request.form["ss"])
        ff = float(request.form["ff"])

        data_baru = np.array([[tavg, rh, ss, ff]])
        data_baru_scaled = scaler.transform(data_baru)

        prediksi = knn.predict(data_baru_scaled)[0]
        hasil = "Hujan" if prediksi == 1 else "Tidak Hujan"
    
    data_tampil = []

    for _, row in df.tail(14).iterrows():
        kondisi = "hujan" if row['RR'] > 0 else "cerah"

        data_tampil.append({
            "tanggal": row['tanggal'],
            "kelembapan": int(row['RH_AVG']),
            "kondisi": kondisi,
            "tmax": round(row['TX'], 1),
            "tmin": round(row['TN'], 1)
        })

    return render_template(
        "index.html",
        hasil=hasil,
        akurasi=round(akurasi * 100, 2),
        cm_image=cm_image,
        data=data_tampil
    )


if __name__ == "__main__":
    app.run(debug=True)
