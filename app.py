from fastapi import FastAPI, UploadFile, File, Form
from typing import List
import pandas as pd
import numpy as np
import joblib
import io
import json
import statistics
import uvicorn
import sys

app = FastAPI()

# ==========================================
# 1. LOAD MODEL & DEPENDENCIES
# ==========================================
print("🔄 Memuat Semua Model...")

# A. Load Preprocessing Tools (Wajib untuk semua model)
try:
    # Pastikan file-file ini ada di folder yang sama
    scaler = joblib.load('minmax_scaler.pkl')
    pca = joblib.load('ppca_model.pkl')
    selected_features = joblib.load('selected_features.pkl')
    
    # Pastikan format nama fitur adalah string
    selected_features = [str(f) for f in selected_features]
    print("✅ Preprocessing Tools (Scaler, PCA, Features) Berhasil Dimuat!")
except Exception as e:
    print(f"❌ CRITICAL ERROR: Gagal memuat tool preprocessing. Error: {e}")

# B. Load Classification Models (4 Model)
models = {}

def load_model(path, name):
    try:
        model = joblib.load(path)
        print(f"✅ Model {name} Loaded")
        return model
    except:
        print(f"⚠️ Model {name} tidak ditemukan di {path}")
        return None

models['SVM'] = load_model('svm_model.pkl', 'SVM')
models['KNN'] = load_model('knn_model.pkl', 'KNN')
models['RF'] = load_model('rf_model.pkl', 'Random Forest')
models['NB'] = load_model('nb_model.pkl', 'Naive Bayes')

# ==========================================
# 2. KAMUS DATA (DICTIONARIES)
# ==========================================
origin_dict = {0: "Lampung", 1: "Bogor", 2: "Sukabumi", 3: "Rangkas Bitung", 4: "Bogor/Sukabumi"}
bee_dict = {0: "Biroi", 1: "Biroi/Laeviceps", 2: "Itama", 3: "Laeviceps", 4: "Biroi/Laeviceps"}
feed_dict = {0: "Euphorbia", 1: "Euphorbia/Starfruit Flower", 2: "Acacia Mangium", 3: "Starfruit Flower", 4: "Euphorbia/Starfruit Flower"}
content_dict = {0: "Water", 1: "Water/Acidity/Diastase, Reducing Sugar", 2: "HMF, Saccharose", 3: "Acidity", 4: "Water/Diastase, Reducing Sugar"}
peak_dict = {0: "375-721 nm", 1: "Multi-peak (375-721, 434-511)", 2: "357-434 nm, 364-399 nm", 3: "434-511 nm", 4: "Multi-peak"}

# ==========================================
# 3. ENDPOINT API UTAMA
# ==========================================
@app.post("/predict_result")
async def predict_result(
    files: List[UploadFile] = File(...),
    clinical_data: str = Form(...),
    algorithm: str = Form(...) 
):
    cluster_results = []
    multi_spectrum_data = [] 
    
    # --- A. LOGIKA PEMILIHAN MODEL ---
    algo_selection = algorithm.lower()
    
    active_model = None
    algo_name = ""
    
    # PERBAIKAN: Berdasarkan error log, semua model (termasuk KNN, RF, NB)
    # dilatih menggunakan fitur hasil PCA (Feature_0, Feature_1, dst).
    # Jadi, kita set use_pca = True untuk SEMUA algoritma.
    use_pca = True 

    if "knn" in algo_selection:
        active_model = models.get('KNN')
        algo_name = "K-Nearest Neighbors (KNN)"
    elif "random forest" in algo_selection:
        active_model = models.get('RF')
        algo_name = "Random Forest"
    elif "naive bayes" in algo_selection:
        active_model = models.get('NB')
        algo_name = "Naive Bayes"
    else:
        # Default ke SVM
        active_model = models.get('SVM')
        algo_name = "Support Vector Machine (SVM)"

    if active_model is None:
        return {
            "status": "error", 
            "message": f"Model {algo_name} belum tersedia. Cek file .pkl.",
            "data": {"origin": "Error", "multi_spectrum_graph": []}
        }

    print(f"👉 Memproses dengan: {algo_name} | Mode PCA: ON (Wajib)")

    try:
        clinical_list = json.loads(clinical_data)
    except Exception as e:
        return {"status": "error", "message": f"JSON Error: {str(e)}"}

    clinical_cols = ['Water', 'Diatase', 'HMF', 'Sugar', 'Succhrose', 'Acidity']

    # --- B. LOOP PROCESS FILES ---
    for i, file in enumerate(files):
        try:
            clinical = clinical_list[i] if i < len(clinical_list) else clinical_list[0]
            
            content = await file.read()
            df_raw = pd.read_csv(io.BytesIO(content))

            # 1. Cleaning Header
            first_cell = str(df_raw.columns[0])
            try:
                float(first_cell) 
                is_clean = True
            except:
                is_clean = False

            if is_clean:
                df_clean = df_raw
            else:
                try:
                    df_clean = df_raw.drop(index=range(0, 9))
                    df_clean = df_clean.T
                    df_clean.columns = df_clean.iloc[0]
                    df_clean = df_clean.drop(df_clean.index[0])
                except:
                    df_clean = df_raw
            
            # Konversi semua ke numeric
            df_clean.columns = df_clean.columns.astype(str)
            df_clean = df_clean.apply(pd.to_numeric, errors='coerce')
            df_clean = df_clean.fillna(0)

            # 2. Ambil Data Grafik
            current_spectrum_points = []
            sorted_cols = sorted([col for col in df_clean.columns if col in selected_features], key=lambda x: float(x))
            for col in sorted_cols:
                try:
                    current_spectrum_points.append({"x": float(col), "y": float(df_clean.iloc[0][col])})
                except: pass

            # 3. Gabung Data (Feature Engineering)
            total_features = clinical_cols + selected_features
            df_ready = pd.DataFrame(columns=total_features)

            df_ready.loc[0, 'Water'] = float(clinical.get('water', 0))
            df_ready.loc[0, 'Diatase'] = float(clinical.get('diastase', 0))
            df_ready.loc[0, 'HMF'] = float(clinical.get('hmf', 0))
            df_ready.loc[0, 'Sugar'] = float(clinical.get('sugar', 0))
            df_ready.loc[0, 'Succhrose'] = float(clinical.get('succhrose', 0))
            df_ready.loc[0, 'Acidity'] = float(clinical.get('acidity', 0))

            for col in selected_features:
                if col in df_clean.columns:
                    df_ready.loc[0, col] = df_clean.iloc[0][col]
                else:
                    df_ready.loc[0, col] = 0
            
            df_ready = df_ready.fillna(0)

            # --- C. PREDIKSI (SEMUA PAKAI PCA) ---
            # Transformasi Wajib: Scaling -> PCA
            # Ini mengubah ribuan fitur spektrum menjadi fitur komponen utama (Feature_0, Feature_1...)
            # yang dikenali oleh model saat training.
            data_norm = scaler.transform(df_ready.values)
            final_input = pca.transform(data_norm)

            # Eksekusi Prediksi
            pred = active_model.predict(final_input)
            hasil = int(pred[0])
            
            cluster_results.append(hasil)
            print(f"   📄 {file.filename} -> Cluster {hasil}")

            multi_spectrum_data.append({
                "filename": file.filename,
                "cluster": hasil,
                "points": current_spectrum_points
            })
            
        except Exception as e:
            print(f"❌ Error Processing {file.filename}: {e}")
            continue 

    # --- HASIL AKHIR ---
    if not cluster_results:
        return {
            "status": "error", 
            "message": "Gagal proses. Pastikan CSV & Data Klinis benar.",
            "data": {"origin": "Error", "multi_spectrum_graph": []}
        }

    try:
        final_cluster = statistics.mode(cluster_results)
    except:
        final_cluster = cluster_results[0]

    return {
        "status": "sukses",
        "data": {
            "cluster_code": final_cluster,
            "origin": origin_dict.get(final_cluster, "Tidak Dikenal"),
            "bee": bee_dict.get(final_cluster, "-"),
            "feed": feed_dict.get(final_cluster, "-"),
            "content": content_dict.get(final_cluster, "-"),
            "peak": peak_dict.get(final_cluster, "-"),
            "algorithm_used": algo_name,
            "multi_spectrum_graph": multi_spectrum_data
        }
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)