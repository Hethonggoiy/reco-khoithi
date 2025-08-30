import tkinter as tk
from tkinter import messagebox
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

# ==========================
# 1. Đọc dữ liệu và huấn luyện mô hình
# ==========================
# Đọc dữ liệu từ file CSV
data = pd.read_csv("diem_hoc_sinh.csv")

# Giả sử dữ liệu có cột 'Khoi' là nhãn (A,B,C,D...) và các cột còn lại là điểm các môn
X = data.drop("Khoi", axis=1)
y = data["Khoi"]

# Chuẩn hóa dữ liệu
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train MLP để trích xuất đặc trưng
mlp = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000, random_state=42)
mlp.fit(X_scaled, y)

# Lấy đặc trưng từ tầng ẩn của MLP
def extract_features(X_input):
    hidden_layer = mlp.hidden_layer_sizes[0]
    # lấy hàm decision_function để lấy logit trước softmax
    return mlp.predict_proba(X_input)

X_features = extract_features(X_scaled)

# Train XGBoost trên đặc trưng
xgb = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
xgb.fit(X_features, y)

# ==========================
# 2. Giao diện Tkinter
# ==========================
subjects = list(X.columns)  # danh sách môn từ file CSV

root = tk.Tk()
root.title("Hệ thống gợi ý chọn khối thi (MLP + XGBoost)")
root.geometry("600x600")

title_label = tk.Label(root, text="Hệ thống gợi ý khối thi", font=("Arial", 16, "bold"))
title_label.pack(pady=10)

frame_input = tk.Frame(root)
frame_input.pack(pady=10)

entries = {}
for i, subj in enumerate(subjects):
    lbl = tk.Label(frame_input, text=f"Điểm {subj}:")
    lbl.grid(row=i, column=0, padx=5, pady=5, sticky="e")
    ent = tk.Entry(frame_input, width=10)
    ent.grid(row=i, column=1, padx=5, pady=5)
    entries[subj] = ent

result_label = tk.Label(root, text="Kết quả dự đoán:", font=("Arial", 12, "bold"))
result_label.pack(pady=10)
result_text = tk.Text(root, height=8, width=70)
result_text.pack()

def predict_block():
    try:
        data_input = []
        count_non_empty = 0
        for subj in subjects:
            val = entries[subj].get()
            if val.strip() != "":
                data_input.append(float(val))
                count_non_empty += 1
            else:
                data_input.append(np.nan)

        if count_non_empty < 3:
            messagebox.showwarning("Thiếu dữ liệu", "Vui lòng nhập ít nhất 3 môn!")
            return

        # Chuyển thành DataFrame để khớp cột
        df_input = pd.DataFrame([data_input], columns=subjects)

        # Bỏ qua các môn trống (NaN)
        for col in df_input.columns:
            if pd.isna(df_input[col][0]):
                df_input[col] = X[col].mean()  # thay bằng trung bình huấn luyện

        # Chuẩn hóa
        X_in_scaled = scaler.transform(df_input)

        # Trích xuất đặc trưng từ MLP
        features = extract_features(X_in_scaled)

        # Dự đoán bằng XGBoost
        pred = xgb.predict(features)[0]
        probs = xgb.predict_proba(features)[0]

        result_text.delete(1.0, tk.END)
        result_text.insert(tk.END, f"Khối thi dự đoán: {pred}\n\n")
        result_text.insert(tk.END, "Xác suất từng khối:\n")
        for label, p in zip(xgb.classes_, probs):
            result_text.insert(tk.END, f"  {label}: {p*100:.2f}%\n")

    except Exception as e:
        messagebox.showerror("Lỗi", f"Dữ liệu không hợp lệ!\n{e}")

btn_predict = tk.Button(root, text="Dự đoán", command=predict_block,
                        bg="green", fg="white", font=("Arial", 12))
btn_predict.pack(pady=10)

root.mainloop()
