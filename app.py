import streamlit as st
import numpy as np
import time
import matplotlib.pyplot as plt # Library untuk grafik MSE [cite: 133, 134]

# ==========================================
# MODEL 1: PERCEPTRON (Deteksi Ganti Kartu)
# ==========================================
class SimplePerceptron:
    def __init__(self):
        self.weights = np.random.rand(2)
        self.bias = np.random.rand(1)
        self.lr = 0.1
        self.X = np.array([[0.8, 0.9], [0.1, 0.2], [0.7, 0.1], [0.2, 0.8]])
        self.y = np.array([1, 0, 1, 0])
        self.history_loss = [] # Menyimpan error per epoch [cite: 135]
        
    def train(self, epochs=100):
        for epoch in range(epochs): # [cite: 137]
            total_error = 0
            for i in range(len(self.X)):
                activation = np.dot(self.X[i], self.weights) + self.bias
                prediction = 1 if activation >= 0.5 else 0 
                
                error = self.y[i] - prediction
                self.weights += self.lr * error * self.X[i]
                self.bias += self.lr * error
                
                total_error += error**2
            
            # Hitung MSE (rata-rata error kuadrat) untuk perceptron
            mse = total_error / len(self.X)
            self.history_loss.append(mse) # [cite: 141]

    def predict(self, inputs):
        activation = np.dot(inputs, self.weights) + self.bias
        return 1 if activation >= 0.5 else 0

# ==========================================
# MODEL 2: BACKPROPAGATION (Rekomendasi)
# ==========================================
class ProviderBackprop:
    def __init__(self):
        self.w1 = np.random.uniform(size=(2, 3))
        self.b1 = np.random.uniform(size=(1, 3))
        self.w2 = np.random.uniform(size=(3, 1))
        self.b2 = np.random.uniform(size=(1, 1))
        self.X = np.array([[0.9, 0.2], [0.2, 0.9], [0.8, 0.4], [0.3, 0.8]])
        self.y = np.array([[1], [0], [1], [0]])
        self.lr = 0.1
        self.history_loss = [] # Menyimpan error per epoch [cite: 135]

    def sigmoid(self, x): return 1 / (1 + np.exp(-x))
    def sigmoid_deriv(self, x): return x * (1 - x)

    def train(self, epochs=5000): # [cite: 137]
        for _ in range(epochs):
            hl_act = np.dot(self.X, self.w1) + self.b1
            hl_out = self.sigmoid(hl_act)
            out_act = np.dot(hl_out, self.w2) + self.b2
            pred_out = self.sigmoid(out_act)
            
            error = self.y - pred_out
            # Hitung MSE untuk epoch saat ini [cite: 139]
            mse = np.mean(np.square(error)) # [cite: 140]
            self.history_loss.append(mse) # [cite: 141]
            
            d_pred = error * self.sigmoid_deriv(pred_out)
            err_hl = d_pred.dot(self.w2.T)
            d_hl = err_hl * self.sigmoid_deriv(hl_out)
            
            self.w2 += hl_out.T.dot(d_pred) * self.lr
            self.b2 += np.sum(d_pred, axis=0, keepdims=True) * self.lr
            self.w1 += self.X.T.dot(d_hl) * self.lr
            self.b1 += np.sum(d_hl, axis=0, keepdims=True) * self.lr

    def predict(self, input_data):
        hl_act = np.dot(input_data, self.w1) + self.b1
        hl_out = self.sigmoid(hl_act)
        out_act = np.dot(hl_out, self.w2) + self.b2
        return self.sigmoid(out_act)

# ==========================================
# USER INTERFACE DENGAN STREAMLIT
# ==========================================
st.set_page_config(page_title="Cellular Optimizer", page_icon="📱")
st.title("📱 Smart Cellular Assistant")
st.markdown("Aplikasi berbasis JST untuk menganalisis dan merekomendasikan provider seluler Anda.")

@st.cache_resource
def load_models():
    p_model = SimplePerceptron()
    p_model.train(epochs=200) # Epoch kecil untuk perceptron
    b_model = ProviderBackprop()
    b_model.train(epochs=5000) # Epoch besar untuk konvergensi backprop
    return p_model, b_model

perceptron, backprop = load_models()

# --- BAGIAN VISUALISASI GRAFIK DI UI ---
with st.expander("📊 Lihat Analisis Kinerja Model (Grafik MSE)"):
    st.write("Grafik di bawah ini menunjukkan proses pembelajaran JST dalam menekan tingkat kesalahan (error)[cite: 153, 154].")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Grafik Perceptron
        fig_p, ax_p = plt.subplots(figsize=(5, 3))
        ax_p.plot(perceptron.history_loss, color='red')
        ax_p.set_title('Penurunan Error Perceptron')
        ax_p.set_xlabel('Epochs')
        ax_p.set_ylabel('MSE')
        ax_p.grid(True, linestyle='--', alpha=0.6) # [cite: 148]
        st.pyplot(fig_p)

    with col2:
        # Grafik Backpropagation
        fig_b, ax_b = plt.subplots(figsize=(5, 3)) # [cite: 143]
        ax_b.plot(backprop.history_loss, color='blue', linewidth=2) # [cite: 144]
        ax_b.set_title('Penurunan Error Backpropagation') # [cite: 145]
        ax_b.set_xlabel('Epochs') # [cite: 146]
        ax_b.set_ylabel('MSE') # [cite: 147]
        ax_b.grid(True, linestyle='--', alpha=0.6) # [cite: 148]
        st.pyplot(fig_b)

st.divider()

# --- INPUT USER ---
st.sidebar.header("Tahap 1: Evaluasi Kartu Saat Ini")
gangguan = st.sidebar.slider("Frekuensi Sinyal Hilang (0=Jarang, 1=Sering)", 0.0, 1.0, 0.5)
harga = st.sidebar.slider("Kenaikan Harga Paket (0=Tetap, 1=Naik Drastis)", 0.0, 1.0, 0.5)

st.sidebar.header("Tahap 2: Kebutuhan Anda")
budget = st.sidebar.slider("Budget Bulanan (Skala 0-1)", 0.0, 1.0, 0.5)
kuota = st.sidebar.slider("Kebutuhan Kuota (Skala 0-1)", 0.0, 1.0, 0.5)

# --- TOMBOL ANALISIS ---
if st.button("Mulai Analisis JST"):
    with st.spinner("Jaringan Saraf Tiruan sedang menghitung..."):
        time.sleep(1)
        
        hasil_evaluasi = perceptron.predict(np.array([gangguan, harga]))
        
        st.subheader("1. Hasil Evaluasi Jaringan (Perceptron)")
        if hasil_evaluasi == 1:
            st.error("🚨 **Peringatan!** Berdasarkan data, Anda sebaiknya GANTI PROVIDER.")
        else:
            st.success("✅ Kartu Anda saat ini masih AMAN dan layak dipertahankan.")
            
        hasil_rekomendasi = backprop.predict(np.array([[budget, kuota]]))[0][0]
        prob_premium = hasil_rekomendasi * 100
        
        st.subheader("2. Rekomendasi Provider (Backpropagation)")
        if hasil_rekomendasi >= 0.5:
            st.info(f"✨ **Rekomendasi: Provider Premium (Cth: Telkomsel/Indosat)** \nProbabilitas kecocokan: {prob_premium:.1f}%")
        else:
            prob_budget = (1 - hasil_rekomendasi) * 100
            st.warning(f"💸 **Rekomendasi: Provider Kategori Budget (Cth: Tri/Axis)** \nProbabilitas kecocokan: {prob_budget:.1f}%")