import streamlit as st
import numpy as np
import time
import matplotlib.pyplot as plt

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
        self.history_loss = []
        
    def train(self, epochs=100):
        for epoch in range(epochs):
            total_error = 0
            for i in range(len(self.X)):
                # Forward
                activation = np.dot(self.X[i], self.weights) + self.bias
                prediction = 1 if activation >= 0.5 else 0 
                
                # Update bobot
                error = self.y[i] - prediction
                self.weights += self.lr * error * self.X[i]
                self.bias += self.lr * error
                total_error += error**2
                
            mse = total_error / len(self.X)
            self.history_loss.append(mse)

    def predict(self, inputs):
        activation = np.dot(inputs, self.weights) + self.bias
        return 1 if activation >= 0.5 else 0

# ==========================================
# MODEL 2: LVQ (Rekomendasi Kategori Provider)
# ==========================================
class ProviderLVQ:
    def __init__(self):
        # 3 Kelas Prototipe: 0=Mendang-Mending, 1=Sultan, 2=Fleksibel
        # Inisialisasi 3 prototipe (bobot) acak dengan 2 fitur (Budget, Kuota)
        self.weights = np.random.rand(3, 2)
        self.lr = 0.1
        
        # Dataset Training (Pola Provider)
        self.X = np.array([
            [0.2, 0.9], [0.1, 0.8], # Target 0: Budget minim, kuota max
            [0.9, 0.8], [0.8, 0.9], # Target 1: Budget besar, kuota max
            [0.5, 0.5], [0.4, 0.6]  # Target 2: Budget sedang, kuota sedang
        ])
        self.y = np.array([0, 0, 1, 1, 2, 2])
        self.history_loss = []

    def train(self, epochs=300):
        for _ in range(epochs):
            for i in range(len(self.X)):
                x = self.X[i]
                target = self.y[i]
                
                # Menghitung jarak Euclidean ke setiap prototipe
                distances = [np.linalg.norm(x - w) for w in self.weights]
                winner = np.argmin(distances) # Mencari prototipe terdekat
                
                # Memperbarui bobot pemenang (Kompetisi)
                if winner == target:
                    self.weights[winner] += self.lr * (x - self.weights[winner])
                else:
                    self.weights[winner] -= self.lr * (x - self.weights[winner])
            
            # Menghitung MSE untuk grafik (Jarak error ke prototipe yang benar)
            epoch_loss = np.mean([np.sum((self.X[i] - self.weights[self.y[i]])**2) for i in range(len(self.X))])
            self.history_loss.append(epoch_loss)

    def predict(self, input_data):
        # Menentukan kategori dengan jarak terdekat dari input user
        distances = [np.linalg.norm(input_data - w) for w in self.weights]
        return np.argmin(distances)

# ==========================================
# USER INTERFACE DENGAN STREAMLIT
# ==========================================
st.set_page_config(page_title="Cellular Optimizer", page_icon="📱")
st.title("📱 Smart Cellular Assistant")
st.markdown("Aplikasi berbasis JST untuk menganalisis dan merekomendasikan provider seluler Anda.")

@st.cache_resource
def load_models():
    p_model = SimplePerceptron()
    p_model.train(epochs=100)
    l_model = ProviderLVQ()
    l_model.train(epochs=300) # LVQ konvergen lebih cepat
    return p_model, l_model

perceptron, lvq = load_models()

# --- GRAFIK MSE ---
with st.expander("📊 Lihat Analisis Kinerja Model (Grafik MSE)"):
    st.write("Grafik di bawah ini menunjukkan proses konvergensi JST dalam menekan error.")
    col1, col2 = st.columns(2)
    
    with col1:
        fig_p, ax_p = plt.subplots(figsize=(5, 3))
        ax_p.plot(perceptron.history_loss, color='red')
        ax_p.set_title('Penurunan Error Perceptron')
        ax_p.set_xlabel('Epochs')
        ax_p.grid(True, linestyle='--', alpha=0.6)
        st.pyplot(fig_p)

    with col2:
        fig_l, ax_l = plt.subplots(figsize=(5, 3))
        ax_l.plot(lvq.history_loss, color='blue', linewidth=2)
        ax_l.set_title('Penurunan Error LVQ')
        ax_l.set_xlabel('Epochs')
        ax_l.grid(True, linestyle='--', alpha=0.6)
        st.pyplot(fig_l)

st.divider()

# --- INPUT USER ---
st.sidebar.header("Tahap 1: Evaluasi Kartu Saat Ini")
gangguan = st.sidebar.slider("Frekuensi Sinyal Hilang (0=Jarang, 1=Sering)", 0.0, 1.0, 0.5)
harga = st.sidebar.slider("Kenaikan Harga Paket (0=Tetap, 1=Naik Drastis)", 0.0, 1.0, 0.5)

st.sidebar.header("Tahap 2: Kebutuhan Anda")
budget = st.sidebar.slider("Budget Bulanan (Skala 0-1)", 0.0, 1.0, 0.5)
kuota = st.sidebar.slider("Kebutuhan Kuota (Skala 0-1)", 0.0, 1.0, 0.5)

if st.button("Mulai Analisis JST"):
    with st.spinner("Jaringan Saraf Tiruan sedang menghitung..."):
        time.sleep(1)
        
        # Output Tahap 1
        hasil_evaluasi = perceptron.predict(np.array([gangguan, harga]))
        st.subheader("1. Hasil Evaluasi Jaringan (Perceptron)")
        if hasil_evaluasi == 1:
            st.error("🚨 **Peringatan!** Berdasarkan data, Anda sebaiknya GANTI PROVIDER.")
        else:
            st.success("✅ Kartu Anda saat ini masih AMAN dan layak dipertahankan.")
            
        # Output Tahap 2
        hasil_rekomendasi = lvq.predict(np.array([budget, kuota]))
        st.subheader("2. Rekomendasi Provider (LVQ)")
        
        if hasil_rekomendasi == 0:
            st.warning("💸 **Kategori Mendang-Mending (Cth: Tri/Axis)** \nCocok untuk budget ketat namun butuh kuota berlimpah untuk harian.")
        elif hasil_rekomendasi == 1:
            st.info("👑 **Kategori Sultan (Cth: Telkomsel/XL Prioritas)** \nCocok untuk budget besar yang memprioritaskan kualitas sinyal anti-lag.")
        else:
            st.success("🏄 **Kategori Fleksibel/Digital (Cth: By.U/Live.On)** \nCocok untuk budget menengah yang ingin fleksibilitas mengatur kuota.")