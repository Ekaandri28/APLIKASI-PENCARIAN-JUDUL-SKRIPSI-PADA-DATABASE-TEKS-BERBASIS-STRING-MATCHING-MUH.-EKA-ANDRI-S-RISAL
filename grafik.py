import pandas as pd
import time
import matplotlib.pyplot as plt
from rabin_karp import rabin_karp_search
from kmp import KMP_search
from boyer_moore import Boyer_Moore_search

# Fungsi untuk menghitung waktu eksekusi tiap algoritma
def measure_execution_time(algorithm, text, pattern):
    start_time = time.time()
    algorithm(text, pattern)
    return time.time() - start_time

# Fungsi Hybrid String Matching yang menggabungkan tiga algoritma
def hybrid_string_matching(text, pattern):
    # Langkah 1: Penyaringan kandidat menggunakan Rabin-Karp
    if rabin_karp_search(text, pattern) == -1:
        return -1  # Tidak ditemukan pada tahap pertama
    
    # Langkah 2: Pencocokan pola menggunakan KMP
    if KMP_search(text, pattern) == -1:
        return -1  # Tidak ditemukan pada tahap kedua
    
    # Langkah 3: Verifikasi akhir menggunakan Boyer-Moore
    return Boyer_Moore_search(text, pattern)

# Fungsi untuk mencari judul yang sesuai dengan query
def search_titles(query, df):
    results = []
    
    # Waktu eksekusi untuk tiap algoritma
    times_rabin_karp = []
    times_kmp = []
    times_boyer_moore = []
    
    for title in df['title']:  # Menggunakan kolom 'title' dari dataset
        found = False
        
        # Mengukur waktu eksekusi untuk Rabin-Karp
        start_rabin = time.time()
        if rabin_karp_search(title, query) != -1:
            found = True
        times_rabin_karp.append(time.time() - start_rabin)
        
        # Mengukur waktu eksekusi untuk KMP
        start_kmp = time.time()
        if KMP_search(title, query) != -1:
            found = True
        times_kmp.append(time.time() - start_kmp)
        
        # Mengukur waktu eksekusi untuk Boyer-Moore
        start_boyer = time.time()
        if Boyer_Moore_search(title, query) != -1:
            found = True
        times_boyer_moore.append(time.time() - start_boyer)
        
        # Tambahkan ke results hanya sekali jika ditemukan
        if found:
            results.append(title)

    # Menghitung waktu rata-rata eksekusi untuk setiap algoritma
    avg_time_rabin_karp = sum(times_rabin_karp) / len(times_rabin_karp) if times_rabin_karp else 0
    avg_time_kmp = sum(times_kmp) / len(times_kmp) if times_kmp else 0
    avg_time_boyer_moore = sum(times_boyer_moore) / len(times_boyer_moore) if times_boyer_moore else 0

    return results, avg_time_rabin_karp, avg_time_kmp, avg_time_boyer_moore

# Fungsi untuk menampilkan hasil
def display_results(results, avg_time_rabin_karp, avg_time_kmp, avg_time_boyer_moore):
    # Menampilkan hasil pencarian
    if results:
        print("\nHasil Pencarian:")
        for result in results:
            print(result)
    else:
        print("Tidak ditemukan judul yang relevan.")

    # Menampilkan waktu eksekusi untuk setiap algoritma
    print("\nTabel Perbandingan Waktu Eksekusi:")
    print(f"Rabin-Karp: {avg_time_rabin_karp:.5f} detik")
    print(f"KMP: {avg_time_kmp:.5f} detik")
    print(f"Boyer-Moore: {avg_time_boyer_moore:.5f} detik")

# Fungsi untuk plot grafik
def plot_execution_times(queries, times_rabin_karp, times_kmp, times_boyer_moore):
    # Plotting Rabin-Karp
    plt.figure(figsize=(8, 6))
    plt.plot(queries, times_rabin_karp, label='Rabin-Karp', marker='o', color='blue')
    plt.xlabel('Queries')
    plt.ylabel('Execution Time (seconds)')
    plt.title('Execution Time for Rabin-Karp')
    plt.xticks(rotation=90)  # Rotate the x-axis labels for better readability
    plt.tight_layout()  # Adjust layout for better spacing
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plotting KMP
    plt.figure(figsize=(8, 6))
    plt.plot(queries, times_kmp, label='KMP', marker='o', color='green')
    plt.xlabel('Queries')
    plt.ylabel('Execution Time (seconds)')
    plt.title('Execution Time for KMP')
    plt.xticks(rotation=90)  # Rotate the x-axis labels for better readability
    plt.tight_layout()  # Adjust layout for better spacing
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plotting Boyer-Moore
    plt.figure(figsize=(8, 6))
    plt.plot(queries, times_boyer_moore, label='Boyer-Moore', marker='o', color='red')
    plt.xlabel('Queries')
    plt.ylabel('Execution Time (seconds)')
    plt.title('Execution Time for Boyer-Moore')
    plt.xticks(rotation=90)  # Rotate the x-axis labels for better readability
    plt.tight_layout()  # Adjust layout for better spacing
    plt.legend()
    plt.grid(True)
    plt.show()

# Daftar query untuk percobaan
queries = [
    "Sentimen Pembangunan Ibu Kota Nusantara", "BiLSTM dan BERTopic",
    "Ulasan Pengguna Netflix Indonesia", "Sensor MPU6050 dan Dumbbell Triceps",
    "Kinerja Native Android Kotlin dan Flutter", "Autentikasi Behavioral Biometrics",
    "Klasifikasi Penyakit Alzheimer Citra MRI", "Distraksi Pengemudi Extreme Gradient Boosting",
    "Human Centered Design Aplikasi Bumdes", "Tanya Jawab Closed-Domain Fatwa",
    "Prediksi Nefropati Algoritma Random Forest", "Klasifikasi Tanaman Obat Android",
    "Afinitas Ikatan Antibodi Antigen Vision Mamba", "Deteksi Resiko Kanker Serviks K-Nearest Neighbor",
    "Perbaikan Pengalaman Pengguna Website SMA", "Aksesibilitas Website WCAG Kabupaten Malang",
    "Pengenalan Plat Nomor Kendaraan CNN BiLSTM", "Aplikasi Pencarian Kata Boyer Moore",
    "Sentimen Makanan Manis TF-IDF Naive Bayes", "Penjadwalan Makan Otomatis Ibu Hamil Genetika"
]

# Menyimpan waktu eksekusi untuk setiap query dan metode
times_rabin_karp = []
times_kmp = []
times_boyer_moore = []

# Memastikan hanya 10 percobaan dilakukan
df = pd.read_csv('data/dataset_skripsi_preprocessed.csv')

for query in queries:
    print(f"\nPencarian untuk kata kunci: {query}")
    results, avg_time_rabin_karp, avg_time_kmp, avg_time_boyer_moore = search_titles(query, df)
    display_results(results, avg_time_rabin_karp, avg_time_kmp, avg_time_boyer_moore)
    
    # Menyimpan waktu eksekusi untuk plotting
    times_rabin_karp.append(avg_time_rabin_karp)
    times_kmp.append(avg_time_kmp)
    times_boyer_moore.append(avg_time_boyer_moore)

# Menampilkan grafik waktu eksekusi untuk setiap metode
plot_execution_times(queries, times_rabin_karp, times_kmp, times_boyer_moore)
