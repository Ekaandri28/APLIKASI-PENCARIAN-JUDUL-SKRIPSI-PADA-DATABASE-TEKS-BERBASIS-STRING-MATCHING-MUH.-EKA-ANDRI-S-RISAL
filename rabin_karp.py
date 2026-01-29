# rabin_karp.py
def rabin_karp_search(text, pattern):
    m = len(pattern)
    n = len(text)
    
    # Menggunakan hash untuk pola
    pattern_hash = hash(pattern)
    
    # Menghitung hash untuk window pertama (pertama kali m panjang dari teks)
    window_hash = hash(text[:m])
    
    for i in range(n - m + 1):
        # Jika hash cocok, lakukan pemeriksaan lebih lanjut
        if pattern_hash == window_hash:
            if text[i:i+m] == pattern:
                return i  # Menemukan kecocokan
        if i < n - m:
            # Update hash untuk window berikutnya
            window_hash = hash(text[i+1:i+m+1])
    
    return -1  # Tidak ada kecocokan