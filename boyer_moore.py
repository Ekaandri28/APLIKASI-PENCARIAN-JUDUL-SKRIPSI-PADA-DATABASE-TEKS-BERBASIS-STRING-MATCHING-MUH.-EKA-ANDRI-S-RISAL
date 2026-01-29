# boyer_moore.py
def Boyer_Moore_search(text, pattern):
    m = len(pattern)
    n = len(text)
    if m == 0 or n < m:
        return -1 if n < m else 0

    # Membuat tabel 'bad character shift' menggunakan dictionary
    bad_char = {}
    for i in range(m):
        bad_char[pattern[i]] = i

    s = 0  # Mulai pencocokan dari posisi pertama di teks
    while s <= n - m:
        j = m - 1
        while j >= 0 and pattern[j] == text[s + j]:
            j -= 1
        if j < 0:
            return s  # Pencocokan ditemukan
        else:
            # Periksa boundary sebelum mengakses text
            if s + j < n:
                char_shift = bad_char.get(text[s + j], -1)
                s += max(1, j - char_shift)
            else:
                s += max(1, j)
    return -1  # Tidak ada kecocokan