# kmp.py
def KMP_search(text, pattern):
    n = len(text)
    m = len(pattern)
    lps = [0] * m  # Longest Prefix Suffix (LPS) array

    # Preprocessing pattern untuk membangun LPS (Longest Prefix Suffix)
    j = 0
    for i in range(1, m):
        if pattern[i] == pattern[j]:
            j += 1
            lps[i] = j
        else:
            if j != 0:
                j = lps[j-1]
                i -= 1
            else:
                lps[i] = 0

    # Matching text dengan pattern menggunakan LPS
    i = 0  # index text
    j = 0  # index pattern
    while i < n:
        if pattern[j] == text[i]:
            i += 1
            j += 1

        if j == m:
            return i - j  # Menemukan kecocokan

        elif i < n and pattern[j] != text[i]:
            if j != 0:
                j = lps[j-1]
            else:
                i += 1

    return -1  # Tidak ada kecocokan