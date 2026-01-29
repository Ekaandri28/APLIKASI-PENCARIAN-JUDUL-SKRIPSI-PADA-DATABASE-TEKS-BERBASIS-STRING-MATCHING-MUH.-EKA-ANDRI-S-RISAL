import io
import re
import time
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # Use non-interactive backend to avoid threading issues
import matplotlib.pyplot as plt

from flask import Flask, request, redirect, url_for, render_template_string, send_file, flash

# Import algoritma dari file Anda
from rabin_karp import rabin_karp_search
from kmp import KMP_search
from boyer_moore import Boyer_Moore_search

app = Flask(__name__)
app.secret_key = "dev-secret-key"

# Cache dataset & hasil timing terakhir (untuk grafik)
DATASET = {
    "df": None,
    "source_name": None,
}

LAST_TIMES = {
    "query": None,
    "times": None,  # dict: algo -> avg_time
}

# =========================
# Utilities
# =========================
def preprocess_text_simple(text: str) -> str:
    """Preprocessing ringan untuk web: lower + hanya huruf + spasi rapi."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    tokens = re.findall(r"[^\W\d_]+", text, flags=re.UNICODE)
    return " ".join(tokens)


def ensure_dataset_loaded():
    if DATASET["df"] is None:
        # Coba load default bila ada
        try:
            df = pd.read_csv("data/dataset_skripsi_preprocessed.csv")
            if "title" not in df.columns:
                raise ValueError("CSV tidak memiliki kolom 'title'")
            DATASET["df"] = df
            DATASET["source_name"] = "data/dataset_skripsi_preprocessed.csv"
        except Exception:
            DATASET["df"] = None
            DATASET["source_name"] = None


def measure_avg_time_over_dataset(df: pd.DataFrame, query: str, algo_func):
    """Ukur rata-rata waktu eksekusi per-judul untuk 1 algoritma."""
    times = []
    results = []
    for title in df["title"]:
        start = time.time()
        idx = algo_func(title, query)
        times.append(time.time() - start)
        if idx != -1:
            results.append(title)
    avg_t = sum(times) / len(times) if times else 0.0
    return results, avg_t


# HANYA 3 ALGORITMA
ALGO_MAP = {
    "rabin_karp": ("Rabin-Karp", rabin_karp_search),
    "kmp": ("KMP", KMP_search),
    "boyer_moore": ("Boyer-Moore", Boyer_Moore_search),
}

# =========================
# UI Template (single-file)
# =========================
PAGE = """
<!doctype html>
<html lang="id">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Thesis Title Search • String Matching</title>
  <style>
    :root{
      --bg: #0b1220;
      --panel: rgba(255,255,255,.06);
      --panel2: rgba(255,255,255,.08);
      --border: rgba(255,255,255,.10);
      --text: rgba(255,255,255,.92);
      --muted: rgba(255,255,255,.65);
      --muted2: rgba(255,255,255,.55);
      --accent: #7c3aed; /* ungu */
      --accent2:#22c55e; /* hijau */
      --warn:#fb923c;
      --danger:#ef4444;
      --shadow: 0 18px 60px rgba(0,0,0,.35);
      --shadow2: 0 12px 30px rgba(0,0,0,.25);
      --radius: 18px;
    }

    *{box-sizing:border-box}
    body{
      margin:0;
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial, "Noto Sans", "Liberation Sans";
      color:var(--text);
      background:
        radial-gradient(1200px 600px at 20% -10%, rgba(124,58,237,.45), transparent 55%),
        radial-gradient(1000px 600px at 90% 0%, rgba(34,197,94,.25), transparent 55%),
        radial-gradient(900px 700px at 40% 120%, rgba(56,189,248,.18), transparent 60%),
        linear-gradient(180deg, #050816 0%, #0b1220 45%, #060b18 100%);
      min-height:100vh;
      padding:28px;
    }

    .container{max-width:1200px; margin:0 auto;}
    .topbar{
      display:flex; align-items:center; justify-content:space-between; gap:14px;
      padding:18px 18px;
      border:1px solid var(--border);
      background: linear-gradient(180deg, rgba(255,255,255,.08), rgba(255,255,255,.05));
      box-shadow: var(--shadow2);
      border-radius: calc(var(--radius) + 6px);
      position: sticky; top: 14px; backdrop-filter: blur(10px);
      z-index: 10;
    }
    .brand{display:flex; gap:12px; align-items:center;}
    .logo{
      width:44px; height:44px; border-radius:14px;
      background: radial-gradient(circle at 30% 30%, rgba(255,255,255,.22), transparent 55%),
                  linear-gradient(135deg, rgba(124,58,237,.9), rgba(34,197,94,.65));
      box-shadow: 0 12px 40px rgba(124,58,237,.25);
      border:1px solid rgba(255,255,255,.18);
    }
    .brand h1{font-size:16px; margin:0; letter-spacing:.2px;}
    .brand .sub{color:var(--muted); font-size:12px; margin-top:2px;}
    .badge{
      display:inline-flex; align-items:center; gap:6px;
      padding:6px 10px; border-radius:999px;
      background: rgba(255,255,255,.08);
      border:1px solid var(--border);
      color:var(--muted);
      font-size:12px;
      white-space:nowrap;
    }
    .dot{width:8px;height:8px;border-radius:999px;background: var(--accent2); box-shadow:0 0 0 4px rgba(34,197,94,.12)}
    .grid{
      margin-top:16px;
      display:grid;
      grid-template-columns: 1.05fr .95fr;
      gap:14px;
    }
    @media (max-width: 980px){
      .grid{grid-template-columns:1fr}
      .topbar{position: static}
      body{padding:18px}
    }

    .card{
      background: linear-gradient(180deg, rgba(255,255,255,.08), rgba(255,255,255,.05));
      border:1px solid var(--border);
      border-radius: var(--radius);
      box-shadow: var(--shadow2);
      padding:16px;
    }
    .card h2, .card h3{margin:0 0 10px 0;}
    .card h3{font-size:14px; letter-spacing:.2px;}
    .muted{color:var(--muted); font-size:13px; line-height:1.45}
    .muted code{color: rgba(255,255,255,.85)}
    .kpi{
      display:flex; gap:10px; flex-wrap:wrap; margin-top:10px;
    }
    .chip{
      display:inline-flex; align-items:center; gap:8px;
      padding:8px 10px; border-radius:999px;
      background: rgba(255,255,255,.07);
      border:1px solid var(--border);
      font-size:12px; color:var(--muted);
    }
    .chip b{color:var(--text); font-weight:650}
    .chip .mini{opacity:.9}
    .sep{height:1px;background:rgba(255,255,255,.10); margin:12px 0;}

    label{display:block; font-weight:650; font-size:12px; color:rgba(255,255,255,.84); margin:10px 0 6px}
    input[type="text"], select{
      width:100%;
      padding:11px 12px;
      border-radius: 14px;
      border:1px solid rgba(255,255,255,.14);
      background: rgba(10,14,25,.55);
      color: var(--text);
      outline:none;
      transition: .15s ease;
    }
    input[type="text"]:focus, select:focus{
      border-color: rgba(124,58,237,.45);
      box-shadow: 0 0 0 4px rgba(124,58,237,.18);
    }
    input[type="file"]{
      width:100%;
      padding:10px 12px;
      border-radius: 14px;
      border:1px dashed rgba(255,255,255,.20);
      background: rgba(10,14,25,.35);
      color: var(--muted);
    }

    .actions{display:flex; gap:10px; align-items:center; margin-top:12px; flex-wrap:wrap;}
    .btn{
      display:inline-flex; align-items:center; gap:8px;
      padding:10px 12px;
      border-radius: 14px;
      border:1px solid rgba(255,255,255,.14);
      background: rgba(255,255,255,.08);
      color: var(--text);
      cursor:pointer;
      transition: .15s ease;
      text-decoration:none;
      font-weight:650;
      font-size:13px;
    }
    .btn:hover{transform: translateY(-1px); background: rgba(255,255,255,.10);}
    .btn:active{transform: translateY(0px);}
    .btn.primary{
      border-color: rgba(124,58,237,.35);
      background: linear-gradient(135deg, rgba(124,58,237,.95), rgba(34,197,94,.60));
      box-shadow: 0 12px 40px rgba(124,58,237,.20);
    }
    .btn.secondary{background: rgba(255,255,255,.06);}
    .btn svg{width:16px;height:16px;opacity:.95}

    .flash{
      margin: 14px 0;
      padding: 12px 14px;
      border-radius: 16px;
      border: 1px solid rgba(251,146,60,.35);
      background: rgba(251,146,60,.12);
      color: rgba(255,255,255,.92);
      box-shadow: var(--shadow2);
    }

    .result-head{
      display:flex; justify-content:space-between; gap:12px; flex-wrap:wrap;
      align-items:flex-start;
    }
    .plot-wrap{
      margin-top:12px;
      border-radius: 16px;
      overflow:hidden;
      border:1px solid rgba(255,255,255,.10);
      background: rgba(0,0,0,.20);
    }
    .plot-wrap img{display:block; width:100%; height:auto;}

    table{
      width:100%;
      border-collapse: separate;
      border-spacing: 0;
      overflow:hidden;
      border-radius: 16px;
      border:1px solid rgba(255,255,255,.10);
      background: rgba(10,14,25,.35);
    }
    thead th{
      position: sticky; top:0;
      background: rgba(255,255,255,.06);
      backdrop-filter: blur(6px);
      border-bottom:1px solid rgba(255,255,255,.10);
      font-size:12px;
      text-transform: uppercase;
      letter-spacing: .08em;
      color: rgba(255,255,255,.72);
      padding:10px 12px;
      text-align:left;
    }
    tbody td{
      padding:10px 12px;
      border-bottom:1px solid rgba(255,255,255,.07);
      color: rgba(255,255,255,.88);
      font-size:13px;
      vertical-align: top;
    }
    tbody tr:nth-child(odd){background: rgba(255,255,255,.02);}
    tbody tr:hover{background: rgba(124,58,237,.08);}
    .nowrap{white-space:nowrap}
    .limit-note{margin-top:8px; color:var(--muted2); font-size:12px}

    .empty{
      padding:14px; border-radius: 16px;
      border:1px dashed rgba(255,255,255,.18);
      background: rgba(255,255,255,.04);
      color: var(--muted);
      line-height:1.5;
    }
    .checkbox{
      display:flex; align-items:center; gap:10px; margin-top:10px;
      color: var(--muted);
      font-size:13px;
    }
    .checkbox input{transform: scale(1.1);}
  </style>
</head>

<body>
<div class="container">

  {% with messages = get_flashed_messages() %}
    {% if messages %}
      {% for msg in messages %}
        <div class="flash">{{ msg }}</div>
      {% endfor %}
    {% endif %}
  {% endwith %}

  <div class="topbar">
    <div class="brand">
      <div class="logo"></div>
      <div>
        <h1>Aplikasi pencarian judul skripsi pada database teks berbasis • String Matching</h1>
        <div class="sub">Rabin–Karp • KMP • Boyer–Moore</div>
      </div>
    </div>

    <div class="badge">
      <span class="dot"></span>
      {% if dataset_name %}
        Dataset aktif: <b style="color:rgba(255,255,255,.92)">{{ dataset_name }}</b> • <b style="color:rgba(255,255,255,.92)">{{ rows }}</b> judul
      {% else %}
        Dataset: <b style="color:rgba(255,255,255,.92)">Belum ada</b> • Silakan upload CSV
      {% endif %}
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h3>Upload Dataset (CSV)</h3>
      <div class="muted">File CSV wajib memiliki kolom <code>title</code>. Anda bisa preprocessing agar hasil pencarian stabil.</div>
      <div class="sep"></div>

      <form method="post" action="{{ url_for('upload') }}" enctype="multipart/form-data">
        <label>File CSV</label>
        <input type="file" name="csvfile" accept=".csv" required>

        <div class="checkbox">
          <input type="checkbox" name="do_preprocess" checked>
          <div>
            <b style="color:rgba(255,255,255,.88)">Preprocess judul</b>
            <div class="muted" style="margin-top:2px">Lowercase + token huruf (mengabaikan tanda baca/angka) untuk konsistensi.</div>
          </div>
        </div>

        <div class="actions">
          <button class="btn primary" type="submit">
            <svg viewBox="0 0 24 24" fill="none">
              <path d="M12 3v10m0 0l4-4m-4 4L8 9" stroke="white" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
              <path d="M4 15v4a2 2 0 002 2h12a2 2 0 002-2v-4" stroke="white" stroke-width="2" stroke-linecap="round"/>
            </svg>
            Upload & Simpan
          </button>
          <span class="muted">Disimpan ke <code>data/dataset_skripsi_preprocessed.csv</code> bila folder tersedia.</span>
        </div>
      </form>
    </div>

    <div class="card">
      <h3>Pencarian Judul</h3>
      <div class="muted">Masukkan kata kunci, pilih algoritma, lalu sistem menampilkan judul yang match + statistik waktu.</div>
      <div class="sep"></div>

      <form method="post" action="{{ url_for('search') }}">
        <label>Kata Kunci</label>
        <input type="text" name="query" placeholder="contoh: BiLSTM dan BERTopic" required value="{{ last_query or '' }}">

        <label>Algoritma</label>
        <select name="algo">
          {% for k,v in algos.items() %}
            <option value="{{ k }}" {% if selected_algo==k %}selected{% endif %}>{{ v }}</option>
          {% endfor %}
        </select>

        <div class="actions">
          <button class="btn primary" type="submit">
            <svg viewBox="0 0 24 24" fill="none">
              <path d="M11 19a8 8 0 100-16 8 8 0 000 16z" stroke="white" stroke-width="2"/>
              <path d="M21 21l-4.35-4.35" stroke="white" stroke-width="2" stroke-linecap="round"/>
            </svg>
            Cari
          </button>

          <a class="btn secondary" href="{{ url_for('index') }}">
            <svg viewBox="0 0 24 24" fill="none">
              <path d="M3 12a9 9 0 0115.36-6.36M21 12a9 9 0 01-15.36 6.36" stroke="white" stroke-width="2" stroke-linecap="round"/>
              <path d="M3 4v6h6" stroke="white" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
              <path d="M21 20v-6h-6" stroke="white" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
            Reset
          </a>
        </div>
      </form>

      {% if result_block %}
        <div class="sep"></div>
        <div class="result-head">
          <div>
            <div style="font-weight:750; font-size:14px;">Ringkasan Eksekusi</div>
            <div class="muted">Query: <b style="color:rgba(255,255,255,.92)">{{ result_block.query }}</b></div>

            <div class="kpi">
              <div class="chip">
                <span class="mini">Algoritma</span> <b>{{ result_block.algo_name }}</b>
              </div>
              <div class="chip">
                <span class="mini">Avg Time</span> <b>{{ "%.6f"|format(result_block.avg_time) }}</b> detik
              </div>
              <div class="chip">
                <span class="mini">Jumlah Match</span> <b>{{ result_block.count }}</b>
              </div>
            </div>
          </div>

          <div style="min-width:280px; flex:1;">
            <div class="muted" style="margin-bottom:8px;"><b>Perbandingan Avg Time (3 metode)</b></div>
            <div class="plot-wrap">
              <img src="{{ url_for('plot_times') }}" alt="Grafik waktu">
            </div>
          </div>
        </div>
      {% endif %}
    </div>
  </div>

  {% if result_block %}
    <div class="card" style="margin-top:14px;">
      <div style="display:flex; justify-content:space-between; gap:10px; flex-wrap:wrap; align-items:flex-end;">
        <div>
          <h3 style="margin:0;">Daftar Judul yang Cocok</h3>
          <div class="muted">Menampilkan maksimum 200 hasil untuk menjaga performa web.</div>
        </div>
        <div class="badge">
          <span style="width:8px;height:8px;border-radius:999px;background: rgba(124,58,237,.9);"></span>
          Results preview
        </div>
      </div>

      <div class="sep"></div>

      {% if result_block.results %}
        <table>
          <thead>
            <tr>
              <th style="width:72px;">No</th>
              <th>Judul</th>
            </tr>
          </thead>
          <tbody>
            {% for t in result_block.results %}
              <tr>
                <td class="nowrap">{{ loop.index }}</td>
                <td>{{ t }}</td>
              </tr>
            {% endfor %}
          </tbody>
        </table>
        <div class="limit-note">Jika ingin semua hasil diekspor ke CSV/Excel, saya bisa tambahkan tombol “Export Results”.</div>
      {% else %}
        <div class="empty">
          Tidak ada judul yang cocok untuk query ini. <br>
          Coba gunakan kata kunci yang lebih pendek, atau pastikan dataset telah dipreprocess.
        </div>
      {% endif %}
    </div>
  {% endif %}

  {% if not result_block %}
    <div class="card" style="margin-top:14px;">
      <h3 style="margin-top:0;">Petunjuk Cepat</h3>
      <div class="muted">
        1) Upload dataset CSV (kolom <code>title</code>) → 2) Masukkan kata kunci → 3) Pilih algoritma → 4) Klik <b>Cari</b>. <br>
        Sistem akan menampilkan judul yang match, statistik waktu eksekusi, dan grafik perbandingan 3 metode.
      </div>
    </div>
  {% endif %}

</div>
</body>
</html>
"""

# =========================
# Routes
# =========================
@app.route("/", methods=["GET"])
def index():
    ensure_dataset_loaded()
    df = DATASET["df"]
    dataset_name = DATASET["source_name"]
    rows = int(df.shape[0]) if df is not None else 0
    return render_template_string(
        PAGE,
        dataset_name=dataset_name,
        rows=rows,
        algos={k: v[0] for k, v in ALGO_MAP.items()},
        selected_algo="kmp",
        result_block=None,
        last_query=None,
    )

@app.route("/upload", methods=["POST"])
def upload():
    f = request.files.get("csvfile")
    if not f:
        flash("File CSV tidak ditemukan.")
        return redirect(url_for("index"))

    raw = f.read()

    def try_read_csv(data: bytes):
        encodings = ["utf-8-sig", "utf-8", "latin1"]
        seps = [None, ",", ";", "\t", "|"]

        last_err = None
        for enc in encodings:
            for sep in seps:
                try:
                    df = pd.read_csv(
                        io.BytesIO(data),
                        encoding=enc,
                        sep=sep,
                        engine="python",
                        on_bad_lines="skip",
                    )
                    if df is not None and df.shape[1] >= 1 and df.shape[0] >= 1:
                        return df, enc, sep
                except Exception as e:
                    last_err = e
        raise last_err

    try:
        df, used_enc, used_sep = try_read_csv(raw)
    except Exception as e:
        flash(f"Gagal membaca CSV: {e}")
        flash("Tip: pastikan CSV dipisah koma/semicolon dan judul yang mengandung koma berada dalam tanda kutip.")
        return redirect(url_for("index"))

    df.columns = [str(c).strip() for c in df.columns]

    if "title" not in df.columns:
        candidates = [c for c in df.columns if "judul" in c.lower()]
        if candidates:
            df = df.rename(columns={candidates[0]: "title"})
        else:
            df = df.rename(columns={df.columns[0]: "title"})

    df["title"] = df["title"].astype(str).fillna("")

    do_preprocess = request.form.get("do_preprocess") is not None
    if do_preprocess:
        df["title"] = df["title"].apply(preprocess_text_simple)

    df = df[df["title"].str.strip() != ""].reset_index(drop=True)

    DATASET["df"] = df
    DATASET["source_name"] = "data/dataset_skripsi_preprocessed.csv"

    try:
        import os
        os.makedirs("data", exist_ok=True)
        df.to_csv("data/dataset_skripsi_preprocessed.csv", index=False, encoding="utf-8")
    except Exception:
        DATASET["source_name"] = "uploaded_dataset.csv"

    sep_label = "auto" if used_sep is None else repr(used_sep)
    flash(f"Upload berhasil ✅ ({df.shape[0]} judul). Parsing: encoding={used_enc}, sep={sep_label}.")
    return redirect(url_for("index"))

@app.route("/search", methods=["POST"])
def search():
    ensure_dataset_loaded()
    df = DATASET["df"]
    if df is None:
        flash("Dataset belum ada. Silakan upload CSV dulu.")
        return redirect(url_for("index"))

    query = request.form.get("query", "").strip()
    algo_key = request.form.get("algo", "kmp")
    if algo_key not in ALGO_MAP:
        algo_key = "kmp"

    query_proc = preprocess_text_simple(query)

    algo_name, algo_func = ALGO_MAP[algo_key]

    results, avg_t = measure_avg_time_over_dataset(df, query_proc, algo_func)

    # ukur 3 metode untuk grafik
    all_times = {}
    for k, (nm, fn) in ALGO_MAP.items():
        _, t = measure_avg_time_over_dataset(df, query_proc, fn)
        all_times[nm] = t

    LAST_TIMES["query"] = query
    LAST_TIMES["times"] = all_times

    results_display = results[:200]
    dataset_name = DATASET["source_name"]
    rows = int(df.shape[0])

    return render_template_string(
        PAGE,
        dataset_name=dataset_name,
        rows=rows,
        algos={k: v[0] for k, v in ALGO_MAP.items()},
        selected_algo=algo_key,
        last_query=query,
        result_block={
            "query": query,
            "algo_name": algo_name,
            "avg_time": avg_t,
            "count": len(results),
            "results": results_display,
        },
    )

@app.route("/plot_times", methods=["GET"])
def plot_times():
    # Jika belum ada pencarian, buat grafik kosong
    times = LAST_TIMES.get("times") or {
        "Rabin-Karp": 0,
        "KMP": 0,
        "Boyer-Moore": 0,
    }

    labels = list(times.keys())
    values = [times[k] for k in labels]

    fig = plt.figure(figsize=(8, 4.2))
    plt.bar(labels, values)
    plt.xticks(rotation=15, ha="right")
    plt.ylabel("Avg Execution Time (detik)")
    plt.title("Perbandingan Rata-rata Waktu Eksekusi (per query)")
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160)
    plt.close(fig)
    buf.seek(0)
    return send_file(buf, mimetype="image/png")

if __name__ == "__main__":
    app.run(debug=True)
