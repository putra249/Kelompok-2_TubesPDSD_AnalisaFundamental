import streamlit as st
import yfinance as yf
import pandas as pd
import folium
import time
import streamlit.components.v1 as components
import plotly.express as px
import random
import os
import io 
import numpy as np
from folium.plugins import MarkerCluster

# 1. KONFIGURASI HALAMAN
st.set_page_config(
    page_title="Stock Explorer (IDX & SGX)",
    layout="wide",
    page_icon="🌏"
)

# 2. SESSION STATE
if "df" not in st.session_state:
    st.session_state.df = None

if "data_loaded" not in st.session_state:
    st.session_state.data_loaded = False

if "current_market" not in st.session_state:
    st.session_state.current_market = "IDX"

# 3. DATABASE KOORDINAT KOTA
CITY_COORDS = {
    "Jakarta": [-6.2088, 106.8456],
    "South Jakarta": [-6.2615, 106.8106],
    "Central Jakarta": [-6.1805, 106.8284],
    "North Jakarta": [-6.1214, 106.7741],
    "West Jakarta": [-6.1674, 106.7637],
    "Surabaya": [-7.2575, 112.7521],
    "Bandung": [-6.9175, 107.6191],
    "Medan": [3.5952, 98.6722],
    "Semarang": [-6.9667, 110.4167],
    "Palembang": [-2.9761, 104.7754],
    "Makassar": [-5.1477, 119.4328],
    "Batam": [1.0457, 104.0108],
    "Balikpapan": [-1.2379, 116.8529],
    "Tangerang": [-6.1702, 106.6403],
    "Bekasi": [-6.2383, 106.9756],
    "Singapore": [1.3521, 103.8198],
    "Jurong": [1.3329, 103.7436],
}

DEFAULT_COORD = [-6.1751, 106.8650] 
DEFAULT_COORD_SG = [1.3521, 103.8198] 

# 4. LOAD TICKER
def load_tickers(file_path):
    if not os.path.exists(file_path):
        return []

    with open(file_path, "r") as f:
        tickers = [x.strip().upper() for x in f if x.strip()]
    
    return tickers

# 5. FETCH DATA
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_data(ticker_list, market_type):
    data = []
    progress = st.progress(0)
    status = st.empty()
    total = len(ticker_list)
    error_log = [] 

    for i, ticker in enumerate(ticker_list):
        try:
            if market_type == "IDX":
                symbol = f"{ticker}.JK" if not ticker.endswith(".JK") else ticker
                default_geo = DEFAULT_COORD
            else:
                symbol = ticker 
                default_geo = DEFAULT_COORD_SG

            stock = yf.Ticker(symbol)
            

            try:
                info = stock.info
            except Exception as e:

                print(f"Gagal info {symbol}: {e}") 
                continue

            #Cek harga
            price = (
                info.get("currentPrice")
                or info.get("regularMarketPrice")
                or info.get("previousClose")
            )

            if not price:
                continue

            # --- Data Lokasi ---
            city = info.get("city", "Unknown")
            
            if market_type == "SGX" and city == "Unknown":
                base = DEFAULT_COORD_SG
                city = "Singapore"
            else:
                base = CITY_COORDS.get(city, default_geo)
            
            lat = base[0] + random.uniform(-0.02, 0.02)
            lon = base[1] + random.uniform(-0.02, 0.02)

            # --- Data Fundamental ---
            roe = info.get('returnOnEquity', 0)
            der = info.get('debtToEquity', 0)
            pbv = info.get('priceToBook', 0)
            rev_growth = info.get('revenueGrowth', 0)
            eps = info.get('trailingEps', 0)
            mcap = info.get('marketCap', 0)
            currency = info.get('currency', 'N/A')

            data.append({
                "Ticker": ticker,
                "Nama": info.get("longName", ticker),
                "Sektor": info.get("sector", "Uncategorized"),
                "Kota": city,
                "Lat": lat,
                "Lon": lon,
                "Harga": price,
                "Mata Uang": currency,
                "MarketCap": mcap,
                "Volume": info.get("volume", 0),
                "ROE": roe,
                "DER": der,
                "PBV": pbv,
                "RevGrowth": rev_growth,
                "EPS": eps
            })

            progress.progress((i + 1) / total)
            status.text(f"Fetching {i+1}/{total} : {symbol}")
            
            time.sleep(0.5) 

        except Exception as e:
            print(f"Error fetching {ticker}: {str(e)}")
            error_log.append(f"{ticker}: {str(e)}")
            continue

    progress.empty()
    status.empty()
    
    if not data:
        if error_log:
            st.error(f"Terjadi error pada {len(error_log)} emiten. Cek logs console.")
        return pd.DataFrame()
        
    return pd.DataFrame(data)
# 6. LOGIKA ANALISIS
def calculate_analysis(df):
    if df.empty:
        return df

    df_anal = df.copy()
    df_anal = df_anal.fillna(0)

    # 1. Fair Value (Graham Number)
    def get_fair_value(row):
        bvps = row['Harga'] / row['PBV'] if row['PBV'] > 0 else 0
        eps = row['EPS']
        if eps > 0 and bvps > 0:
            try:
                val = np.sqrt(22.5 * eps * bvps)
                return round(val, 2)
            except:
                return 0
        return 0

    df_anal['Fair_Value'] = df_anal.apply(get_fair_value, axis=1)

    # 2. MOS
    df_anal['MOS'] = df_anal.apply(
        lambda x: (x['Fair_Value'] - x['Harga']) / x['Fair_Value'] 
        if x['Fair_Value'] > 0 else 0, 
        axis=1
    )

    # 3. Score
    def get_score(row):
        score = 0
        limit_cap = 5_000_000_000_000 if row['Mata Uang'] == 'IDR' else 500_000_000
        if 0 < row['MarketCap'] < limit_cap: score += 1
        if row['ROE'] > 0.15: score += 1
        if 0 < row['DER'] < 100: score += 1
        if row['RevGrowth'] > 0.15: score += 1
        if row['MOS'] > 0.20: score += 1
        return score

    df_anal['Score'] = df_anal.apply(get_score, axis=1)
    df_anal['MOS %'] = df_anal['MOS'].apply(lambda x: f"{x:.2%}")
    
    return df_anal

# 7. UI UTAMA
st.title("🌏 Market Explorer & Valuation")

# --- SIDEBAR ---
st.sidebar.header("🎛️ Pengaturan Data")

market_option = st.sidebar.selectbox(
    "Pilih Pasar Saham:",
    ("Indonesia (IDX)", "Singapore (SGX)")
)

if market_option == "Indonesia (IDX)":
    ticker_file = "tickers.txt"
    market_code = "IDX"
else:
    ticker_file = "tickers2.txt"
    market_code = "SGX"

all_tickers = load_tickers(ticker_file)

if not all_tickers:
    st.sidebar.error(f"File {ticker_file} tidak ditemukan atau kosong!")
else:
    menu_option = st.sidebar.radio(
        "Pilih Mode Analisis:",
        ("Peta Sebaran (Geo)", "Analisis Fundamental (Valuasi)")
    )
    st.sidebar.divider()

    limit_options = [10, 50, 100, 200, "All (Slow!)"]
    selected_limit = st.sidebar.selectbox(
        "Jumlah Sampel Emiten:",
        limit_options,
        index=1
    )

    if selected_limit == "All (Slow!)":
        tickers_to_scan = all_tickers
    else:
        tickers_to_scan = all_tickers[:selected_limit]

    st.sidebar.caption(f"Sumber: {ticker_file}")
    st.sidebar.caption(f"Akan Diproses: {len(tickers_to_scan)}")

    if st.sidebar.button("Ambil Data"):
        if tickers_to_scan:
            if st.session_state.current_market != market_code:
                st.session_state.df = None
                st.session_state.current_market = market_code

            raw_df = fetch_data(tickers_to_scan, market_code)
            
            if not raw_df.empty:
                st.session_state.df = calculate_analysis(raw_df)
                st.session_state.data_loaded = True
            else:
                st.error("Gagal mengambil data.")
        else:
            st.error("Daftar ticker kosong.")

# --- DISPLAY LOGIC ---
if st.session_state.data_loaded and st.session_state.df is not None:
    df = st.session_state.df

    st.sidebar.subheader("Filter Tampilan")
    sectors = ["Semua"] + sorted(df["Sektor"].unique().tolist())
    selected_sector = st.sidebar.selectbox("Filter Sektor:", sectors)

    if selected_sector == "Semua":
        df_view = df
    else:
        df_view = df[df["Sektor"] == selected_sector]

    # MODE 1: PETA
    if menu_option == "Peta Sebaran (Geo)":
        st.subheader(f"🗺️ Peta Emiten ({market_code})")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            if market_code == "SGX":
                center_map = [1.3521, 103.8198]
                zoom = 11
            else:
                center_map = [-2.5489, 118.0149]
                zoom = 5

            m = folium.Map(location=center_map, zoom_start=zoom, tiles="CartoDB positron")
            cluster = MarkerCluster().add_to(m)

            for _, r in df_view.iterrows():
                color = "green" if r['Score'] >= 4 else "blue"
                popup = f"""
                <b>{r['Ticker']}</b> ({r['Score']}/5)<br>
                {r['Nama']}<hr>
                Harga: {r['Mata Uang']} {r['Harga']:,}<br>
                Kota: {r['Kota']}
                """
                folium.CircleMarker(
                    [r["Lat"], r["Lon"]],
                    radius=6,
                    popup=popup,
                    color=color,
                    fill=True,
                    fill_opacity=0.7,
                ).add_to(cluster)

            components.html(m._repr_html_(), height=500)

        with col2:
            st.subheader("📊 Komposisi Sektor")
            fig_pie = px.pie(df_view, names="Sektor", hole=0.4)
            st.plotly_chart(fig_pie, use_container_width=True)

        # Grafik Bawah
        st.divider()
        col3, col4 = st.columns(2)

        with col3:
            st.subheader("Top 10 Kota")
            if "Kota" in df_view.columns:
                city_count = df_view.groupby("Kota").size().reset_index(name="Count")
                city_count = city_count.sort_values("Count", ascending=False).head(10)
                fig_city = px.bar(city_count, x="Count", y="Kota", orientation="h", text_auto=True)
                fig_city.update_layout(yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(fig_city, use_container_width=True)

        with col4:
            st.subheader("Top Market Cap")
            if "MarketCap" in df_view.columns:
                top_mcap = df_view.sort_values("MarketCap", ascending=False).head(10)
                fig_mcap = px.bar(top_mcap, x="MarketCap", y="Ticker", orientation="h", text_auto=".2s")
                fig_mcap.update_layout(yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(fig_mcap, use_container_width=True)

    # MODE 2: FUNDAMENTAL (UPDATED WITH DOWNLOAD)
    elif menu_option == "Analisis Fundamental (Valuasi)":
        st.subheader(f"Valuasi & Scoring ({market_code})")
        
        col_m1, col_m2, col_m3 = st.columns(3)
        undervalued_count = len(df_view[df_view['MOS'] > 0.2])
        high_score_count = len(df_view[df_view['Score'] >= 4])
        
        col_m1.metric("Total Emiten", len(df_view))
        col_m2.metric("Undervalued (MOS > 20%)", undervalued_count)
        col_m3.metric("High Quality (Score ≥ 4)", high_score_count)
        
        st.divider()

        min_score = st.slider("Filter Minimum Score:", 0, 5, 0)
        df_display = df_view[df_view['Score'] >= min_score].sort_values(by=['Score', 'MOS'], ascending=False)
        
        st.write(f"Menampilkan {len(df_display)} emiten:")
        
        #FITUR DOWNLOAD EXCEL
        if not df_display.empty:
            buffer = io.BytesIO()
            
            #kolom yang didownload (biar sama dengan tabel di layar)
            cols_to_save = [
                "Ticker", "Nama", "Mata Uang", "Score", "Harga", "Fair_Value", 
                "MOS %", "ROE", "DER", "RevGrowth", "Sektor"
            ]
            
            with pd.ExcelWriter(buffer, engine='xlsxwriter') as writer:
                # Simpan hanya kolom yang relevan
                df_display[cols_to_save].to_excel(writer, index=False, sheet_name='Valuation')
                
                # Ambil objek workbook & worksheet untuk akses fitur formatting
                workbook = writer.book
                worksheet = writer.sheets['Valuation']
                
                #FORMAT EXCEL
                fmt_currency = workbook.add_format({'num_format': '#,##0', 'align': 'right'}) # 10,000
                fmt_percent  = workbook.add_format({'num_format': '0.00%', 'align': 'right'}) # 15.50%
                fmt_decimal  = workbook.add_format({'num_format': '0.00', 'align': 'right'})  # 1.55
                fmt_header   = workbook.add_format({'bold': True, 'align': 'center', 'bg_color': '#D3D3D3', 'border': 1})
                
                #FORMAT KOLOM
                for i, col in enumerate(cols_to_save):
                    # Default width & format
                    col_width = 15
                    cell_format = None
                    
                    # Logika Format per Kolom
                    if col in ["Harga", "Fair_Value"]:
                        cell_format = fmt_currency
                        col_width = 15
                    elif col in ["ROE", "RevGrowth", "MOS"]:
                        cell_format = fmt_percent
                        col_width = 12
                    elif col in ["DER", "Score"]:
                        cell_format = fmt_decimal
                        col_width = 10
                    elif col == "Nama":
                        col_width = 35
                        
                    #lebar dan format kolom
                    worksheet.set_column(i, i, col_width, cell_format)
                    #format header
                    worksheet.write(0, i, col, fmt_header)

            download_data = buffer.getvalue()
            
            st.download_button(
                label="📥 Download Excel",
                data=download_data,
                file_name=f"Stock_Analysis_{market_code}.xlsx",
                mime="application/vnd.ms-excel"
            )
        # ----------------------------

        #FORMAT TAMPILAN ---
        format_mapping = {
            "Harga": "{:,.0f}",       
            "Fair_Value": "{:,.0f}",  
            "ROE": "{:.2%}",          
            "RevGrowth": "{:.2%}",    
            "DER": "{:,.2f}",         
            "Score": "{:.0f}"         
        }

        st.dataframe(
            df_display[[
                "Ticker", "Nama", "Mata Uang", "Score", "Harga", "Fair_Value", "MOS %", 
                "ROE", "DER", "RevGrowth", "Sektor"
            ]].style
            .background_gradient(subset=['Score'], cmap='Greens')
            .format(format_mapping),  # <--- Bagian ini yang merapikan angka
            use_container_width=True
        )

        st.subheader("📉 Harga vs Fair Value")
        df_chart = df_display[df_display['Fair_Value'] < df_display['Harga'] * 5] 
        
        fig_scatter = px.scatter(
            df_chart,
            x="Harga",
            y="Fair_Value",
            color="Score",
            hover_data=["Ticker", "Mata Uang", "MOS %"],
            labels={"Harga": "Harga Pasar", "Fair_Value": "Graham Fair Value"}
        )
        fig_scatter.add_shape(
            type="line", line=dict(dash="dash", color="red"),
            x0=0, y0=0, x1=df_chart['Harga'].max(), y1=df_chart['Harga'].max()
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

else:
    st.info("Pilih Pasar (Indonesia/Singapore) dan klik **'Ambil Data Terbaru'** di sidebar.")
