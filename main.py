import sys
from types import ModuleType
import io
import zipfile

# === 魔法修補：欺騙 pyrotd 讓它以為系統裡有 pkg_resources ===
fake_pkg = ModuleType('pkg_resources')
fake_pkg.get_distribution = lambda x: type('Mock', (), {'version': '1.0.0'})()
sys.modules['pkg_resources'] = fake_pkg
# ==========================================================

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import pyrotd


# --- 1. 核心演算法 (振幅相位分離、邊界外插防發散、基線修正) ---
def spectral_matching(time, acc, target_periods, target_sa, damping=0.05, max_iter=20, tol=0.05,
                      status_placeholder=None, progress_placeholder=None):
    dt = time[1] - time[0]
    n = len(acc)
    matched_acc = np.copy(acc)

    sort_ts = np.argsort(target_periods)
    safe_tp = target_periods[sort_ts]
    safe_tsa = target_sa[sort_ts]

    safe_tp = np.maximum(safe_tp, 0.001)
    target_freqs = 1.0 / safe_tp

    for iteration in range(max_iter):
        calc_resp = pyrotd.calc_spec_accels(dt, matched_acc, target_freqs, damping)
        pyrotd_interp = interp1d(calc_resp.osc_freq, calc_resp.spec_accel, bounds_error=False, fill_value="extrapolate")
        current_sa = pyrotd_interp(target_freqs)

        scale_factor = safe_tsa / current_sa
        max_error = np.max(np.abs(scale_factor - 1.0))

        if status_placeholder: status_placeholder.text(f"迭代 {iteration + 1}/{max_iter} | 誤差: {max_error:.4f}")
        if progress_placeholder: progress_placeholder.progress(min((iteration + 1) / max_iter, 1.0))

        if max_error <= tol: break

        fft_acc = np.fft.rfft(matched_acc)
        freqs = np.fft.rfftfreq(n, d=dt)

        sort_idx = np.argsort(target_freqs)
        fft_scale_interp = interp1d(
            target_freqs[sort_idx],
            scale_factor[sort_idx],
            kind='linear',
            bounds_error=False,
            fill_value=(scale_factor[sort_idx][0], scale_factor[sort_idx][-1])
        )
        fft_scale = fft_scale_interp(freqs)

        amplitude = np.abs(fft_acc)
        phase = np.angle(fft_acc)
        fft_acc_modified = (amplitude * fft_scale) * np.exp(1j * phase)

        matched_acc = np.fft.irfft(fft_acc_modified, n=n)
        matched_acc = matched_acc - np.mean(matched_acc)

    final_calc_resp = pyrotd.calc_spec_accels(dt, matched_acc, target_freqs, damping)
    final_pyrotd_interp = interp1d(final_calc_resp.osc_freq, final_calc_resp.spec_accel, bounds_error=False,
                                   fill_value="extrapolate")
    final_sa = final_pyrotd_interp(target_freqs)

    return matched_acc, final_sa, safe_tp, safe_tsa


def calc_spectrum(dt, acc, periods, damping):
    safe_tp = np.maximum(periods, 0.001)
    target_freqs = 1.0 / safe_tp
    resp = pyrotd.calc_spec_accels(dt, acc, target_freqs, damping)
    interp = interp1d(resp.osc_freq, resp.spec_accel, bounds_error=False, fill_value="extrapolate")
    return interp(target_freqs)


# --- 2. 耐震規範檢核：單向與雙向幾何均值 (無底限，允許真實縮小) ---
def calc_scale_factor_single(T1, target_periods, target_sa, orig_sa):
    mask = (target_periods >= 0.2 * T1) & (target_periods <= 1.5 * T1)
    if not np.any(mask): return 1.0
    return max(np.max(0.9 * target_sa[mask] / orig_sa[mask]), np.mean(target_sa[mask]) / np.mean(orig_sa[mask]))


def calc_scale_factor_bidirectional_gm(T1, target_periods, target_sa, orig_sa_x, orig_sa_y):
    mask = (target_periods >= 0.2 * T1) & (target_periods <= 1.5 * T1)
    if not np.any(mask): return 1.0

    gm_sa = np.sqrt(orig_sa_x * orig_sa_y)
    req_factor_1 = np.max(0.9 * target_sa[mask] / gm_sa[mask])
    req_factor_2 = np.mean(target_sa[mask]) / np.mean(gm_sa[mask])

    return max(req_factor_1, req_factor_2)


def load_uploaded_file(uploaded_file):
    filename = uploaded_file.name.lower()
    if filename.endswith('.csv'):
        return pd.read_csv(uploaded_file)
    elif filename.endswith('.xlsx'):
        return pd.read_excel(uploaded_file)
    return pd.read_csv(uploaded_file, sep=r'\s+', engine='python')


# --- 3. Streamlit 視窗介面設計 ---
st.set_page_config(page_title="反應譜擬合與縮放工具", layout="wide")
st.title("地震反應譜擬合程式 (支援雙軸幾何均值與全數據解析)")

if 'run_data' not in st.session_state:
    st.session_state['run_data'] = None

with st.sidebar:
    st.header("⚙️ 1. 基本參數設定")
    analysis_mode = st.radio("分析模式選擇：", ["單向地震波", "雙向地震波 (幾何均值)"])

    damping = st.slider("阻尼比 (Damping Ratio)", 0.01, 0.10, 0.05, 0.01)
    max_iter = st.number_input("最大迭代次數", value=15)
    tol = st.number_input("容許誤差 (Tol)", value=0.05)
    T1 = st.number_input("結構基本週期 T1 (sec)", value=1.0)

    st.markdown("---")
    st.header("📁 2. 資料來源")
    data_source = st.radio("選擇資料來源：", ["使用模擬測試資料", "上傳自訂檔案"])

    uploaded_ts = None;
    uploaded_gm_1 = None;
    uploaded_gm_2 = None

    if data_source == "上傳自訂檔案":
        st.info("💡 支援格式：CSV, Excel, TXT。第一欄為時間/週期，第二欄為數值。")
        uploaded_ts = st.file_uploader("🎯 上傳目標反應譜 (單檔)", type=['csv', 'xlsx', 'txt'])

        if analysis_mode == "單向地震波":
            uploaded_gm_1 = st.file_uploader("🌊 上傳原始地震波歷時", type=['csv', 'xlsx', 'txt'])
        else:
            uploaded_gm_1 = st.file_uploader("🌊 上傳 X向 原始地震波历时", type=['csv', 'xlsx', 'txt'])
            uploaded_gm_2 = st.file_uploader("🌊 上傳 Y向 原始地震波历时", type=['csv', 'xlsx', 'txt'])

    st.markdown("---")
    run_button = st.button("🚀 開始計算與分析", use_container_width=True)

# --- 4. 運算邏輯區塊 ---
if run_button:
    inputs_ready = False
    if data_source == "使用模擬測試資料":
        inputs_ready = True
    elif data_source == "上傳自訂檔案":
        if uploaded_ts is not None and uploaded_gm_1 is not None:
            if analysis_mode == "單向地震波" or uploaded_gm_2 is not None:
                inputs_ready = True

    if inputs_ready:
        try:
            if data_source == "使用模擬測試資料":
                raw_target_periods = np.logspace(-2, 1, 500)
                temp_sa = 0.5 * np.ones_like(raw_target_periods)
                temp_sa[raw_target_periods < 0.2] = 0.2 + 1.5 * raw_target_periods[raw_target_periods < 0.2]
                temp_sa[raw_target_periods > 1.0] = 0.5 / raw_target_periods[raw_target_periods > 1.0]
                raw_target_sa = temp_sa

                dt = 0.01
                time1 = np.arange(0, 20, dt)
                envelope1 = np.exp(-0.2 * time1) * (time1 ** 2)
                acc1 = np.random.normal(0, 0.1, len(time1)) * envelope1

                if analysis_mode == "雙向地震波 (幾何均值)":
                    time2 = np.copy(time1)
                    envelope2 = np.exp(-0.2 * time2) * (time2 ** 2)
                    acc2 = np.random.normal(0, 0.15, len(time2)) * envelope2  # 特意給不同的強度以利對比
                else:
                    time2, acc2 = None, None
            else:
                df_ts = load_uploaded_file(uploaded_ts)
                u_p, u_sa = df_ts.iloc[:, 0].values, df_ts.iloc[:, 1].values
                sort_idx = np.argsort(u_p);
                u_p, u_sa = u_p[sort_idx], u_sa[sort_idx]
                raw_target_periods = np.logspace(np.log10(max(0.001, u_p.min())), np.log10(u_p.max()), 500)
                raw_target_sa = interp1d(u_p, u_sa, bounds_error=False, fill_value=(u_sa[0], u_sa[-1]))(
                    raw_target_periods)

                df_gm1 = load_uploaded_file(uploaded_gm_1)
                time1, acc1 = df_gm1.iloc[:, 0].values, df_gm1.iloc[:, 1].values
                dt = time1[1] - time1[0]

                if analysis_mode == "雙向地震波 (幾何均值)":
                    df_gm2 = load_uploaded_file(uploaded_gm_2)
                    time2, acc2 = df_gm2.iloc[:, 0].values, df_gm2.iloc[:, 1].values
                else:
                    time2, acc2 = None, None

            st.write("🏃‍♂️ 正在擬合第一組地震波歷時...")
            status1 = st.empty();
            prog1 = st.progress(0)
            m_acc1, f_sa1, t_p, t_sa = spectral_matching(time1, acc1, raw_target_periods, raw_target_sa, damping,
                                                         int(max_iter), tol, status1, prog1)
            orig_sa1 = calc_spectrum(dt, acc1, t_p, damping)

            run_data = {
                'mode': analysis_mode, 'T1': T1, 'target_periods': t_p, 'target_sa': t_sa,
                'time1': time1, 'acc1': acc1, 'm_acc1': m_acc1, 'orig_sa1': orig_sa1, 'f_sa1': f_sa1
            }

            if analysis_mode == "單向地震波":
                sf = calc_scale_factor_single(T1, t_p, t_sa, orig_sa1)
                run_data['scale_factor'] = sf
            else:
                st.write("🏃‍♂️ 正在擬合第二組地震波歷時...")
                status2 = st.empty();
                prog2 = st.progress(0)
                m_acc2, f_sa2, _, _ = spectral_matching(time2, acc2, raw_target_periods, raw_target_sa, damping,
                                                        int(max_iter), tol, status2, prog2)
                orig_sa2 = calc_spectrum(dt, acc2, t_p, damping)

                sf = calc_scale_factor_bidirectional_gm(T1, t_p, t_sa, orig_sa1, orig_sa2)

                run_data.update({
                    'time2': time2, 'acc2': acc2, 'm_acc2': m_acc2, 'orig_sa2': orig_sa2, 'f_sa2': f_sa2,
                    'scale_factor': sf
                })

            st.session_state['run_data'] = run_data
            st.success("🎉 分析計算成功完成！資料已留存至面板。")

        except Exception as e:
            st.error(f"❌ 計算時發生錯誤：{e}")
    else:
        st.warning("⚠️ 請先將所需的地震波與目標反應譜資料準備齊全！")

# --- 5. 渲染與下載區塊 ---
if st.session_state['run_data'] is not None:
    d = st.session_state['run_data']
    mode, sf, current_T1 = d['mode'], d['scale_factor'], d['T1']

    st.markdown("---")
    st.markdown("### 📈 實務設計分析輸入指標")

    col_sf, col_pga1, col_pga2 = st.columns(3)
    col_sf.metric("📌 原始波線性縮放係數 (Scale Factor)", f"{sf:.4f}")

    if mode == "單向地震波":
        col_pga1.metric("PGA 原始值 (g)", f"{np.max(np.abs(d['acc1'])):.4f}")
        col_pga2.metric("PGA 擬合後 (g)", f"{np.max(np.abs(d['m_acc1'])):.4f}")
    else:
        col_pga1.metric("PGA 原始值 (X向 / Y向)", f"{np.max(np.abs(d['acc1'])):.3f} / {np.max(np.abs(d['acc2'])):.3f}")
        col_pga2.metric("PGA 擬合後 (X向 / Y向)",
                        f"{np.max(np.abs(d['m_acc1'])):.3f} / {np.max(np.abs(d['m_acc2'])):.3f}")

    st.subheader("📊 分析結果與規範檢核圖 (非對數線性座標)")
    col1, col2 = st.columns(2)

    with col1:
        fig1, ax1 = plt.subplots(figsize=(8, 6))
        if mode == "單向地震波":
            ax1.plot(d['time1'], d['acc1'], label="Original", alpha=0.5)
            ax1.plot(d['time1'], d['m_acc1'], label="Matched", alpha=0.8)
        else:
            ax1.plot(d['time1'], d['acc1'], color='lightblue', alpha=0.5, label="Original X")
            ax1.plot(d['time1'], d['m_acc1'], color='blue', alpha=0.8, label="Matched X")
            ax1.plot(d['time2'], d['acc2'], color='lightpink', alpha=0.5, label="Original Y")
            ax1.plot(d['time2'], d['m_acc2'], color='red', alpha=0.8, label="Matched Y")
        ax1.set_xlabel("Time (sec)")
        ax1.set_ylabel("Acceleration")
        ax1.set_title("Time History")
        ax1.legend(fontsize='small', ncol=2);
        ax1.grid(True)
        st.pyplot(fig1)

    with col2:
        fig2, ax2 = plt.subplots(figsize=(8, 6))
        ax2.plot(d['target_periods'], d['target_sa'], 'k-', linewidth=3, label="Target Spectrum")

        if mode == "單向地震波":
            ax2.plot(d['target_periods'], d['orig_sa1'], 'c:', linewidth=2, label="Raw Orig")
            ax2.plot(d['target_periods'], d['orig_sa1'] * sf, 'g--', label=f"Scaled Orig (SF={sf:.2f})")
            ax2.plot(d['target_periods'], d['f_sa1'], 'r-', alpha=0.8, label="Matched Spectrum")
        else:
            gm_orig = np.sqrt(d['orig_sa1'] * d['orig_sa2'])

            # --- 【完全攤開】畫出所有細節 ---
            # 1. 原始的 X 與 Y (點點線)
            ax2.plot(d['target_periods'], d['orig_sa1'], color='lightblue', linestyle=':', label="Raw Orig X")
            ax2.plot(d['target_periods'], d['orig_sa2'], color='lightpink', linestyle=':', label="Raw Orig Y")
            ax2.plot(d['target_periods'], gm_orig, 'c:', linewidth=2, label="Raw GM")

            # 2. 乘上 SF 後各自放大的 X 與 Y (虛線)
            ax2.plot(d['target_periods'], d['orig_sa1'] * sf, color='blue', linestyle='--', alpha=0.5,
                     label="Scaled Orig X")
            ax2.plot(d['target_periods'], d['orig_sa2'] * sf, color='red', linestyle='--', alpha=0.5,
                     label="Scaled Orig Y")
            ax2.plot(d['target_periods'], gm_orig * sf, 'g--', linewidth=2, label=f"Scaled GM (SF={sf:.2f})")

            # 3. 擬合後的 X 與 Y (實線)
            ax2.plot(d['target_periods'], d['f_sa1'], 'b-', alpha=0.6, label="Matched X")
            ax2.plot(d['target_periods'], d['f_sa2'], 'r-', alpha=0.6, label="Matched Y")
            gm_matched = np.sqrt(d['f_sa1'] * d['f_sa2'])
            ax2.plot(d['target_periods'], gm_matched, 'm-.', linewidth=2, label="Matched GM")

        ax2.axvspan(0.2 * current_T1, 1.5 * current_T1, color='yellow', alpha=0.2,
                    label=f'Code Range ({0.2 * current_T1:.2f}s - {1.5 * current_T1:.2f}s)')
        ax2.set_xlabel("Period T (sec)")
        ax2.set_ylabel("Spectral Acceleration (Sa)")
        ax2.set_title("Response Spectrum Comparison")
        ax2.set_xscale('linear')

        # 將圖例變小並排成兩列，才不會擋住密密麻麻的線條
        ax2.legend(fontsize='x-small', ncol=2, loc='upper right')
        ax2.grid(True, ls="--")
        st.pyplot(fig2)

    st.markdown("### 📥 下載分析結果數據 (.zip)")
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
        if mode == "單向地震波":
            df_wave = pd.DataFrame(
                {'Time_sec': d['time1'], 'Original_Acceleration': d['acc1'], 'Matched_Acceleration': d['m_acc1']})
            zip_file.writestr("GroundMotion_TimeHistory.csv", df_wave.to_csv(index=False))
            df_spec = pd.DataFrame(
                {'Period_sec': d['target_periods'], 'Target_Sa': d['target_sa'], 'Original_Sa': d['orig_sa1'],
                 'Scaled_Sa': d['orig_sa1'] * sf, 'Matched_Sa': d['f_sa1']})
            zip_file.writestr("Response_Spectrum_Data.csv", df_spec.to_csv(index=False))
        else:
            df_wave_x = pd.DataFrame(
                {'Time_sec': d['time1'], 'Original_Acc_X': d['acc1'], 'Matched_Acc_X': d['m_acc1']})
            zip_file.writestr("GroundMotion_TimeHistory_X.csv", df_wave_x.to_csv(index=False))
            df_wave_y = pd.DataFrame(
                {'Time_sec': d['time2'], 'Original_Acc_Y': d['acc2'], 'Matched_Acc_Y': d['m_acc2']})
            zip_file.writestr("GroundMotion_TimeHistory_Y.csv", df_wave_y.to_csv(index=False))

            gm_orig = np.sqrt(d['orig_sa1'] * d['orig_sa2'])
            gm_matched = np.sqrt(d['f_sa1'] * d['f_sa2'])
            df_spec = pd.DataFrame({
                'Period_sec': d['target_periods'], 'Target_Sa': d['target_sa'],
                'Original_Sa_X': d['orig_sa1'], 'Original_Sa_Y': d['orig_sa2'], 'Original_GM': gm_orig,
                'Scaled_Sa_X': d['orig_sa1'] * sf, 'Scaled_Sa_Y': d['orig_sa2'] * sf, 'Scaled_GM': gm_orig * sf,
                'Matched_Sa_X': d['f_sa1'], 'Matched_Sa_Y': d['f_sa2'], 'Matched_GM': gm_matched
            })
            zip_file.writestr("Response_Spectrum_Data_Combined.csv", df_spec.to_csv(index=False))

        summary_txt = f"Analysis Mode: {mode}\nStructure Period T1: {current_T1} sec\nRequired Scale Factor: {sf:.4f}\n"
        zip_file.writestr("Analysis_Summary.txt", summary_txt)

    st.download_button("📦 點此一鍵打包下載所有分析結果 (.zip)", zip_buffer.getvalue(),
                       "Seismic_Matching_And_Scaling_Results.zip", "application/zip", use_container_width=True)