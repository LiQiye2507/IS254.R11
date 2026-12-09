"""
Temporal Snapshot & Sequence Builder cho Hệ DSS Cảnh báo sớm Nguy cơ Học tập (IS254.R11)
-----------------------------------------------------------------------------------------
Thiết kế theo phương án thống nhất (Cách 2 nâng cấp - Khớp 100% Đề cương DSS_plan.docx):
- Quy chiếu toàn bộ 7 môn học về trục Tuần lịch học: T in {1..20}, đánh giá tại T in {2, 4, 8, 12, 16, 20}.
- Dùng toàn bộ lượt đăng ký trong `studentInfo.csv` (trừ SV hủy môn trước ngày bắt đầu), kể cả SV chưa nộp bài nào.
- Kết hợp lịch hạn nộp từ `1.Data_collection/data/raw/assessments.csv` để bắt chính xác "dữ liệu ngầm":
    + Bài đã nộp tính đến tuần T (`submission_week <= T`) -> is_submitted = 1.
    + Bài đã qua hạn tại tuần T (`deadline_week <= T`) nhưng SV chưa nộp -> is_missed = 1 (cảnh báo bỏ bài).
    + Bài chưa tới hạn (`deadline_week > T`) -> Mask hoàn toàn (Zero Data Leakage).
- Xuất đồng bộ 3 định dạng dữ liệu từ cùng một nguồn thông tin tại tuần T:
    1. Bảng đặc trưng 2D tại từng mốc T (cho Baseline Logistic Regression / Random Forest).
    2. Bảng bằng chứng rời rạc hóa 5 tầng theo lát cắt thời gian S1..S6 (cho Dynamic Bayesian Network - pgmpy).
    3. Tensor chuỗi 3D (N, 20, F_seq) + Static features + Mask (cho Many-to-Many LSTM - PyTorch).
"""

import os
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RAW_DIR = os.path.join(PROJECT_ROOT, '1.Data_collection', 'data', 'raw')
PROCESSED_DIR = os.path.join(PROJECT_ROOT, '2.Data_processing', 'data')
DEFAULT_CLEAN_PATH = os.path.join(PROCESSED_DIR, 'clean_data.csv')
DEFAULT_ASSESS_PATH = os.path.join(RAW_DIR, 'assessments.csv')
DEFAULT_REG_PATH = os.path.join(RAW_DIR, 'studentRegistration.csv')
DEFAULT_INFO_PATH = os.path.join(RAW_DIR, 'studentInfo.csv')
DEFAULT_CLICKS_PATH = os.path.join(PROCESSED_DIR, 'weekly_clicks.csv')

EVAL_WEEKS = [2, 4, 8, 12, 16, 20]
MAX_WEEK = 20
CLICK_COLS = [f'clicks_w{w}' for w in range(1, MAX_WEEK + 1)]
DAY_COLS = [f'days_w{w}' for w in range(1, MAX_WEEK + 1)]

# 6 lát cắt thời gian khớp chính xác ranh giới với EVAL_WEEKS = [2, 4, 8, 12, 16, 20]
DBN_SLICES = [
    ('S1', 1, 2),
    ('S2', 3, 4),
    ('S3', 5, 8),
    ('S4', 9, 12),
    ('S5', 13, 16),
    ('S6', 17, 20),
]

STATIC_CAT_COLS = [
    'gender', 'region', 'highest_education', 'imd_band',
    'age_band', 'disability', 'code_module'
]
STATIC_NUM_COLS = ['num_of_prev_attempts', 'studied_credits']


def load_base_enrollments_and_schedule(
    clean_path: str = DEFAULT_CLEAN_PATH,
    assess_path: str = DEFAULT_ASSESS_PATH,
    reg_path: str = DEFAULT_REG_PATH,
    info_path: str = DEFAULT_INFO_PATH,
    clicks_path: str = DEFAULT_CLICKS_PATH,
):
    """
    Đọc danh sách lượt đăng ký (studentInfo.csv, trừ SV hủy môn trước ngày bắt đầu), kết quả nộp bài
    từ clean_data.csv và lịch bài kiểm tra định kỳ (TMA, CMA) từ assessments.csv.
    """
    df_clean = pd.read_csv(clean_path)

    # 1. Danh sách lượt đăng ký
    enr_cols = (
        ['code_module', 'code_presentation', 'id_student']
        + STATIC_CAT_COLS[:-1]  # code_module đã có ở đầu
        + STATIC_NUM_COLS
        + ['final_result', 'at_risk']
    )
    if os.path.exists(info_path):
        # Lấy từ studentInfo để giữ cả SV chưa nộp bài nào (gần như toàn bộ là Withdrawn/Fail)
        base = pd.read_csv(info_path)
        base['imd_band'] = base['imd_band'].fillna('Unknown')
        base['at_risk'] = base['final_result'].isin(['Fail', 'Withdrawn']).astype(int)
    else:
        print(f"⚠️ Không tìm thấy {info_path}: chỉ dùng các lượt đăng ký có ít nhất một bài nộp trong clean_data.csv.")
        base = df_clean
    enrollments = (
        base[enr_cols]
        .drop_duplicates(subset=['code_module', 'code_presentation', 'id_student'])
        .sort_values(['code_module', 'code_presentation', 'id_student'])
        .reset_index(drop=True)
    )

    # Ghép thêm tuần hủy môn (unreg_week) từ studentRegistration.csv nếu có (phục vụ mask cho LSTM)
    if os.path.exists(reg_path):
        df_reg = pd.read_csv(reg_path)[
            ['code_module', 'code_presentation', 'id_student', 'date_unregistration']
        ]
        enrollments = enrollments.merge(
            df_reg, on=['code_module', 'code_presentation', 'id_student'], how='left'
        )
        # Bỏ SV hủy môn trước ngày bắt đầu khóa học (không có dữ liệu để dự đoán), giống etl_pipeline.py
        enrollments = enrollments[~(enrollments['date_unregistration'] < 0)].reset_index(drop=True)
        unreg_wk = np.where(
            enrollments['date_unregistration'].notna(),
            np.clip(enrollments['date_unregistration'].fillna(999) // 7, 0, None) + 1,
            999,
        )
        enrollments['unreg_week'] = unreg_wk.astype(np.int32)
    else:
        enrollments['unreg_week'] = 999

    # Click LMS theo tuần (tạo bởi etl_pipeline.build_weekly_clicks); lượt không có click nào = 0
    if os.path.exists(clicks_path):
        enrollments = enrollments.merge(
            pd.read_csv(clicks_path), on=['code_module', 'code_presentation', 'id_student'], how='left'
        )
    else:
        print(f"⚠️ Không tìm thấy {clicks_path}: đặc trưng click LMS = 0. Chạy `python 2.Data_processing/scripts/etl_pipeline.py` để tạo.")
    enrollments[CLICK_COLS + DAY_COLS] = (
        enrollments.reindex(columns=CLICK_COLS + DAY_COLS).fillna(0.0).astype(np.float32)
    )
    enrollments['enr_idx'] = np.arange(len(enrollments), dtype=np.int32)

    # 2. Đọc lịch bài đánh giá định kỳ (loại Exam cuối kỳ để tránh nhiễu cảnh báo sớm)
    if os.path.exists(assess_path):
        df_ass = pd.read_csv(assess_path)
    else:
        # Dự phòng trích xuất từ clean_data nếu máy người dùng chưa tải raw
        print(f"⚠️ Không tìm thấy {assess_path}: hạn nộp được ước lượng, kết quả có thể lệch so với lúc huấn luyện.")
        df_ass = (
            df_clean[['code_module', 'code_presentation', 'id_assessment', 'assessment_type', 'weight']]
            .drop_duplicates()
        )
        sub_med = df_clean.groupby('id_assessment')['submission_week'].median() * 7 - 7
        df_ass['date'] = df_ass['id_assessment'].map(sub_med)

    df_ass = df_ass[df_ass['assessment_type'] != 'Exam'].copy()
    df_ass['date'] = df_ass['date'].fillna(240.0)
    df_ass['deadline_week'] = (np.clip(df_ass['date'] // 7, 0, None) + 1).astype(np.int32)
    df_ass['weight_eff'] = np.where(df_ass['weight'] > 0, df_ass['weight'], 1.0)
    df_ass['is_tma'] = (df_ass['assessment_type'] == 'TMA').astype(np.int32)

    # 3. Tạo bảng chéo (Enrollment x Scheduled Periodic Assessments của môn học đó)
    enr_keys = enrollments[['enr_idx', 'code_module', 'code_presentation']]
    grid = enr_keys.merge(
        df_ass[['code_module', 'code_presentation', 'id_assessment', 'assessment_type', 'is_tma', 'deadline_week', 'weight_eff']],
        on=['code_module', 'code_presentation'],
        how='inner',
    )

    # Ghép kết quả thực nộp từ clean_data.csv
    sub_cols = df_clean[
        ['code_module', 'code_presentation', 'id_student', 'id_assessment',
         'submission_week', 'submission_delay', 'is_late', 'score']
    ].merge(
        enrollments[['enr_idx', 'code_module', 'code_presentation', 'id_student']],
        on=['code_module', 'code_presentation', 'id_student'],
        how='inner',
    )

    grid = grid.merge(
        sub_cols[['enr_idx', 'id_assessment', 'submission_week', 'submission_delay', 'is_late', 'score']],
        on=['enr_idx', 'id_assessment'],
        how='left',
    )

    return enrollments, grid


def compute_snapshot_features_at_week(enrollments: pd.DataFrame, grid: pd.DataFrame, week_t: int) -> pd.DataFrame:
    """
    Tính bảng đặc trưng tích lũy (Zero Data Leakage) cho toàn bộ lượt đăng ký tính đến hết tuần `week_t`.
    """
    n_enr = len(enrollments)

    # Bài đã nộp trước hoặc trong tuần T
    is_sub_by_t = grid['submission_week'].notna() & (grid['submission_week'] <= week_t)
    # Bài có hạn nộp <= tuần T
    is_due_by_t = grid['deadline_week'] <= week_t
    # Bài đã qua hạn tại tuần T nhưng sinh viên CHƯA nộp tính đến hết tuần T -> Dữ liệu ngầm bỏ bài!
    is_missed_by_t = is_due_by_t & (~is_sub_by_t)
    # Các slot đã phát sinh thông tin quan sát tại tuần T (đã nộp sớm/đúng hạn HOẶC đã quá hạn)
    is_active = is_sub_by_t | is_missed_by_t

    g_active = grid.loc[is_active].copy()
    g_active['is_sub'] = is_sub_by_t.loc[is_active].astype(np.float32)
    g_active['is_missed'] = is_missed_by_t.loc[is_active].astype(np.float32)
    g_active['eff_score'] = np.where(g_active['is_sub'] > 0.5, g_active['score'].fillna(0.0), 0.0)
    g_active['sub_score'] = np.where(g_active['is_sub'] > 0.5, g_active['score'].fillna(0.0), np.nan)
    g_active['late_sub'] = np.where((g_active['is_sub'] > 0.5) & (g_active['is_late'] == 1), 1.0, 0.0)
    g_active['fail_sub'] = np.where((g_active['is_sub'] > 0.5) & (g_active['score'] < 40.0), 1.0, 0.0)
    g_active['tma_bad'] = np.where(
        (g_active['is_tma'] == 1) & ((g_active['is_missed'] > 0.5) | (g_active['late_sub'] > 0.5)),
        1.0, 0.0
    )
    g_active['w_score'] = g_active['eff_score'] * g_active['weight_eff']
    g_active['event_week'] = np.where(
        g_active['is_sub'] > 0.5, g_active['submission_week'], g_active['deadline_week']
    )
    g_active = g_active.sort_values(['enr_idx', 'event_week', 'id_assessment'])

    # Tổng số bài đến hạn <= T cho từng enrollment
    due_series = is_due_by_t.groupby(grid['enr_idx']).sum().reindex(range(n_enr), fill_value=0).to_numpy(dtype=np.float32)

    if len(g_active) > 0:
        grp = g_active.groupby('enr_idx', sort=False)
        agg = grp.agg(
            active_count=('is_sub', 'count'),
            submitted_count=('is_sub', 'sum'),
            missed_count=('is_missed', 'sum'),
            eff_mean_score=('eff_score', 'mean'),
            sub_mean_score=('sub_score', 'mean'),
            sum_w_score=('w_score', 'sum'),
            sum_w=('weight_eff', 'sum'),
            late_count=('late_sub', 'sum'),
            fail_count=('fail_sub', 'sum'),
            tma_bad_count=('tma_bad', 'sum'),
            last_score=('eff_score', 'last'),
            first_score=('eff_score', 'first'),
        ).reindex(range(n_enr))
    else:
        agg = pd.DataFrame(index=range(n_enr))

    out = enrollments[
        ['enr_idx', 'id_student', 'code_module', 'code_presentation']
        + STATIC_CAT_COLS[:-1]
        + STATIC_NUM_COLS
        + ['at_risk']
    ].copy()

    out['due_count'] = due_series
    out['submitted_count'] = agg['submitted_count'].fillna(0.0).to_numpy(dtype=np.float32)
    out['missed_count'] = agg['missed_count'].fillna(0.0).to_numpy(dtype=np.float32)
    out['has_submitted'] = (out['submitted_count'] > 0).astype(np.float32)
    out['has_active'] = (agg['active_count'].fillna(0.0).to_numpy() > 0).astype(np.float32)
    out['submission_rate'] = np.where(
        out['due_count'] > 0,
        np.clip(out['submitted_count'] / np.maximum(out['due_count'], 1.0), 0.0, 1.5),
        1.0,
    ).astype(np.float32)
    out['sub_mean_score'] = agg['sub_mean_score'].fillna(0.0).to_numpy(dtype=np.float32)
    out['eff_mean_score'] = agg['eff_mean_score'].fillna(0.0).to_numpy(dtype=np.float32)
    sum_w = agg['sum_w'].fillna(0.0).to_numpy(dtype=np.float32)
    sum_ws = agg['sum_w_score'].fillna(0.0).to_numpy(dtype=np.float32)
    out['weighted_score'] = np.where(sum_w > 0, sum_ws / np.maximum(sum_w, 1e-6), 0.0).astype(np.float32)
    out['late_count'] = agg['late_count'].fillna(0.0).to_numpy(dtype=np.float32)
    out['fail_count'] = agg['fail_count'].fillna(0.0).to_numpy(dtype=np.float32)
    out['tma_bad_count'] = agg['tma_bad_count'].fillna(0.0).to_numpy(dtype=np.float32)
    last_s = agg['last_score'].fillna(0.0).to_numpy(dtype=np.float32)
    first_s = agg['first_score'].fillna(0.0).to_numpy(dtype=np.float32)
    out['last_score'] = last_s
    out['score_trend'] = (last_s - first_s).astype(np.float32)

    # Tương tác LMS tính đến hết tuần T
    clicks = enrollments[CLICK_COLS[:week_t]].to_numpy()
    out['log_cum_clicks'] = np.log1p(clicks.sum(axis=1)).astype(np.float32)
    out['cum_active_days'] = enrollments[DAY_COLS[:week_t]].to_numpy().sum(axis=1).astype(np.float32)
    out['log_last_week_clicks'] = np.log1p(clicks[:, -1]).astype(np.float32)

    return out


DEFAULT_SCORE_CUTS = (40.0, 55.0, 70.0)
_DEFAULT_PERF_LABELS = ['F_lt40', 'D_40_55', 'CB_55_70', 'A_ge70']
_DEFAULT_STATE_LABELS = ['HighRisk_lt40', 'MedRisk_40_55', 'LowRisk_55_70', 'Strong_ge70']
_DEFAULT_CLICK_LABELS = ['C1_Low', 'C2_Mid', 'C3_High']


def build_dbn_discretized_dataset(
    enrollments: pd.DataFrame,
    grid: pd.DataFrame,
    click_levels: int = 3,
    score_cuts: tuple = DEFAULT_SCORE_CUTS,
    quantile_idx: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Xây dựng bảng biến rời rạc hóa 5 tầng cho Mạng Bayesian Động (DBN) trên 6 lát cắt thời gian:
      S1=[1..2], S2=[3..4], S3=[5..8], S4=[9..12], S5=[13..16], S6=[17..20].
    Tại thời điểm dự đoán T, chỉ các lát cắt có end_week <= T được đưa vào bằng chứng (evidence);
    các lát cắt tương lai (> T) để trống để DBN tự động marginalize!
    Tham số rời rạc hóa (phân tích độ nhạy, Mục 8 DSS_plan.docx):
      click_levels: số mức phân vị của click khác 0 (ngoài mức C0_None);
      score_cuts  : ngưỡng điểm cho nút kết quả và nút trạng thái tích lũy;
      quantile_idx: các dòng dùng để tính phân vị click (None = mọi lượt đăng ký; nên truyền tập train).
    Giá trị mặc định cho đúng bảng mà mô hình DSS đã học.
    """
    is_default_cuts = tuple(score_cuts) == DEFAULT_SCORE_CUTS
    n_bins = len(score_cuts) + 1
    perf_labels = _DEFAULT_PERF_LABELS if is_default_cuts else [f'P{k}' for k in range(n_bins)]
    state_labels = _DEFAULT_STATE_LABELS if is_default_cuts else [f'St{k}' for k in range(n_bins)]
    click_labels = _DEFAULT_CLICK_LABELS if click_levels == 3 else [f'C{k + 1}' for k in range(click_levels)]
    q_rows = np.arange(len(enrollments)) if quantile_idx is None else np.asarray(quantile_idx)
    n_enr = len(enrollments)
    dbn_df = pd.DataFrame(index=range(n_enr))

    # Tầng 1: Nhân khẩu học (Demographic)
    dbn_df['gender'] = enrollments['gender'].astype(str)
    dbn_df['age_band'] = enrollments['age_band'].astype(str)
    dbn_df['disability'] = enrollments['disability'].astype(str)
    dbn_df['region'] = enrollments['region'].astype(str)

    # Tầng 2: Nền tảng học tập (Academic Background)
    dbn_df['highest_education'] = enrollments['highest_education'].astype(str)
    # Gộp IMD band thành 4 mức để bảng xác suất CPT cô đọng, tránh overfit
    imd_map = {
        '0-10%': 'Low_0_30', '10-20': 'Low_0_30', '10-20%': 'Low_0_30', '20-30%': 'Low_0_30',
        '30-40%': 'Mid_30_60', '40-50%': 'Mid_30_60', '50-60%': 'Mid_30_60',
        '60-70%': 'High_60_100', '70-80%': 'High_60_100', '80-90%': 'High_60_100', '90-100%': 'High_60_100',
        'Unknown': 'Unknown'
    }
    dbn_df['imd_group'] = enrollments['imd_band'].map(imd_map).fillna('Unknown')
    dbn_df['prev_attempts_bin'] = np.where(
        enrollments['num_of_prev_attempts'] == 0, '0',
        np.where(enrollments['num_of_prev_attempts'] == 1, '1', '2+')
    )
    dbn_df['credits_bin'] = np.where(
        enrollments['studied_credits'] <= 60, '<=60',
        np.where(enrollments['studied_credits'] <= 120, '61_120', '>120')
    )

    # Tầng 3: Ngữ cảnh môn học
    dbn_df['code_module'] = enrollments['code_module'].astype(str)

    # Tầng 4: Chuỗi lát cắt thời gian S1..S6 (Hành vi nộp bài, Kết quả rời rạc & Trạng thái tích lũy)
    for s_name, w_start, w_end in DBN_SLICES:
        # Hoạt động phát sinh trong cửa sổ [w_start, w_end]
        sub_in_win = grid['submission_week'].notna() & grid['submission_week'].between(w_start, w_end)
        due_in_win = grid['deadline_week'].between(w_start, w_end)
        missed_in_win = due_in_win & (~(grid['submission_week'].notna() & (grid['submission_week'] <= w_end)))
        active_in_win = sub_in_win | missed_in_win

        gw = grid.loc[active_in_win].copy()
        gw['is_sub'] = sub_in_win.loc[active_in_win].astype(int)
        gw['is_missed'] = missed_in_win.loc[active_in_win].astype(int)
        gw['eff_score'] = np.where(gw['is_sub'] == 1, gw['score'].fillna(0.0), 0.0)
        gw['is_late_sub'] = np.where((gw['is_sub'] == 1) & (gw['is_late'] == 1), 1, 0)

        if len(gw) > 0:
            w_agg = gw.groupby('enr_idx', sort=False).agg(
                n_sub=('is_sub', 'sum'),
                n_miss=('is_missed', 'sum'),
                mean_eff=('eff_score', 'mean'),
                n_late=('is_late_sub', 'sum'),
            ).reindex(range(n_enr))
        else:
            w_agg = pd.DataFrame(index=range(n_enr))

        n_sub = w_agg.get('n_sub', pd.Series(0, index=range(n_enr))).fillna(0).to_numpy()
        n_miss = w_agg.get('n_miss', pd.Series(0, index=range(n_enr))).fillna(0).to_numpy()
        mean_eff = w_agg.get('mean_eff', pd.Series(0.0, index=range(n_enr))).fillna(0.0).to_numpy()
        n_late = w_agg.get('n_late', pd.Series(0, index=range(n_enr))).fillna(0).to_numpy()

        # Rời rạc hóa điểm số theo ngưỡng score_cuts (mặc định <40, 40-55, 55-70, >=70) + NoEvent / Missed
        perf_bin = np.full(n_enr, 'NoEvent', dtype=object)
        has_act = (n_sub + n_miss) > 0
        only_missed = has_act & (n_sub == 0)
        has_sub = n_sub > 0
        perf_bin[only_missed] = 'Missed_0'
        perf_bin[has_sub] = np.array(perf_labels, dtype=object)[np.digitize(mean_eff[has_sub], score_cuts)]

        # Rời rạc hóa kỷ luật học tập trong cửa sổ (thay thế vai trò thái độ học tập)
        disc_bin = np.full(n_enr, 'NoEvent', dtype=object)
        disc_bin[has_act & (n_miss == 0) & (n_late == 0)] = 'OnTime'
        disc_bin[has_act & (n_miss == 0) & (n_late > 0)] = 'LateSub'
        disc_bin[has_act & (n_miss > 0)] = 'MissedDue'

        # Trạng thái tích lũy tính đến cuối cửa sổ w_end (nút trạng thái Markov t-1 -> t)
        snap = compute_snapshot_features_at_week(enrollments, grid, w_end)
        cum_state = np.full(n_enr, 'NoRecord', dtype=object)
        act_mask = snap['has_active'].to_numpy() > 0.5
        w_sc = snap['weighted_score'].to_numpy()
        m_cnt = snap['missed_count'].to_numpy()
        cum_state[act_mask & (m_cnt >= 2)] = 'Critical_MultiMiss'
        sc_bin = np.digitize(w_sc, score_cuts)
        # Bỏ đúng 1 bài thì không xếp vào mức điểm cao nhất (hạ một bậc)
        sc_bin = np.where((m_cnt == 1) & (sc_bin == n_bins - 1), n_bins - 2, sc_bin)
        ok = act_mask & (m_cnt < 2)
        cum_state[ok] = np.array(state_labels, dtype=object)[sc_bin[ok]]

        # Mức truy cập LMS trong cửa sổ: không truy cập / click_levels mức phân vị của click trung bình mỗi tuần
        # (phân vị tính trên các dòng quantile_idx, không dùng nhãn)
        mean_clicks = enrollments[CLICK_COLS[w_start - 1:w_end]].to_numpy().mean(axis=1)
        click_bin = np.full(n_enr, 'C0_None', dtype=object)
        nz = mean_clicks > 0
        ref = mean_clicks[q_rows]
        ref = ref[ref > 0]
        if nz.any() and ref.size:
            qs = np.quantile(ref, np.linspace(0, 1, click_levels + 1)[1:-1])
            click_bin[nz] = np.array(click_labels, dtype=object)[np.digitize(mean_clicks[nz], qs, right=True)]

        dbn_df[f'click_{s_name}'] = click_bin
        dbn_df[f'perf_{s_name}'] = perf_bin
        dbn_df[f'disc_{s_name}'] = disc_bin
        dbn_df[f'state_{s_name}'] = cum_state

    # Tầng 5: Biến đích
    dbn_df['at_risk'] = enrollments['at_risk'].astype(int)
    return dbn_df


def build_weekly_sequence_tensors(enrollments: pd.DataFrame, grid: pd.DataFrame, max_week: int = MAX_WEEK):
    """
    Xây dựng Tensor chuỗi 3D theo từng tuần t = 1..max_week cho mô hình Many-to-Many LSTM:
      - seq_features: float32 array kích thước (N, max_week, 12)
          Chứa cả đặc trưng phát sinh trong tuần t VÀ đặc trưng tích lũy đến tuần t
          (bao gồm cờ is_submitted_wk, newly_missed_wk, cum_missed, weighted_score...).
      - loss_mask: float32 array kích thước (N, max_week)
          Bằng 1.0 ở các tuần sinh viên còn đang theo học (week <= unreg_week),
          0.0 ở các tuần sau khi sinh viên đã chính thức rút môn (đúng mục 3.2 DSS_plan.docx).
    """
    n_enr = len(enrollments)
    n_feat = 18
    seq_x = np.zeros((n_enr, max_week, n_feat), dtype=np.float32)

    # Tính trước hoạt động phát sinh đúng tại tuần t
    for w in range(1, max_week + 1):
        sub_w = grid['submission_week'].notna() & (grid['submission_week'] == w)
        due_w = grid['deadline_week'] == w
        miss_w = due_w & (~(grid['submission_week'].notna() & (grid['submission_week'] <= w)))

        # Đặc trưng trong tuần w
        n_sub_w = sub_w.groupby(grid['enr_idx']).sum().reindex(range(n_enr), fill_value=0).to_numpy(dtype=np.float32)
        n_due_w = due_w.groupby(grid['enr_idx']).sum().reindex(range(n_enr), fill_value=0).to_numpy(dtype=np.float32)
        n_miss_w = miss_w.groupby(grid['enr_idx']).sum().reindex(range(n_enr), fill_value=0).to_numpy(dtype=np.float32)

        if sub_w.any():
            gw_sub = grid.loc[sub_w]
            sc_w = gw_sub.groupby('enr_idx')['score'].mean().reindex(range(n_enr), fill_value=0.0).to_numpy(dtype=np.float32)
            late_w = gw_sub.groupby('enr_idx')['is_late'].sum().reindex(range(n_enr), fill_value=0.0).to_numpy(dtype=np.float32)
        else:
            sc_w = np.zeros(n_enr, dtype=np.float32)
            late_w = np.zeros(n_enr, dtype=np.float32)

        # Đặc trưng tích lũy tính đến hết tuần w (không rò rỉ tương lai)
        snap_w = compute_snapshot_features_at_week(enrollments, grid, w)

        idx = w - 1
        seq_x[:, idx, 0] = (n_sub_w > 0).astype(np.float32)                  # is_submitted_this_week
        seq_x[:, idx, 1] = np.log1p(n_due_w)                                 # due_this_week (log)
        seq_x[:, idx, 2] = (n_miss_w > 0).astype(np.float32)                 # is_missed_this_week (cờ bỏ bài!)
        seq_x[:, idx, 3] = sc_w / 100.0                                      # score_this_week [0..1]
        seq_x[:, idx, 4] = np.log1p(late_w)                                  # late_this_week
        seq_x[:, idx, 5] = snap_w['has_submitted'].to_numpy()                # has_any_submission_up_to_w
        seq_x[:, idx, 6] = np.log1p(snap_w['submitted_count'].to_numpy())    # cum_submitted (log)
        seq_x[:, idx, 7] = np.log1p(snap_w['missed_count'].to_numpy())       # cum_missed (log - cực kỳ quan trọng!)
        seq_x[:, idx, 8] = snap_w['submission_rate'].to_numpy()              # cum_submission_rate
        seq_x[:, idx, 9] = snap_w['weighted_score'].to_numpy() / 100.0       # cum_weighted_score [0..1]
        seq_x[:, idx, 10] = np.log1p(snap_w['fail_count'].to_numpy())        # cum_fail_count (log)
        seq_x[:, idx, 11] = snap_w['score_trend'].to_numpy() / 100.0         # score_trend [-1..1]
        seq_x[:, idx, 12] = snap_w['eff_mean_score'].to_numpy() / 100.0      # eff_mean_score [0..1]
        seq_x[:, idx, 13] = snap_w['last_score'].to_numpy() / 100.0          # last_score [0..1]
        seq_x[:, idx, 14] = np.log1p(snap_w['tma_bad_count'].to_numpy())     # cum_tma_late_or_missed (log)
        seq_x[:, idx, 15] = np.log1p(enrollments[CLICK_COLS[idx]].to_numpy()) # clicks_this_week (log)
        seq_x[:, idx, 16] = enrollments[DAY_COLS[idx]].to_numpy() / 7.0      # active_days_this_week [0..1]
        seq_x[:, idx, 17] = snap_w['log_cum_clicks'].to_numpy()              # cum_clicks (log)

    # Mask cho hàm loss trong quá trình huấn luyện (mask các tuần sau khi SV đã hủy đăng ký)
    weeks_arr = np.arange(1, max_week + 1, dtype=np.int32)[None, :]
    unreg_arr = enrollments['unreg_week'].to_numpy(dtype=np.int32)[:, None]
    # Đảm bảo ít nhất tuần 1 luôn có mask = 1
    loss_mask = np.where((weeks_arr <= unreg_arr) | (weeks_arr == 1), 1.0, 0.0).astype(np.float32)

    return seq_x, loss_mask
