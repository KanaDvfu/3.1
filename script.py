from __future__ import annotations

import os

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

DATA_PATH = "data/turkiye-student-evaluation_generic.csv"
OUT_PATH = "out"
FIG_PATH = os.path.join(OUT_PATH, "figures")
TAB_PATH = os.path.join(OUT_PATH, "tables")

def ensure_dirs():
    os.makedirs(FIG_PATH, exist_ok=True)
    os.makedirs(TAB_PATH, exist_ok=True)

def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)

def question_cols():
    return [f"Q{i}" for i in range(1, 29)]

def add_helper_columns(_df: pd.DataFrame) -> pd.DataFrame:
    qcols = question_cols()
    # Средняя оценка по всем вопросам (качество образования)
    _df["q_mean"] = _df[qcols].mean(axis=1)
    # Насколько разнообразно студент отвечал: разница в значениях Q1..Q28
    _df["q_nunique"] = _df[qcols].nunique(axis=1)
    # Разброс ответов по вопросам (если 0 — ответы везде одинаковы)
    _df["q_std"] = _df[qcols].std(axis=1)
    return _df

# =============== 1) Выбросы: методы + удаление ===============

def isolation_forest_outliers(df: pd.DataFrame, contamination: float = 0.05, random_state: int = 678052) -> pd.DataFrame:
    # Определяет выбросы используя метод Isolation Forest
    # Добавляет колонку is_outlier_iforest (да/нет)
    # Добавляет колонку iforest_score (чем больше, тем больше аномалия)
    qcols = question_cols()

    res = df.copy()

    features = res[qcols + ["attendance", "difficulty"]]

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(features)

    model = IsolationForest(
        n_estimators=1024,
        max_samples=1024,
        contamination=contamination,
        random_state=random_state
    )

    preds = model.fit_predict(x_scaled)
    res["is_outlier_iforest"] = preds == -1
    res["iforest_score"] = -model.decision_function(x_scaled)

    return res

def detect_outliers(df: pd.DataFrame) -> pd.DataFrame:
    # Возвращает таблицу с флагами выбросов по разным критериям
    # Подбирает критерии с учетом природы данных (анкета 1..5 + метаданные)

    qcols = question_cols()

    flags = pd.DataFrame(index=df.index)

    # (A) "Ленивые анкеты": все ответы одинаковые (q_nunique == 1)
    flags["lazy_all_same"] = df["q_nunique"] == 1

    # (B) Почти одинаковые: всего 2 разных значения на 28 вопросов
    # flags["lazy_almost_same"] = df["q_nunique"] <= 2
    # Работает плохо, учитывая что абсолютное большинство (66%) попадает под этот критерий

    # (C) Логическая несостыковка (один из разумных вариантов):
    # посещаемость 0 (не ходил) + при этом q_mean очень высокая
    # Порог можно менять. Здесь: средняя >= 4.5
    flags["low_attendance_high_rating"] = (df["attendance"] == 0) & (df["q_mean"] >= 4.5)

    # (D) Статистический выброс по q_mean через IQR
    q1 = df["q_mean"].quantile(0.25)
    q3 = df["q_mean"].quantile(0.75)
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    flags["iqr_outlier_q_mean"] = (df["q_mean"] < low) | (df["q_mean"] > high)

    # (E) Выброс по difficulty относительно предмета (class):
    # Считаем z-score difficulty внутри каждого class и флаг, если |z|>3
    # (потому что разные предметы могут иметь разную "нормальную" сложность)
    diff_z = df.groupby("class")["difficulty"].transform(
        lambda s: (s - s.mean()) / (s.std(ddof=0) if s.std(ddof=0) != 0 else 1)
    )
    flags["difficulty_z_gt_3_within_class"] = diff_z.abs() > 3

    # Итоговый флаг: выброс, если сработал любой критерий
    flags["is_outlier_any"] = (
            flags["low_attendance_high_rating"]
            | flags["iqr_outlier_q_mean"]
            | flags["difficulty_z_gt_3_within_class"]
    )

    return flags

def remove_outliers(df: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    return df.loc[~flags["is_outlier_any"]].copy()


def compare_rule_vs_ml_outliers(rule_flags: pd.DataFrame, df_with_ml: pd.DataFrame) -> pd.DataFrame:
    # Сравнительная таблица между ии и аналитическим методом анализа выбросов
    rule = rule_flags["is_outlier_any"].astype(bool)
    ml = df_with_ml["is_outlier_iforest"].astype(bool)

    res = pd.DataFrame({
        "metric": [
            "rows_total",
            "rule_outliers",
            "ml_outliers",
            "intersection_rule_and_ml",
            "only_rule",
            "only_ml",
            "rule_outliers_share",
            "ml_outliers_share",
            "intersection_share",
            "ml_confirmation_rate_of_rule"
        ],
        "value": [
            int(len(rule)),
            int(rule.sum()),
            int(ml.sum()),
            int((rule & ml).sum()),
            int((rule & ~ml).sum()),
            int((~rule & ml).sum()),
            float(rule.mean()),
            float(ml.mean()),
            float((rule & ml).mean()),
            float(((rule & ml).sum() / rule.sum()) if rule.sum() else 0.0),
        ]
    })
    return res


def save_outlier_report(df: pd.DataFrame, flags: pd.DataFrame):
    summary = flags.sum().sort_values(ascending=False).to_frame("count")
    summary["share"] = summary["count"] / len(flags)

    summary.to_csv(os.path.join(TAB_PATH, "outliers_summary.csv"), index=True)

    merged = df[["instr", "class", "attendance", "difficulty", "q_mean", "q_nunique", "q_std"]].join(flags)
    merged.to_csv(os.path.join(TAB_PATH, "outliers_flags_per_row.csv"), index=False)


def plot_outlier_figures(df: pd.DataFrame):
    # Гистограмма q_mean
    plt.figure()
    plt.hist(df["q_mean"], bins=30)
    plt.title("Distribution of q_mean (mean of Q1..Q28)")
    plt.xlabel("q_mean")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_PATH, "dist_q_mean.png"), dpi=200)
    plt.close()

    # Boxplot q_mean по преподавателям
    plt.figure()
    sns.boxplot(data=df, x="instr", y="q_mean")
    plt.title("q_mean by instructor")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_PATH, "box_q_mean_by_instr.png"), dpi=200)
    plt.close()


# ========= 2) Корреляции по критериям качества (Q1..Q28) =========

def correlation_matrix_questions(df: pd.DataFrame) -> pd.DataFrame:
    qcols = question_cols()
    return df[qcols].corr()


def extract_significant_correlations(corr: pd.DataFrame, threshold: float = 0.6) -> pd.DataFrame:
    # Возвращает пары (Qi, Qj, corr) где |corr| >= threshold, без дублей и диагонали.
    pairs = []
    cols = corr.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr.iloc[i, j]
            if abs(val) >= threshold:
                pairs.append((cols[i], cols[j], val))
    res = pd.DataFrame(pairs, columns=["Q_i", "Q_j", "corr"])
    res = res.sort_values("corr", ascending=False, key=lambda s: s.abs())
    return res


def plot_corr_heatmap(corr: pd.DataFrame, filename: str, title: str):
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, vmin=-1, vmax=1, cmap="coolwarm")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_PATH, filename), dpi=200)
    plt.close()


# ========= 3) Сравнение матриц корреляций для разных предметов =========

def correlation_by_class(df: pd.DataFrame, class_id: int) -> pd.DataFrame:
    sub = df[df["class"] == class_id]
    return correlation_matrix_questions(sub)


def compare_two_corr_matrices(c1: pd.DataFrame, c2: pd.DataFrame) -> pd.DataFrame:
    # Разница корреляций: c1 - c2
    return c1 - c2


def top_corr_differences(diff: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    pairs = []
    cols = diff.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = diff.iloc[i, j]
            pairs.append((cols[i], cols[j], val, abs(val)))
    res = pd.DataFrame(pairs, columns=["Q_i", "Q_j", "diff", "abs_diff"])
    res = res.sort_values("abs_diff", ascending=False).head(top_n)
    return res

# =============== Функции сравнения корреляций ===============
def plot_corr_diff_heatmap(diff: pd.DataFrame, filename: str, title: str):
    plt.figure(figsize=(10, 8))
    sns.heatmap(diff, vmin=-1, vmax=1, cmap="coolwarm")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_PATH, filename), dpi=200)
    plt.close()


def pick_two_largest_classes(df: pd.DataFrame) -> tuple[int, int]:
    counts = df["class"].value_counts().sort_values(ascending=False)
    top = counts.index.tolist()[:2]
    if len(top) < 2:
        raise ValueError("Not enough distinct classes to compare")
    return int(top[0]), int(top[1])


def pick_two_classes_same_instructor(df: pd.DataFrame) -> tuple[int, int, int] | None:
    # Pick two classes taught by the same instructor with the largest total sample size.
    # Returns (instr, class_a, class_b) or None if not possible.
    # Выбирает 2 предмета, которые ведет один преподаватель, с наибольшим кол-вом пересечения данных

    best = None
    best_n = -1
    for instr_id, g in df.groupby("instr"):
        c = g["class"].value_counts()
        if len(c) < 2:
            continue
        classes = c.index.tolist()[:2]
        n = int(c.iloc[0] + c.iloc[1])
        if n > best_n:
            best_n = n
            best = (int(instr_id), int(classes[0]), int(classes[1]))
    return best


# ========= 4) Сравнение преподавателей (описательные статистики) =========

def instructor_stats(df: pd.DataFrame) -> pd.DataFrame:
    grp = df.groupby("instr")
    stats = grp["q_mean"].agg(["count", "mean", "median", "std"]).rename(
        columns={"mean": "q_mean_avg", "median": "q_mean_median", "std": "q_mean_std"}
    )

    stats["difficulty_avg"] = grp["difficulty"].mean()
    stats["attendance_avg"] = grp["attendance"].mean()

    stats["q_mean_ci95_low"] = stats["q_mean_avg"] - 1.96 * (stats["q_mean_std"] / np.sqrt(stats["count"]))
    stats = stats.sort_values("q_mean_ci95_low", ascending=False)

    return stats.reset_index()


# ========= 5) Сравнение предметов =========

def subject_stats(df: pd.DataFrame) -> pd.DataFrame:
    grp = df.groupby("class")
    stats = grp["q_mean"].agg(["count", "mean", "median", "std"]).rename(
        columns={"mean": "q_mean_avg", "median": "q_mean_median", "std": "q_mean_std"}
    )

    stats["difficulty_avg"] = grp["difficulty"].mean()
    stats["attendance_avg"] = grp["attendance"].mean()

    stats["q_mean_ci95_low"] = stats["q_mean_avg"] - 1.96 * (stats["q_mean_std"] / np.sqrt(stats["count"]))
    stats = stats.sort_values("q_mean_ci95_low", ascending=False)

    return stats.reset_index()


def plot_rank_bar(df_rank: pd.DataFrame, x_col: str, y_col: str, filename: str, title: str):
    plt.figure(figsize=(8, 4))
    plt.bar(df_rank[x_col].astype(str), df_rank[y_col])
    plt.title(title)
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_PATH, filename), dpi=200)
    plt.close()


def main():
    ensure_dirs()

    df = load_data()
    df = add_helper_columns(df)

    # ====================== 1) Выбросы ======================
    # 1.1) Аналитический метод
    flags = detect_outliers(df)
    save_outlier_report(df, flags)

    # 1.2) ИИ (не влияет на результат, используется строго для подтверждения наличия выбросов)
    df_ml_raw = isolation_forest_outliers(df)

    df_ml_raw.to_csv(os.path.join(TAB_PATH, "dataset_with_iforest_raw.csv"), index=False)
    df_ml_raw[df_ml_raw["is_outlier_iforest"]].to_csv(
        os.path.join(TAB_PATH, "iforest_outliers_only_raw.csv"),
        index=False
    )

    # Сравнение между аналитическим методом и ИИ
    comparison = compare_rule_vs_ml_outliers(flags, df_ml_raw)
    comparison.to_csv(os.path.join(TAB_PATH, "outliers_rule_vs_iforest_comparison.csv"), index=False)

    # Пересечения и несостыковки методов
    rule_mask = flags["is_outlier_any"].astype(bool)
    ml_mask = df_ml_raw["is_outlier_iforest"].astype(bool)

    df_ml_raw[rule_mask & ml_mask].to_csv(
        os.path.join(TAB_PATH, "outliers_intersection_rule_and_iforest.csv"),
        index=False
    )
    df_ml_raw[rule_mask & ~ml_mask].to_csv(
        os.path.join(TAB_PATH, "outliers_only_rule.csv"),
        index=False
    )
    df_ml_raw[~rule_mask & ml_mask].to_csv(
        os.path.join(TAB_PATH, "outliers_only_iforest.csv"),
        index=False
    )

    # 1.3) Удаление выбросов (найденных только аналитически)
    df_clean = remove_outliers(df, flags)
    df_clean.to_csv(os.path.join(TAB_PATH, "dataset_clean.csv"), index=False)

    plot_outlier_figures(df)

    # (Опционально) прогоняем IF чтобы посмотреть на его результат после аналитической чистки
    # Не влияет на результаты
    df_ml_clean = isolation_forest_outliers(df_clean)
    df_ml_clean.to_csv(os.path.join(TAB_PATH, "dataset_with_iforest_clean.csv"), index=False)

    iforest_summary = pd.DataFrame({
        "metric": ["rows_total_clean", "rows_iforest_outliers_clean", "share_iforest_outliers_clean"],
        "value": [
            len(df_ml_clean),
            int(df_ml_clean["is_outlier_iforest"].sum()),
            float(df_ml_clean["is_outlier_iforest"].mean())
        ]
    })
    iforest_summary.to_csv(os.path.join(TAB_PATH, "iforest_summary_clean.csv"), index=False)

    # ================= 2) Корреляции Q1..Q28 =================
    corr_all = correlation_matrix_questions(df_clean)
    corr_all.to_csv(os.path.join(TAB_PATH, "corr_all_questions.csv"))

    sig = extract_significant_correlations(corr_all, threshold=0.6)
    sig.to_csv(os.path.join(TAB_PATH, "significant_correlations_abs_ge_0_6.csv"), index=False)

    plot_corr_heatmap(corr_all, "corr_heatmap_all.png", "Correlation heatmap (Q1..Q28) - all data")

    # ================= 2b) Сравнение корреляций с/без ML =================

    # Удаляем ML-выбросы дополнительно (поверх rule-based)
    df_clean_iforest = df_clean[~df_ml_raw.loc[df_clean.index, "is_outlier_iforest"]].copy()

    # Корреляции без ML-удаления (только rule-based)
    corr_rule = correlation_matrix_questions(df_clean)

    # Корреляции после дополнительного удаления ML-выбросов
    corr_rule_ml = correlation_matrix_questions(df_clean_iforest)

    # Сохраняем обе матрицы
    corr_rule.to_csv(os.path.join(TAB_PATH, "corr_rule_only.csv"))
    corr_rule_ml.to_csv(os.path.join(TAB_PATH, "corr_rule_plus_iforest.csv"))

    # Разность матриц
    diff_corr_ml = corr_rule - corr_rule_ml
    diff_corr_ml.to_csv(os.path.join(TAB_PATH, "corr_diff_rule_vs_iforest.csv"))

    # Heatmap разницы
    plot_corr_diff_heatmap(
        diff_corr_ml,
        "corr_diff_heatmap_rule_vs_iforest.png",
        "Correlation difference: rule-based minus rule+IForest"
    )

    # ===== 3) Сравнение корреляций для разных предметов =====
    for class_id in range(1, 14):
        corr_c = correlation_by_class(df_clean, class_id)
        corr_c.to_csv(os.path.join(TAB_PATH, f"corr_class_{class_id}.csv"))
        plot_corr_heatmap(corr_c, f"corr_heatmap_class_{class_id}.png", f"Correlation heatmap (class={class_id})")

    # Сравнение конкретных предметов (автоматический выбор пар)

    # 3.1) Два самых представленных предмета (по числу записей)
    c1_id, c2_id = pick_two_largest_classes(df_clean)
    corr_c1 = correlation_by_class(df_clean, c1_id)
    corr_c2 = correlation_by_class(df_clean, c2_id)
    diff = compare_two_corr_matrices(corr_c1, corr_c2)
    diff.to_csv(os.path.join(TAB_PATH, f"corr_diff_class_{c1_id}_minus_{c2_id}.csv"))
    topdiff = top_corr_differences(diff, top_n=20)
    topdiff.to_csv(os.path.join(TAB_PATH, f"top_corr_differences_{c1_id}_vs_{c2_id}.csv"), index=False)
    plot_corr_diff_heatmap(diff, f"corr_diff_heatmap_{c1_id}_minus_{c2_id}.png",
                           f"Correlation diff heatmap: class {c1_id} minus class {c2_id}")

    # 3.2) Два предмета, которые в выборке вел один и тот же преподаватель (если возможно)
    same_instr = pick_two_classes_same_instructor(df_clean)
    if same_instr is not None:
        instr_id, a_id, b_id = same_instr
        corr_a = correlation_by_class(df_clean[df_clean["instr"] == instr_id], a_id)
        corr_b = correlation_by_class(df_clean[df_clean["instr"] == instr_id], b_id)
        diff2 = compare_two_corr_matrices(corr_a, corr_b)
        diff2.to_csv(os.path.join(TAB_PATH, f"corr_diff_instr_{instr_id}_class_{a_id}_minus_{b_id}.csv"))
        topdiff2 = top_corr_differences(diff2, top_n=20)
        topdiff2.to_csv(os.path.join(TAB_PATH, f"top_corr_differences_instr_{instr_id}_{a_id}_vs_{b_id}.csv"),
                        index=False)
        plot_corr_diff_heatmap(diff2, f"corr_diff_heatmap_instr_{instr_id}_{a_id}_minus_{b_id}.png",
                               f"Correlation diff heatmap (instr={instr_id}): class {a_id} minus class {b_id}")

    # ============== 4) Сравнение преподавателей ==============
    instr = instructor_stats(df_clean)
    instr.to_csv(os.path.join(TAB_PATH, "instructor_stats.csv"), index=False)
    plot_rank_bar(instr, "instr", "q_mean_ci95_low", "rank_instructors_ci95low.png",
                  "Instructor ranking (lower 95% CI of q_mean)")

    # ================ 5) Сравнение предметов ================
    subj = subject_stats(df_clean)
    subj.to_csv(os.path.join(TAB_PATH, "subject_stats.csv"), index=False)
    plot_rank_bar(subj.head(10), "class", "q_mean_ci95_low", "rank_subjects_top10_ci95low.png",
                  "Top-10 subjects (lower 95% CI of q_mean)")

    # Короткий “лог” в консоль
    print("DONE.")
    print("Raw rows:", len(df))
    print("Clean rows (rule-based):", len(df_clean))
    print("Rule-based outlier share:", (len(df) - len(df_clean)) / len(df))

    rule_mask = flags["is_outlier_any"].astype(bool)
    ml_mask = df_ml_raw["is_outlier_iforest"].astype(bool)
    print("IForest outliers (raw):", int(ml_mask.sum()))
    print("Intersection (rule & IForest):", int((rule_mask & ml_mask).sum()))

if __name__ == "__main__":
    main()