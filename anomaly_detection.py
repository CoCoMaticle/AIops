import pandas as pd
import numpy as np
import matplotlib
matplotlib.rcParams["font.sans-serif"] = ["SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)
import data_clean as dc


def prepare_data(filepath):
    """
    读数据、清洗、构造特征和真实标签

    参数:
        filepath: 原始数据路径

    返回:
        X: 特征矩阵 (DataFrame)
        y_true: 真实标签（1=异常, 0=正常）
        df_clean: 清洗后的完整 DataFrame（含原始文本列，用于后续分析）
    """
    df = pd.read_csv(filepath, encoding="utf-8")

    # 清洗
    df = dc.handle_missing_values(df)
    df = dc.handle_duplicates(df)
    df = dc.handle_outliers(df)

    # 构造真实标签：bill_status != "正常" 即为异常
    y_true = (df["bill_status"] != "正常").astype(int)

    # 保存清洗后数据用于后续分布分析
    df_clean = df.copy()

    # 分离特征：排除 user_id (ID列)、bill_status (答案泄露)、root_cause (目标变量)
    drop_cols = ["user_id", "bill_status", "root_cause"]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # base_station → One-Hot 编码
    if "base_station" in X.columns:
        X = pd.get_dummies(X, columns=["base_station"], dtype=int)

    # 数值特征标准化
    num_cols = ["call_duration", "cost", "signal_strength", "drop_rate", "create_hour"]
    scaler = StandardScaler()
    X[num_cols] = scaler.fit_transform(X[num_cols])

    print(f"\n--- 异常检测数据准备 ---")
    print(f"  特征维度: {X.shape}")
    print(f"  正常样本: {(y_true == 0).sum()}, 异常样本: {(y_true == 1).sum()}")
    print(f"  异常比例: {y_true.mean():.2%}")

    return X, y_true, df_clean


def train_isolation_forest(X, contamination=0.15, random_state=42):
    """
    训练孤立森林模型

    参数:
        X: 特征矩阵
        contamination: 预期异常比例
        random_state: 随机种子

    返回:
        model: 训练好的 IsolationForest
        y_pred: 预测结果（-1=异常, 1=正常）
        y_scores: 异常分数（越低越异常）
    """
    model = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_estimators=100,
        n_jobs=-1
    )
    y_pred = model.fit_predict(X)
    # decision_function: 正常样本得分高，异常样本得分低（负数）
    y_scores = model.decision_function(X)

    n_anomalies = (y_pred == -1).sum()
    print(f"\n--- 孤立森林训练完成 ---")
    print(f"  参数: contamination={contamination}, n_estimators=100")
    print(f"  检测到的异常: {n_anomalies} ({n_anomalies / len(y_pred):.2%})")

    return model, y_pred, y_scores


def evaluate(y_true, y_pred, y_scores):
    """
    评估检测效果：准确率、精确率、召回率、F1、混淆矩阵

    参数:
        y_true: 真实标签（1=异常, 0=正常）
        y_pred: 孤立森林预测（-1=异常, 1=正常）
        y_scores: 异常分数
    """
    # 转换孤立森林标签：-1 → 1（异常），1 → 0（正常）
    y_pred_bin = np.where(y_pred == -1, 1, 0)

    acc = accuracy_score(y_true, y_pred_bin)
    prec = precision_score(y_true, y_pred_bin, zero_division=0)
    rec = recall_score(y_true, y_pred_bin, zero_division=0)
    f1 = f1_score(y_true, y_pred_bin, zero_division=0)

    print(f"\n--- 异常检测评估 ---")
    print(f"  准确率 (Accuracy):  {acc:.4f}")
    print(f"  精确率 (Precision): {prec:.4f}")
    print(f"  召回率 (Recall):    {rec:.4f}")
    print(f"  F1 分数:            {f1:.4f}")
    print(f"\n  分类报告:")
    print(f"  {classification_report(y_true, y_pred_bin, target_names=['正常', '异常'], zero_division=0)}")

    # 混淆矩阵
    cm = confusion_matrix(y_true, y_pred_bin)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["正常", "异常"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title("Confusion Matrix — Isolation Forest", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  混淆矩阵已保存至: confusion_matrix.png")


def analyze_anomalies(df_clean, y_pred):
    """
    分析极端异常样本的分布特征

    参数:
        df_clean: 清洗后的完整数据（含原始文本列）
        y_pred: 孤立森林预测（-1=异常, 1=正常）
    """
    # 标记检测结果
    df_clean = df_clean.copy()
    df_clean["iforest_label"] = np.where(y_pred == -1, "检测为异常", "检测为正常")
    df_clean["true_label"] = np.where(df_clean["bill_status"] != "正常", "真实异常", "真实正常")

    anomalies = df_clean[y_pred == -1]
    true_anomalies = df_clean[df_clean["bill_status"] != "正常"]

    # 命中分析
    tp = df_clean[(y_pred == -1) & (df_clean["bill_status"] != "正常")]
    fn = df_clean[(y_pred == 1) & (df_clean["bill_status"] != "正常")]
    fp = df_clean[(y_pred == -1) & (df_clean["bill_status"] == "正常")]

    print(f"\n--- 异常样本分布分析 ---")
    print(f"  正确检测的异常 (TP): {len(tp)}")
    print(f"  漏检的真实异常 (FN): {len(fn)}")
    print(f"  误报的正常样本 (FP): {len(fp)}")

    # 数值特征对比
    num_cols = ["call_duration", "cost", "signal_strength", "drop_rate"]
    print(f"\n  数值特征均值对比:")
    print(f"  {'特征':<20} {'TP(正确检出)':>12} {'FN(漏检)':>12} {'全部正常':>12}")
    print(f"  {'-'*58}")
    normal_all = df_clean[df_clean["bill_status"] == "正常"]
    for col in num_cols:
        print(f"  {col:<20} {tp[col].mean():>12.3f} {fn[col].mean():>12.3f} {normal_all[col].mean():>12.3f}")

    # 异常样本中 bill_status 分布
    print(f"\n  被检出异常的 bill_status 分布:")
    status_dist = anomalies["bill_status"].value_counts()
    for status, count in status_dist.items():
        print(f"    {status}: {count} ({count / len(anomalies):.1%})")

    # === 可视化 ===
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 图1: 箱线图 — 异常 vs 正常 特征分布
    plot_data = df_clean.copy()
    plot_data["样本类型"] = plot_data["iforest_label"]
    for i, col in enumerate(num_cols):
        ax = axes[i // 2][i % 2]
        data_groups = [
            normal_all[col].values,
            tp[col].values,
            fn[col].values,
            fp[col].values,
        ]
        bp = ax.boxplot(data_groups, label=["正常", "TP", "FN", "FP"], patch_artist=True)
        colors = ["#4CAF50", "#FF9800", "#F44336", "#9C27B0"]
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax.set_title(col, fontsize=12)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Feature Distribution by Detection Result", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig("anomaly_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  分布对比图已保存至: anomaly_distribution.png")


def report_visualizations(df_clean):
    """
    生成可视化报告：
    1. 异常话单根因分布饼图
    2. 按小时统计的异常话单数量折线图

    参数:
        df_clean: 清洗后的完整数据（含原始文本列）
    """
    # 筛选真实异常
    anomalies = df_clean[df_clean["bill_status"] != "正常"]
    print(f"\n--- 可视化报告 ---")
    print(f"  真实异常样本总数: {len(anomalies)}")

    # ============ 图1: 异常根因分布饼图 ============
    root_cause_counts = anomalies["root_cause"].value_counts()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    colors_pie = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#F9CA24", "#FF8C42"]
    wedges, texts, autotexts = ax1.pie(
        root_cause_counts.values,
        labels=root_cause_counts.index,
        autopct="%1.1f%%",
        colors=colors_pie[:len(root_cause_counts)],
        startangle=90,
        pctdistance=0.6
    )
    ax1.set_title("Anomaly Root Cause Distribution", fontsize=13, fontweight="bold")

    # ============ 图2: 按小时异常数量折线图 ============
    hourly_counts = anomalies.groupby("create_hour").size()
    # 补全 0-23 小时
    hourly_full = pd.Series(0, index=range(24))
    hourly_full[hourly_counts.index] = hourly_counts.values

    ax2.plot(hourly_full.index, hourly_full.values, marker="o", linewidth=2,
             color="#2E86AB", markersize=6, markerfacecolor="white",
             markeredgewidth=2, markeredgecolor="#2E86AB")
    ax2.fill_between(hourly_full.index, hourly_full.values, alpha=0.15, color="#2E86AB")
    # 标注均值线和±1标准差线
    mean_val = hourly_full.mean()
    std_val = hourly_full.std()
    ax2.axhline(mean_val, color="#F44336", linestyle="--", linewidth=1.2, label=f"Mean ({mean_val:.0f})")
    ax2.axhline(mean_val + std_val, color="#FF9800", linestyle=":", linewidth=1, label=f"+1 Std ({mean_val + std_val:.0f})")
    ax2.axhline(mean_val - std_val, color="#FF9800", linestyle=":", linewidth=1, label=f"-1 Std ({mean_val - std_val:.0f})")
    ax2.set_xlabel("Hour of Day", fontsize=12)
    ax2.set_ylabel("Anomaly Count", fontsize=12)
    ax2.set_title("Anomaly Count by Hour", fontsize=13, fontweight="bold")
    ax2.set_xticks(range(0, 24, 2))
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("Anomaly Analysis Report", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig("anomaly_report.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  报告图已保存至: anomaly_report.png")
    print(f"  - 根因分布: {dict(root_cause_counts)}")
    print(f"  - 小时均值: {mean_val:.1f}, 标准差: {std_val:.1f}")
