import pandas as pd
import numpy as np
import matplotlib
matplotlib.rcParams["font.sans-serif"] = ["SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False


def load_data(filepath):
    """读取CSV数据文件"""
    df = pd.read_csv(filepath, encoding="utf-8")
    print(f"原始数据行数: {len(df)}")
    return df


def handle_missing_values(df):
    """
    缺失值处理：
    - 关键字段（cost/base_station）：填充
    - 非关键字段：删除所在行
    """
    critical_cols = ["cost", "base_station"]
    non_critical_cols = ["call_duration", "signal_strength", "drop_rate"]

    original_count = len(df)
    fill_stats = {}

    # 关键字段：cost 用中位数，base_station 用众数
    for col in critical_cols:
        missing_count = df[col].isna().sum()
        if missing_count > 0:
            if col == "cost":
                fill_value = df[col].median()
                fill_stats[col] = (missing_count, f"中位数={fill_value:.2f}")
            else:
                fill_value = df[col].mode()[0]
                fill_stats[col] = (missing_count, f"众数={fill_value}")
            df[col].fillna(fill_value, inplace=True)

    # 非关键字段：有缺失就删行
    before_drop = len(df)
    df.dropna(subset=non_critical_cols, inplace=True)
    after_drop = len(df)

    # 打印缺失值处理报告
    print(f"\n--- 缺失值处理 ---")
    if fill_stats:
        for col, (count, val) in fill_stats.items():
            print(f"  [{col}] 填充了 {count} 个缺失值（{val}）")
    else:
        print(f"  所有关键字段无缺失值")
    dropped = before_drop - after_drop
    if dropped > 0:
        print(f"  非关键字段缺失，删除 {dropped} 行")
    else:
        print(f"  非关键字段无缺失值，无需删行")

    return df


def handle_duplicates(df):
    """
    重复值去重：
    按 user_id + create_hour + call_duration 组合键去重，保留第一条
    """
    subset = ["user_id", "create_hour", "call_duration"]
    before = len(df)
    df.drop_duplicates(subset=subset, keep="first", inplace=True)
    after = len(df)

    removed = before - after
    print(f"\n--- 重复值处理 ---")
    if removed > 0:
        print(f"  按 {subset} 去重，删除 {removed} 条重复记录")
    else:
        print(f"  未发现重复记录，无需去重")

    return df


def handle_outliers(df):
    """
    异常值处理：
    - call_duration < 0 → 0
    - call_duration > 600 → 中位数
    - cost < 0 → 0
    - cost > 10 → 中位数
    - signal_strength > -50 → -50
    - drop_rate < 0 → 0, drop_rate > 1 → 1
    """
    outlier_stats = {}

    # call_duration 异常处理
    call_median = df["call_duration"].median()
    neg_count = (df["call_duration"] < 0).sum()
    high_count = (df["call_duration"] > 600).sum()
    if neg_count > 0:
        df.loc[df["call_duration"] < 0, "call_duration"] = 0
        outlier_stats["call_duration < 0"] = (neg_count, "替换为 0")
    if high_count > 0:
        df.loc[df["call_duration"] > 600, "call_duration"] = call_median
        outlier_stats["call_duration > 600"] = (
            high_count, f"替换为中位数={call_median:.2f}"
        )

    # cost 异常处理
    cost_median = df["cost"].median()
    neg_cost = (df["cost"] < 0).sum()
    high_cost = (df["cost"] > 10).sum()
    if neg_cost > 0:
        df.loc[df["cost"] < 0, "cost"] = 0
        outlier_stats["cost < 0"] = (neg_cost, "替换为 0")
    if high_cost > 0:
        df.loc[df["cost"] > 10, "cost"] = cost_median
        outlier_stats["cost > 10"] = (high_cost, f"替换为中位数={cost_median:.2f}")

    # signal_strength 信号过强截断
    signal_high = (df["signal_strength"] > -50).sum()
    if signal_high > 0:
        df.loc[df["signal_strength"] > -50, "signal_strength"] = -50
        outlier_stats["signal_strength > -50"] = (signal_high, "替换为 -50")

    # drop_rate 边界处理
    droprate_low = (df["drop_rate"] < 0).sum()
    droprate_high = (df["drop_rate"] > 1).sum()
    if droprate_low > 0:
        df.loc[df["drop_rate"] < 0, "drop_rate"] = 0
        outlier_stats["drop_rate < 0"] = (droprate_low, "替换为 0")
    if droprate_high > 0:
        df.loc[df["drop_rate"] > 1, "drop_rate"] = 1
        outlier_stats["drop_rate > 1"] = (droprate_high, "替换为 1")

    print(f"\n--- 异常值处理 ---")
    if outlier_stats:
        for field, (count, action) in outlier_stats.items():
            print(f"  [{field}]: {count} 个异常值 → {action}")
    else:
        print(f"  未发现异常值")

    return df


def save_data(df, filepath):
    """保存清洗后的数据"""
    df.to_csv(filepath, index=False, encoding="utf-8")
    print(f"\n清洗后数据行数: {len(df)}")
    print(f"数据已保存至: {filepath}")


def encode_target(df, column="root_cause"):
    """
    目标变量 Label Encoding
    将 root_cause 文字标签转为 0~n_classes-1 的整数
    返回 (df, encoder) 方便后续反向解码
    """
    from sklearn.preprocessing import LabelEncoder

    le = LabelEncoder()
    df[column] = le.fit_transform(df[column])

    print(f"\n--- 目标变量编码 ---")
    print(f"  列: {column}")
    for i, label in enumerate(le.classes_):
        print(f"    {i} → {label}")

    return df, le


def encode_features_label(df, columns=None):
    """
    特征列 Label Encoding
    使用 OrdinalEncoder 将每列转为 0/1/2/... 整数
    适用后续使用树模型（随机森林、XGBoost 等）的场景
    """
    from sklearn.preprocessing import OrdinalEncoder

    if columns is None:
        columns = ["base_station", "bill_status"]

    oe = OrdinalEncoder()
    df[columns] = oe.fit_transform(df[columns]).astype(int)

    print(f"\n--- 特征 Label 编码 ---")
    for col, cats in zip(columns, oe.categories_):
        print(f"  [{col}]: {list(cats)} → {list(range(len(cats)))}")

    return df, oe


def encode_features_onehot(df, columns=None):
    """
    特征列 One-Hot Encoding
    使用 pd.get_dummies 将每列展开为多个 0/1 列
    适用后续使用距离型模型（逻辑回归、SVM、神经网络等）的场景
    """
    if columns is None:
        columns = ["base_station", "bill_status"]

    original_cols = df.columns.tolist()
    df = pd.get_dummies(df, columns=columns, dtype=int)

    new_cols = [c for c in df.columns if c not in original_cols]
    print(f"\n--- 特征 One-Hot 编码 ---")
    print(f"  原始列数: {len(original_cols)}, 新增列数: {len(new_cols)}, 总列数: {len(df.columns)}")
    print(f"  新增列: {new_cols}")

    return df


def standardize_features(df, columns=None, method="standard"):
    """
    数值特征标准化，消除量纲差异

    参数:
        df: DataFrame
        columns: 要标准化的列名列表，默认 ["call_duration", "cost", "signal_strength", "drop_rate"]
        method: "standard" → StandardScaler (z-score)
                "minmax"   → MinMaxScaler (缩放到 [0, 1])

    返回:
        (df, scaler) — 标准化后的 DataFrame 和 scaler 对象（方便对新数据变换）
    """
    from sklearn.preprocessing import StandardScaler, MinMaxScaler

    if columns is None:
        columns = ["call_duration", "cost", "signal_strength", "drop_rate"]

    # 剔除不存在的列（如 One-Hot 后 base_station 已不存在）
    columns = [c for c in columns if c in df.columns]

    if method == "minmax":
        scaler = MinMaxScaler()
    else:
        scaler = StandardScaler()

    # 记录标准化前的统计量
    before_stats = df[columns].describe().loc[["mean", "std"]]

    df[columns] = scaler.fit_transform(df[columns])

    # 记录标准化后的统计量
    after_stats = df[columns].describe().loc[["mean", "std"]]

    method_name = "StandardScaler (z-score)" if method == "standard" else "MinMaxScaler ([0, 1])"
    print(f"\n--- 特征标准化 ({method_name}) ---")
    for col in columns:
        print(f"  [{col}]: 均值 {before_stats.loc['mean', col]:.3f} → {after_stats.loc['mean', col]:.3f}, "
              f"标准差 {before_stats.loc['std', col]:.3f} → {after_stats.loc['std', col]:.3f}")

    return df, scaler


def analyze_feature_importance(df, target="root_cause", exclude=None):
    """
    基于随机森林的特征重要性分析

    参数:
        df: 预处理后的 DataFrame
        target: 目标变量列名
        exclude: 要排除的列名列表，默认排除 user_id

    返回:
        importance_df: 按重要性降序排列的特征重要性 DataFrame
    """
    from sklearn.ensemble import RandomForestClassifier
    import matplotlib.pyplot as plt

    if exclude is None:
        exclude = ["user_id"]

    # 分离特征和目标
    feature_cols = [c for c in df.columns if c != target and c not in exclude]
    X = df[feature_cols]
    y = df[target].astype(int)

    # 随机森林特征重要性
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    importances = rf.feature_importances_

    # 汇总排序
    importance_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": importances.round(6),
    })
    importance_df = importance_df.sort_values("importance", ascending=False).reset_index(drop=True)
    importance_df.index = importance_df.index + 1
    importance_df.index.name = "rank"

    # 打印报告
    print(f"\n--- 特征重要性分析（随机森林） ---")
    print(f"  特征总数: {len(feature_cols)}")
    print(f"  排除列: {exclude}")
    print(f"\n  {'排名':<4} {'特征':<35} {'重要性':>10}")
    print(f"  {'-'*51}")
    for rank, row in importance_df.iterrows():
        print(f"  {rank:<4} {row['feature']:<35} {row['importance']:>10.6f}")

    # 绘制水平柱状图
    top_n = min(15, len(importance_df))
    plot_df = importance_df.head(top_n).sort_values("importance", ascending=True)

    _, ax = plt.subplots(figsize=(10, 6))
    ax.barh(plot_df["feature"], plot_df["importance"], color="darkorange", edgecolor="white")
    ax.set_title("Random Forest Feature Importance", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  柱状图已保存至: feature_importance.png")

    return importance_df
