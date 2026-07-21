import pandas as pd
import numpy as np
import matplotlib
matplotlib.rcParams["font.sans-serif"] = ["SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import data_clean as dc



###############                   数据加载与可视化                  ##################
# 导入数据
df = pd.read_csv("telecom_bill_data.csv")
print(df.head())

# 统计数据条数
print(df.shape)
# 统计缺失值
print(df.isnull().sum())

# 	分析bill_status（话单状态）的分布比例，绘制柱状图


bill_status_counts = df["bill_status"].value_counts()
print(bill_status_counts)
bill_status_counts.plot(kind="bar")
plt.show()


# 	分析drop_rate（基站掉话率）、signal_strength（信号强度）的分布特征（如均值、标准差、极值），绘制箱线图
drop_rate_stats = df["drop_rate"].describe()
signal_strength_stats = df["signal_strength"].describe()
print(drop_rate_stats)
print(signal_strength_stats)
plt.boxplot(df["drop_rate"])
plt.xlabel("drop_rate")
plt.show()

plt.boxplot(df["signal_strength"])
plt.xlabel("signal_strength")
plt.show()



####################             数据预处理            #####################
# 处理缺失值（关键字段如cost/base_station缺失需填充，非关键字段可删除）
output_file = "telecom_bill_data_cleaned.csv"

print("=" * 40)
print("  电信话单数据清洗")
print("=" * 40)

df = dc.handle_missing_values(df)
df = dc.handle_duplicates(df)
df = dc.handle_outliers(df)
dc.save_data(df, output_file)

print("\n" + "=" * 40)
print("  清洗完成")
print("=" * 40)




## 将base_station（归属基站）、bill_status（话单状态）等分类特征转换为数值特征
# 目标变量：Label Encoding
df, label_encoder = dc.encode_target(df, "root_cause")

# 特征列：两种编码方式任选其一
# 方式A：One-Hot 编码（推荐，适用逻辑回归、SVM、神经网络等距离型模型）
df = dc.encode_features_onehot(df, columns=["base_station", "bill_status"])
# 方式B：Label 编码（适用随机森林、XGBoost 等树模型）
# df, ordinal_encoder = dc.encode_features_label(df, columns=["base_station", "bill_status"])


# 特征标准化：对数值特征消除量纲差异
# method="standard" → StandardScaler (z-score), method="minmax" → MinMaxScaler ([0, 1])
df, scaler = dc.standardize_features(
    df,
    columns=["call_duration", "cost", "signal_strength", "drop_rate"],
    method="standard"
)


print(f"\n编码后数据列名: {list(df.columns)}")
print(f"编码后数据预览:\n{df.head()}")



# 特征重要性分析：随机森林
importance_df = dc.analyze_feature_importance(df, target="root_cause")





# ====================           异常检测              ====================
import anomaly_detection as ad

# 重新读取原始数据做异常检测（独立管道，不依赖上文的 df）
X, y_true, df_clean = ad.prepare_data("telecom_bill_data.csv")
model, y_pred, y_scores = ad.train_isolation_forest(X)
ad.evaluate(y_true, y_pred, y_scores)
ad.analyze_anomalies(df_clean, y_pred)
ad.report_visualizations(df_clean)







