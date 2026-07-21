import pandas as pd
import numpy as np

np.random.seed(42)
data_size = 10000

# 构造基础字段
data = {
    "user_id": np.random.randint(10000, 99999, size=data_size),
    "call_duration": np.random.normal(120, 40, size=data_size).clip(0, 600),
    "cost": np.round(np.random.normal(1.2, 0.5, size=data_size).clip(0, 10), 2),
    "base_station": np.random.choice(["BS001", "BS002", "BS003", "BS004", "BS005"], size=data_size),
    "bill_status": np.random.choice(["正常", "缺失", "费用异常", "状态错误"], size=data_size, p=[0.85, 0.05, 0.07, 0.03]),
    "create_hour": np.random.randint(0, 24, size=data_size),
    "signal_strength": np.random.normal(-75, 10, size=data_size).clip(-120, -50),
    "drop_rate": np.random.normal(0.02, 0.01, size=data_size).clip(0, 0.1)
}

# 构造根因标签
root_cause = []
for idx, status in enumerate(data["bill_status"]):
    if status == "正常":
        root_cause.append("无异常")
    elif status == "缺失":
        if data["drop_rate"][idx] > 0.03:
            root_cause.append("网络问题-传输链路丢包")
        else:
            root_cause.append("设备故障-基站硬件故障")
    elif status == "费用异常":
        root_cause.append("系统问题-计费系统漏洞")
    else:
        root_cause.append(np.random.choice(["用户行为异常-手机终端故障", "外部因素-自然灾害"], p=[0.7, 0.3]))

data["root_cause"] = root_cause
df = pd.DataFrame(data)

# 保存为CSV文件
df.to_csv("telecom_bill_data.csv", index=False, encoding="utf-8")
print("数据生成完成，保存为telecom_bill_data.csv")
