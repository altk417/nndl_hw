import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. 个人配置
# 设置matplotlib字体以支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows系统常用 SimHei
plt.rcParams['axes.unicode_minus'] = False

# 2. 数据获取 (从本地 JSONL 文件加载)
base_path = r'E:\大三上\深度学习\作业一\datasets\Genius-Society\Pima'
print(f"正在从本地目录读取数据: {base_path}")

try:
    # 读取三个分卷文件
    df_train = pd.read_json(os.path.join(base_path, 'train.jsonl'), lines=True)
    df_test = pd.read_json(os.path.join(base_path, 'test.jsonl'), lines=True)
    df_val = pd.read_json(os.path.join(base_path, 'validation.jsonl'), lines=True)

    # 合并数据
    df = pd.concat([df_train, df_test, df_val], ignore_index=True)
    print(f"数据加载成功！共加载 {len(df)} 条数据。")

except ValueError as e:
    print(f"读取失败: {e}")
    exit()
except FileNotFoundError as e:
    print(f"文件未找到: {e}")
    exit()

# 3. 特征工程 (对应实验要求 1)

# 3.1 删除无关的 ID 列
if 'ID' in df.columns:
    df = df.drop('ID', axis=1)
    print("已移除无关特征 'ID'。")

# 3.2 处理零值
cols_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
valid_cols = [c for c in cols_with_zeros if c in df.columns]

# 将 0 替换为 NaN 并用均值填充
df[valid_cols] = df[valid_cols].replace(0, np.nan)
for col in valid_cols:
    df[col] = df[col].fillna(df[col].mean())

# 3.3 数据标准化
target_col = 'Outcome'
if target_col not in df.columns:
    target_col = df.columns[-1]

X = df.drop(target_col, axis=1)
y = df[target_col]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)

print("特征工程处理完成 (ID移除 + 0值填充 + 标准化)。")

# 4. 模型训练与评估 (对应实验要求 2)
train_sizes = [0.75, 0.8, 0.85]

print(f"使用的训练集比例: {train_sizes}")

model = LogisticRegression()
best_model = None
best_acc = 0

print("\n--- 模型准确率测试结果  ---")
for size in train_sizes:
    # 拆分数据集
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled_df, y, train_size=size, random_state=42
    )

    # 训练
    model.fit(X_train, y_train)

    # 预测
    y_pred = model.predict(X_test)

    # 评估
    acc = accuracy_score(y_test, y_pred)
    print(f"Train Size: {size:.2f} | Test Accuracy: {acc:.4f}")

    best_model = model

# 5. 可视化 1: 逻辑回归散点图 (对应实验要求 2)
feature_to_plot = 'Glucose'
if feature_to_plot not in X.columns:
    feature_to_plot = X.columns[1]

plt.figure(figsize=(10, 6))
# 绘制真实数据点
plt.scatter(X_scaled_df[feature_to_plot], y, color='blue', alpha=0.3, label='真实数据点')

# 绘制拟合曲线
x_min, x_max = X_scaled_df[feature_to_plot].min(), X_scaled_df[feature_to_plot].max()
x_curve = np.linspace(x_min, x_max, 300)

#构造 DataFrame 格式的输入数据，避免 sklearn 警告
X_curve_df = pd.DataFrame(np.zeros((300, X.shape[1])), columns=X.columns)
X_curve_df[feature_to_plot] = x_curve # 只改变目标特征，其他保持为0(均值)

y_prob = best_model.predict_proba(X_curve_df)[:, 1]

plt.plot(x_curve, y_prob, color='red', linewidth=2, label='逻辑回归拟合曲线')
plt.title(f'逻辑回归散点图: {feature_to_plot} (血糖) 与 糖尿病结果的关系')
plt.xlabel(f'{feature_to_plot} (标准化后)')
plt.ylabel('患病概率')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()

# 6. 可视化 2: 特征重要性分析 (对应实验要求 3)
coefs = best_model.coef_[0]
feature_importance = pd.DataFrame({
    '特征': X.columns,
    '系数': coefs,
    '绝对值系数': np.abs(coefs)
})
feature_importance = feature_importance.sort_values(by='绝对值系数', ascending=False)

print("\n--- 特征重要性排序  ---")
print(feature_importance[['特征', '系数']])

plt.figure(figsize=(10, 6))
#修复 Seaborn 警告: 添加 hue 和 legend=False
sns.barplot(x='系数', y='特征', data=feature_importance, hue='特征', palette='viridis', legend=False)
plt.title('特征重要性分析')
plt.axvline(x=0, color='black', linestyle='--')
plt.grid(True, axis='x', linestyle='--', alpha=0.5)
plt.show()