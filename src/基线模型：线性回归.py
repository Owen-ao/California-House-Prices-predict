# -*- coding: utf-8 -*-
"""
加利福尼亚州房价预测
模型1：随机森林回归
@author: Owen Cao
"""
#%%
#1、导入相关库
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#Matplotlib前置汉化操作
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS','DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300

import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
# 线性回归 + Ridge（防止过拟合）
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings("ignore")

#%% 2、读取数据+清洗异常值
"""2-1 读取数据并初探（EDA）注意！！！：读取因路径问题容易报错：
所以读取方式比较复杂，下面方式是在整个项目都下载下来的情况，代码所在的src子文件价与
数据所在的子文件夹data都在房价预测这个根目录文件下这一最普遍情况"""

from pathlib import Path  # 导入pathlib模块

# 获取当前脚本（src/main.py）的路径对象
current_script = Path(__file__)
# 向上两级定位项目根目录
project_root = current_script.parent.parent

# 拼接数据文件路径（项目根目录 + data + housing.csv）
data_path = project_root / "data" / "housing.csv"

# 关键：添加文件存在性检查，抛出友好错误
if not data_path.exists():
    raise FileNotFoundError(
        f"数据文件未找到！\n"
        f"期望的路径：{data_path}\n"
        f"请检查：\n"
        f"1. 项目根目录下是否有data文件夹；\n"
        f"2. data文件夹中是否有housing.csv文件；\n"
        f"3. 文件名是否区分大小写（如Housing.csv和housing.csv不同）。"
    )

# 5. 读取数据（pathlib对象可直接传入pandas）
housing = pd.read_csv(data_path)

print("--数据类型、缺失值--")
print(housing.info())
print("--统计描述--")  
print(housing.describe())
print("--类别分布--")  
print(housing['ocean_proximity'].value_counts())
print("--前五行样本--")
print(housing.head())

#%%2-2 目标变量统计分布
print("\n--目标变量 MedHouseVal 分布统计--")
target_var = housing['median_house_value']
print(target_var.describe().round(2))

#2-3 目标变量分布图（房价中位数）
plt.figure(figsize=(10, 6))
sns.histplot(housing['median_house_value'], bins=50, kde=True, color='dodgerblue')
plt.title("房价中位数分布", fontsize=16, fontweight='bold')
plt.xlabel("房价中位数", fontsize=14)
plt.ylabel("频数", fontsize=14)
plt.grid(True)
plt.tight_layout()
plt.show()

#2-4 发现异常值，对原数据集进行清洗
housing = housing[housing['median_house_value'] <= 500000]
#%%
#3、数据切分（训练集与验证集）
train_set, test_set = train_test_split(housing, test_size=0.2, random_state=66)
housing = train_set.copy()

#%%
#5、处理缺失值（选择中位数填充）
housing["total_bedrooms"].fillna(housing["total_bedrooms"].median(), inplace=True)
test_set["total_bedrooms"].fillna(housing["total_bedrooms"].median(), inplace=True)  
# 用训练集的中位数填测试集

#%%
#6、特征工程（在训练集和测试集都加一样的特征）
for df in [train_set, test_set]:
    df["rooms_per_household"]      = df["total_rooms"] / df["households"]
    df["bedrooms_per_room"]        = df["total_bedrooms"] / df["total_rooms"]
    df["population_per_household"] = df["population"] / df["households"]

#%%
#7、分离特征(输入)与标签（输出）
housing = train_set.drop("median_house_value", axis=1)
housing_labels = train_set["median_house_value"].copy()

test_data = test_set.drop("median_house_value", axis=1)
test_labels = test_set["median_house_value"].copy()

#%%
#8、编码与缩放+模型选择（使用Pipeline+随机森林回归）
num_features = ["longitude", "latitude", "housing_median_age", "total_rooms",
                "total_bedrooms", "population", "households", "median_income",
                "rooms_per_household", "bedrooms_per_room", "population_per_household"]
cat_features = ["ocean_proximity"]

num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy="median")),
    ('std_scaler', StandardScaler()),   #标准化
])

preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_features),
    ("cat", OneHotEncoder(drop='first'), cat_features)  # drop='first' 防止多重共线性
])

#模型换成 Ridge（带L2正则化的线性回归，更稳定）
full_pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model", Ridge(alpha=1.0, random_state=42))   # 正则化强度alpha=1.0 是常用值
])
#%%
#9、交叉验证计算基准RMSE
scores = cross_val_score(full_pipeline, housing, housing_labels,
                         scoring="neg_root_mean_squared_error", cv=10)
print("初始训练RMSE:", -scores.mean())

#%%
#10、调参（基于网格搜索）
param_grid = [
    {'model__alpha': [0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]}
]

grid_search = GridSearchCV(full_pipeline, param_grid, cv=5,
                           scoring='neg_root_mean_squared_error',
                           n_jobs=-1)
grid_search.fit(housing, housing_labels)

print("线性回归最优参数：", grid_search.best_params_)
print(f"线性回归最佳 CV RMSE : {-grid_search.best_score_:,.2f}")

final_model = grid_search.best_estimator_

#%% 11、测试集评估（三项评价指标不变）
final_pred = final_model.predict(test_data)

rmse = np.sqrt(mean_squared_error(test_labels, final_pred))
mae  = mean_absolute_error(test_labels, final_pred)
r2   = r2_score(test_labels, final_pred)

print("\n" + "="*50)
print("     线性回归（Ridge）测试集最终指标")
print("="*50)
print(f"RMSE : {rmse:,.2f} 美元")
print(f"MAE  : {mae:,.2f} 美元")
print(f"R²   : {r2:.4f}")
print("="*50)

#%% 12、展示线性回归系数（替代随机森林回归的“特征重要性”）
linear_model = final_model.named_steps['model']
feature_names = (
    num_features +
    list(final_model.named_steps['preprocess']
         .named_transformers_['cat']
         .get_feature_names_out(['ocean_proximity']))
)

coef_df = pd.DataFrame({
    '特征': feature_names,
    '系数': linear_model.coef_
}).sort_values(by='系数', key=abs, ascending=False).reset_index(drop=True)

print("\n线性回归系数绝对值 Top 15（越大影响越大）")
print(coef_df.head(15))

# 可视化系数
plt.figure(figsize=(10, 8))
top15 = coef_df.head(15)
sns.barplot(data=top15, x='系数', y='特征', palette='coolwarm')
plt.title('线性回归（Ridge）特征系数 Top 15', fontsize=16, fontweight='bold')
plt.xlabel('系数大小（正=正向影响，负=负向影响）')
plt.tight_layout()
plt.show()

#%% 13、预测值 vs 实际值
result_df = pd.DataFrame({
    '实际房价'   : test_labels.values,
    '预测房价'   : final_pred.round(0),
    '绝对误差'   : np.abs(test_labels.values - final_pred),
    '相对误差(%)': np.abs((test_labels.values - final_pred) / test_labels.values) * 100
}).round(2)

print("\n线性回归前20个预测对比：")
print(result_df.head(20))
result_df.to_csv("线性回归_测试集预测结果对比.csv", index=False, encoding='utf-8-sig')

plt.figure(figsize=(10, 8))
plt.scatter(test_labels, final_pred, alpha=0.6, color='steelblue')
plt.plot([0, 500000], [0, 500000], 'r--', lw=2, label='完美预测线')
plt.xlabel('实际房价 (美元)')
plt.ylabel('预测房价 (美元)')
plt.title('线性回归（Ridge）：预测值 vs 实际值', fontsize=16, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

#%%
#13-3 保存完整结果
result_df.to_csv("随机森林_测试集预测结果对比.csv", index=False, encoding='utf-8-sig')