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
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings("ignore")

#%% 2、读取数据+清洗异常值
# 2-1 读取数据并初探（EDA）
#注意：读取方式一：直接在src子文件内运行，为节省代码，我在src文件夹下也放了原数据，另一种方式见线性回归代码
housing = pd.read_csv("housing.csv")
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
#%%%
#2-3 目标变量分布图（房价中位数）
plt.figure(figsize=(10, 6))  # 设置图表大小
sns.histplot(housing['median_house_value'], bins=50, kde=True, color='dodgerblue')
plt.title("房价中位数分布", fontsize=16, fontweight='bold')
plt.xlabel("房价中位数", fontsize=14)
plt.ylabel("频数", fontsize=14)
plt.grid(True)
plt.tight_layout()
plt.show()
#%%
#2-4 发现异常值，对原数据集进行清洗（针对房价人为限高的异常值密集处理）
housing = housing[housing['median_house_value'] <= 500000]
#%%
#2-5 清洗后目标变量分布
plt.figure(figsize=(10, 6))
sns.histplot(housing['median_house_value'], bins=50, kde=True, color='dodgerblue')
plt.title("房价中位数分布", fontsize=16, fontweight='bold')
plt.xlabel("房价中位数", fontsize=14)
plt.ylabel("频数", fontsize=14)
plt.grid(True)
plt.tight_layout()
plt.show()
#%%
# 2-6 异常值检测（箱线图，针对关键数值特征（可选））
plt.figure(figsize=(12, 8))
sns.boxplot(data=housing["population"])  # 可自由选择的数值列
plt.title("数值特征箱线图（异常值检测）", fontsize=16, fontweight='bold')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

#%%
#3、数据切分（训练集与验证集）
train_set, test_set = train_test_split(housing, test_size=0.2, random_state=66)
housing = train_set.copy()

#%%
# 4-1 地理分布图
plt.figure(figsize=(10, 6))
housing.plot(kind="scatter", x="longitude", y="latitude", alpha=0.4,
             s=housing["population"]/100, label="population",
             c="median_house_value", cmap=plt.get_cmap("jet"), colorbar=True)
plt.title("地理分布与房价中位数", fontsize=16, fontweight='bold')
plt.xlabel("经度", fontsize=14)
plt.ylabel("纬度", fontsize=14)
plt.legend(fontsize=12)
plt.tight_layout()
plt.show()

#%%
# 4-2 相关性热力图（仅展示数值列）
numeric_columns = housing.select_dtypes(include=[np.number])  # 自动挑出所有数字列
corr = numeric_columns.corr()

plt.figure(figsize=(10, 8))
ax = sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5, cbar_kws={'shrink': 0.8})
ax.set_title("数值特征相关性热力图", fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.show()

#%%
# 4-3 收入和房价的关系图（散点图 + 回归线）
plt.figure(figsize=(10, 6))
sns.scatterplot(data=housing, x="median_income", y="median_house_value", alpha=0.5, color="darkorange")
sns.regplot(data=housing, x="median_income", y="median_house_value", scatter=False, color='red')
plt.title("收入VS房价", fontsize=16, fontweight='bold')
plt.xlabel("收入中位数", fontsize=14)
plt.ylabel("房价中位数", fontsize=14)
plt.tight_layout()
plt.show()
#%%
# 4-4 类别特征（与海洋距离）与房价关系（箱线图）
plt.figure(figsize=(10, 6))
sns.boxplot(x='ocean_proximity', y='median_house_value', data=housing, palette='Set2')
plt.title("海洋接近度与房价中位数", fontsize=16, fontweight='bold')
plt.xlabel("海洋接近度", fontsize=14)
plt.ylabel("房价中位数", fontsize=14)
plt.tight_layout()
plt.show()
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
# 数值列
num_features = ["longitude", "latitude", "housing_median_age", "total_rooms",
                "total_bedrooms", "population", "households", "median_income",
                "rooms_per_household", "bedrooms_per_room", "population_per_household"]

# 类别列
cat_features = ["ocean_proximity"]

# 数值管道（中位数填充+Z-score归一化）
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy="median")),   # 虽然已经填了，但保险
    ('std_scaler', StandardScaler()),
])

# 完整预处理(对类别列进行独热编码)
preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_features),
    ("cat", OneHotEncoder(), cat_features)
])

# 完整管道（预处理 + 模型）
full_pipeline = Pipeline([
    ("preprocess", preprocessor),
    ("model", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1))
])

#%% 9、 交叉验证计算基准RMSE
#交叉验证计算基准RMSE
scores = cross_val_score(full_pipeline, housing, housing_labels,
                         scoring="neg_root_mean_squared_error", cv=10)
print("初始训练RMSE:", -scores.mean())

#%% 10、调参-基于网格搜索
param_grid = [
    {'model__n_estimators': [300, 500],
     'model__max_features': [8, 10],
     'model__max_depth': [20, 30]}
]

grid_search = GridSearchCV(full_pipeline, param_grid, cv=5,
                           scoring='neg_root_mean_squared_error',
                           n_jobs=-1, return_train_score=False)
grid_search.fit(housing, housing_labels)

print("调参后的最优参数：", grid_search.best_params_)
print(f"调参后最佳 CV RMSE : {-grid_search.best_score_:,.2f}")

final_model = grid_search.best_estimator_   # 最终模型

#%% 11、测试集最终评估 ——评估指标为 RMSE + MAE + R²
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

final_pred = final_model.predict(test_data)

rmse = np.sqrt(mean_squared_error(test_labels, final_pred))
mae  = mean_absolute_error(test_labels, final_pred)
r2   = r2_score(test_labels, final_pred)

print("\n" + "="*50)
print("          测试集最终评估指标")
print("="*50)
print(f"RMSE  (根均方误差)      : {rmse:,.2f} 美元")
print(f"MAE   (平均绝对误差)    : {mae:,.2f} 美元")
print(f"R²    (决定系数)        : {r2:.4f}")
print("="*50)

#%% 12、结果可视化
 # 12-1 取出RandomForest模型
rf = final_model.named_steps['model']                    
feature_names = (
    num_features + 
    list(final_model.named_steps['preprocess']
         .named_transformers_['cat']
         .get_feature_names_out(['ocean_proximity']))
)

importances = pd.DataFrame({
    'feature'    : feature_names,
    'importance' : rf.feature_importances_
}).sort_values('importance', ascending=False).reset_index(drop=True)

#12-2 打印最重要的前15项特征
print("\nTop 15 最重要的特征：")
print(importances.head(15))

#12-3 特征重要性可视化（特征重要性排行榜）
plt.figure(figsize=(10, 8))
sns.barplot(data=importances.head(15), x='importance', y='feature', palette='viridis')
plt.title('随机森林特征重要性 Top 15', fontsize=16, fontweight='bold')
plt.xlabel('重要性得分')
plt.tight_layout()
plt.show()

#%% 13、 预测值与实际值输出
#13-1 取出结果
result_df = pd.DataFrame({
    '实际房价'   : test_labels.values,
    '预测房价'   : final_pred,
    '绝对误差'   : np.abs(test_labels.values - final_pred),
    '相对误差(%)': np.abs((test_labels.values - final_pred) / test_labels.values) * 100
}).round(2)
#13-2 打印结果样例
print("\n前20个测试样本预测对比：")
print(result_df.head(20))

#13-3 保存完整结果
result_df.to_csv("随机森林_测试集预测结果对比.csv", index=False, encoding='utf-8-sig')

#13-4 预测结果直观展示（输出为散点图）
plt.figure(figsize=(10, 8))
plt.scatter(test_labels, final_pred, alpha=0.6, color='steelblue', label='预测点')
plt.plot([test_labels.min(), test_labels.max()], 
         [test_labels.min(), test_labels.max()], 
         'r--', lw=2, label='完美预测线')
plt.xlabel('实际房价 (美元)')
plt.ylabel('预测房价 (美元)')
plt.title('随机森林：预测值 vs 实际值', fontsize=16, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


