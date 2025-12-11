 **数据集特征**

**--数据类型、缺失值--**

<class 'pandas.core.frame.DataFrame'>

RangeIndex: 20640 entries, 0 to 20639

Data columns (total 10 columns):

 #   Column              Non-Null Count  Dtype

---

 0   longitude           20640 non-null  float64

 1   latitude            20640 non-null  float64

 2   housing\_median\_age  20640 non-null  float64

 3   total\_rooms         20640 non-null  float64

 4   total\_bedrooms      **20433 non-null  float64**

 5   population          20640 non-null  float64

 6   households          20640 non-null  float64

 7   median\_income       20640 non-null  float64

 8   median\_house\_value  20640 non-null  float64

 9   ocean\_proximity     20640 non-null  object

dtypes: float64(9), object(1)

memory usage: 1.6+ MB

None

**--统计描述--**

          longitude      latitude  ...  median\_income  median\_house\_value

count  20640.000000  20640.000000  ...   20640.000000        20640.000000

mean    -119.569704     35.631861  ...       3.870671       206855.816909

std        2.003532      2.135952  ...       1.899822       115395.615874

min     -124.350000     32.540000  ...       0.499900        14999.000000

25%     -121.800000     33.930000  ...       2.563400       119600.000000

50%     -118.490000     34.260000  ...       3.534800       179700.000000

75%     -118.010000     37.710000  ...       4.743250       264725.000000

max     -114.310000     41.950000  ...      15.000100       500001.000000



\[8 rows x 9 columns]



**--类别分布--**

ocean\_proximity

<1H OCEAN     9136

INLAND        6551

NEAR OCEAN    2658

NEAR BAY      2290

ISLAND           5

Name: count, dtype: int64

**--前五行样本--**

   longitude  latitude  ...  median\_house\_value  ocean\_proximity

0    -122.23     37.88  ...            452600.0         NEAR BAY

1    -122.22     37.86  ...            358500.0         NEAR BAY

2    -122.24     37.85  ...            352100.0         NEAR BAY

3    -122.25     37.85  ...            341300.0         NEAR BAY

4    -122.25     37.85  ...            342200.0         NEAR BAY



\[5 rows x 10 columns]



**--目标变量 MedHouseVal 分布统计--**

count     20640.00

mean     206855.82

std      115395.62

min       14999.00

25%      119600.00

50%      179700.00

75%      264725.00

max      500001.00

Name: median\_house\_value, dtype: float64



 

