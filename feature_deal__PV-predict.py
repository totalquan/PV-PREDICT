"""
专业级光伏功率预测系统
整合特征工程、季节划分、相似日处理及预测模型
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

# 机器学习相关
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import silhouette_score, mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor

# 可视化
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# 设置样式
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class PVDataGenerator:
    """光伏数据生成器（用于模拟真实数据）"""
    
    def __init__(self, start_date='2023-01-01', n_days=730, latitude=30.0):
        self.start_date = pd.to_datetime(start_date)
        self.n_days = n_days
        self.latitude = latitude
        self.data = None
        
    def generate_realistic_data(self) -> pd.DataFrame:
        """生成模拟的真实光伏电站数据"""
        dates = pd.date_range(start=self.start_date, periods=self.n_days*24, freq='H')
        n_samples = len(dates)
        
        # 基础时间特征
        day_of_year = dates.dayofyear
        hour_of_day = dates.hour
        month = dates.month
        
        # 1. 太阳位置计算
        solar_declination = 23.45 * np.sin(np.radians(360 * (284 + day_of_year) / 365))
        hour_angle = 15 * (hour_of_day - 12)
        
        solar_elevation = np.degrees(np.arcsin(
            np.sin(np.radians(self.latitude)) * np.sin(np.radians(solar_declination)) +
            np.cos(np.radians(self.latitude)) * np.cos(np.radians(solar_declination)) * 
            np.cos(np.radians(hour_angle))
        ))
        solar_elevation = np.maximum(solar_elevation, 0)  # 地平线以下为0
        
        # 2. 模拟季节和天气模式
        # 季节因子：影响温度和基础辐照度
        season_factor = 0.7 + 0.5 * np.sin(2 * np.pi * (day_of_year - 105) / 365)
        
        # 天气模式：添加随机性和连续性
        np.random.seed(42)
        base_weather = self._generate_weather_pattern(day_of_year, hour_of_day)
        
        # 3. 温度模拟
        base_temp = 10 + 15 * season_factor
        daily_variation = 8 * np.sin(2 * np.pi * (hour_of_day - 6) / 24)
        temperature = base_temp + daily_variation + np.random.normal(0, 2, n_samples)
        
        # 4. 辐照度模拟
        # 日变化（正弦曲线）
        hour_factor = np.zeros_like(hour_of_day, dtype=float)
        day_mask = (hour_of_day >= 6) & (hour_of_day <= 18)
        hour_factor[day_mask] = np.sin(np.pi * (hour_of_day[day_mask] - 6) / 12)
        
        # 天气影响
        weather_factor = 0.3 + 0.7 * base_weather
        
        # 太阳高度角影响
        elevation_factor = np.sin(np.radians(solar_elevation))
        
        # 综合辐照度
        base_irradiance = 800 * season_factor
        irradiance = base_irradiance * hour_factor * weather_factor * elevation_factor
        irradiance = np.maximum(irradiance, 0) + np.random.normal(0, 20, n_samples)
        irradiance[irradiance < 0] = 0
        
        # 5. 云量模拟
        cloud_cover = 1 - weather_factor + np.random.uniform(-0.1, 0.1, n_samples)
        cloud_cover = np.clip(cloud_cover, 0, 1)
        
        # 6. 湿度模拟（与温度负相关）
        humidity = 60 - 0.5 * temperature + np.random.normal(0, 10, n_samples)
        humidity = np.clip(humidity, 20, 95)
        
        # 7. 风速模拟
        wind_speed = 3 + 2 * np.sin(2 * np.pi * hour_of_day / 24) + np.random.exponential(1, n_samples)
        
        # 8. 光伏功率计算
        # 温度对效率的影响
        temp_coefficient = -0.004  # 每度下降0.4%
        temp_factor = 1 + temp_coefficient * (temperature - 25)
        
        # 系统参数
        system_capacity = 1000  # kW
        panel_efficiency = 0.18
        system_area = system_capacity / (panel_efficiency * 1000) * 1000  # m²
        
        # 功率计算
        dc_power = irradiance * panel_efficiency * system_area / 1000  # kW
        inverter_efficiency = 0.96
        ac_power = dc_power * inverter_efficiency * temp_factor
        
        # 添加噪声和限幅
        ac_power = ac_power + np.random.normal(0, system_capacity*0.02, n_samples)
        ac_power = np.maximum(ac_power, 0)
        ac_power = np.minimum(ac_power, system_capacity)
        
        # 夜间功率为0
        night_mask = (hour_of_day < 6) | (hour_of_day > 18)
        ac_power[night_mask] = 0
        
        # 9. 创建DataFrame
        df = pd.DataFrame({
            'timestamp': dates,
            'year': dates.year,
            'month': month,
            'day': dates.day,
            'hour': hour_of_day,
            'day_of_year': day_of_year,
            'day_of_week': dates.dayofweek,
            'is_weekend': (dates.dayofweek >= 5).astype(int),
            'is_holiday': self._generate_holidays(dates),
            
            # 气象特征
            'temperature': np.round(temperature, 1),
            'irradiance': np.round(irradiance, 1),
            'cloud_cover': np.round(cloud_cover, 2),
            'humidity': np.round(humidity, 1),
            'wind_speed': np.round(wind_speed, 1),
            'wind_direction': np.random.randint(0, 360, n_samples),
            
            # 太阳位置特征
            'solar_elevation': np.round(solar_elevation, 1),
            'solar_declination': np.round(solar_declination, 1),
            
            # 目标变量
            'power': np.round(ac_power, 2),
            'capacity': system_capacity,
            'capacity_factor': np.round(ac_power / system_capacity, 4)
        })
        
        # 添加日统计特征
        df['date'] = df['timestamp'].dt.date
        daily_stats = df.groupby('date').agg({
            'power': ['max', 'sum', 'mean', 'std'],
            'temperature': ['max', 'min', 'mean'],
            'irradiance': ['max', 'sum']
        }).round(2)
        
        daily_stats.columns = ['_'.join(col).strip() for col in daily_stats.columns.values]
        daily_stats = daily_stats.reset_index()
        
        df = pd.merge(df, daily_stats, on='date', how='left')
        
        self.data = df
        return df
    
    def _generate_weather_pattern(self, day_of_year, hour_of_day):
        """生成连续的天气模式"""
        n_samples = len(day_of_year)
        
        # 基础天气模式（季节性）
        base_pattern = 0.6 + 0.3 * np.sin(2 * np.pi * (day_of_year - 100) / 365)
        
        # 日变化
        daily_pattern = 0.1 * np.sin(2 * np.pi * hour_of_day / 24)
        
        # 随机波动（具有自相关性）
        np.random.seed(42)
        random_walk = np.cumsum(np.random.randn(n_samples) * 0.1)
        random_walk = (random_walk - random_walk.min()) / (random_walk.max() - random_walk.min())
        
        # 结合所有因素
        weather = 0.5 * base_pattern + 0.3 * random_walk + 0.2 * daily_pattern
        
        # 添加一些极端天气事件
        n_events = n_samples // 100  # 1%的极端天气
        event_indices = np.random.choice(n_samples, n_events, replace=False)
        weather[event_indices] *= np.random.uniform(0.2, 0.5, n_events)  # 恶劣天气
        
        return np.clip(weather, 0.1, 1.0)
    
    def _generate_holidays(self, dates):
        """生成节假日标记"""
        holidays = set()
        years = dates.year.unique()
        
        for year in years:
            # 固定节假日（简化版）
            holidays.update([
                datetime(year, 1, 1).date(),   # 元旦
                datetime(year, 5, 1).date(),   # 劳动节
                datetime(year, 10, 1).date(),  # 国庆节
                datetime(year, 10, 2).date(),
                datetime(year, 10, 3).date(),
            ])
        
        return dates.date.isin(holidays).astype(int)


class FeatureEngineer:
    """特征工程处理器"""
    
    def __init__(self):
        self.scalers = {}
        self.feature_columns = []
        
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """创建完整的特征集"""
        df = df.copy()
        
        # 1. 时间特征
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365.25)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365.25)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        # 2. 太阳位置特征
        df['sunlight_hours'] = np.where(df['solar_elevation'] > 0, 1, 0)
        df['solar_potential'] = df['solar_elevation'] * df['day_sin']
        
        # 3. 气象交互特征
        df['temp_irradiance'] = df['temperature'] * df['irradiance'] / 1000
        df['cloud_temp'] = df['cloud_cover'] * df['temperature']
        df['humidity_temp'] = df['humidity'] * df['temperature'] / 100
        
        # 4. 滞后特征
        for lag in [1, 2, 3, 24, 168]:  # 1h, 2h, 3h, 1天, 1周
            df[f'power_lag_{lag}'] = df['power'].shift(lag)
            df[f'irradiance_lag_{lag}'] = df['irradiance'].shift(lag)
            df[f'temperature_lag_{lag}'] = df['temperature'].shift(lag)
        
        # 5. 滑动窗口特征
        for window in [3, 6, 12, 24]:
            df[f'power_ma_{window}'] = df['power'].rolling(window=window, min_periods=1).mean()
            df[f'power_std_{window}'] = df['power'].rolling(window=window, min_periods=1).std()
            df[f'irradiance_ma_{window}'] = df['irradiance'].rolling(window=window, min_periods=1).mean()
        
        # 6. 差分特征
        df['power_diff_1'] = df['power'].diff(1)
        df['power_diff_24'] = df['power'].diff(24)
        df['temperature_diff_1'] = df['temperature'].diff(1)
        
        # 7. 统计特征
        df['power_skew_24'] = df['power'].rolling(window=24, min_periods=1).skew()
        df['power_kurt_24'] = df['power'].rolling(window=24, min_periods=1).kurt()
        
        # 8. 日期特征
        df['is_morning'] = ((df['hour'] >= 6) & (df['hour'] <= 10)).astype(int)
        df['is_noon'] = ((df['hour'] >= 11) & (df['hour'] <= 14)).astype(int)
        df['is_afternoon'] = ((df['hour'] >= 15) & (df['hour'] <= 18)).astype(int)
        df['is_night'] = ((df['hour'] >= 19) | (df['hour'] <= 5)).astype(int)
        
        # 9. 天气类型（简化）
        conditions = []
        for idx, row in df.iterrows():
            if row['cloud_cover'] < 0.3:
                conditions.append('sunny')
            elif row['cloud_cover'] < 0.7:
                conditions.append('cloudy')
            else:
                conditions.append('overcast')
        df['weather_condition'] = conditions
        
        # 编码天气类型
        weather_dummies = pd.get_dummies(df['weather_condition'], prefix='weather')
        df = pd.concat([df, weather_dummies], axis=1)
        
        # 记录特征列
        self.feature_columns = [col for col in df.columns 
                               if col not in ['timestamp', 'date', 'power', 'weather_condition', 
                                            'capacity', 'capacity_factor', 'day_of_year']]
        
        return df
    
    def normalize_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """标准化特征"""
        df_norm = df.copy()
        
        for col in self.feature_columns:
            if col in df.columns:
                if fit:
                    scaler = StandardScaler()
                    df_norm[col] = scaler.fit_transform(df_norm[[col]].values.reshape(-1, 1))
                    self.scalers[col] = scaler
                else:
                    if col in self.scalers:
                        df_norm[col] = self.scalers[col].transform(df_norm[[col]].values.reshape(-1, 1))
        
        return df_norm


class SeasonClusterer:
    """基于K-means的季节自动划分器"""
    
    def __init__(self, n_seasons: int = 4, method: str = 'kmeans'):
        self.n_seasons = n_seasons
        self.method = method
        self.kmeans = None
        self.scaler = StandardScaler()
        self.season_centers = None
        self.season_map = None
        
    def fit(self, df: pd.DataFrame) -> np.ndarray:
        """训练季节划分模型"""
        # 提取季节特征
        season_features = self._extract_season_features(df)
        
        if self.method == 'kmeans':
            # 标准化
            X_scaled = self.scaler.fit_transform(season_features)
            
            # 确定最优K值
            if self.n_seasons is None:
                self.n_seasons = self._find_optimal_k(X_scaled)
            
            # 训练K-means
            self.kmeans = KMeans(
                n_clusters=self.n_seasons,
                random_state=42,
                n_init=20,
                max_iter=300
            )
            self.kmeans.fit(X_scaled)
            
            # 获取聚类标签
            cluster_labels = self.kmeans.labels_
            self.season_centers = self.kmeans.cluster_centers_
            
            # 评估聚类质量
            silhouette_avg = silhouette_score(X_scaled, cluster_labels)
            print(f"K-means聚类完成，轮廓系数: {silhouette_avg:.3f}")
            
            # 映射聚类标签到季节名称
            season_labels = self._map_clusters_to_seasons(df, cluster_labels)
            
        elif self.method == 'monthly':
            # 传统月份划分
            season_labels = np.array([
                self._get_season_by_month(m) for m in df['month']
            ])
            
        else:
            raise ValueError(f"不支持的季节划分方法: {self.method}")
        
        return season_labels
    
    def _extract_season_features(self, df: pd.DataFrame) -> np.ndarray:
        """提取用于季节聚类的特征"""
        features = []
        feature_names = []
        
        # 1. 日特征（按日期聚合）
        daily_data = df.groupby('date').agg({
            'power': ['mean', 'max', 'sum', 'std'],
            'temperature': ['mean', 'max', 'min'],
            'irradiance': ['mean', 'max', 'sum'],
            'solar_elevation': 'max',
            'hour': 'count'
        }).round(3)
        
        daily_data.columns = ['_'.join(col).strip() for col in daily_data.columns.values]
        daily_data = daily_data.reset_index()
        
        # 对齐到每小时数据
        for col in daily_data.columns:
            if col != 'date':
                aligned_feature = []
                for d in df['date']:
                    if d in daily_data['date'].values:
                        aligned_feature.append(daily_data.loc[daily_data['date'] == d, col].values[0])
                    else:
                        aligned_feature.append(np.nan)
                
                # 填充缺失值
                aligned_feature = pd.Series(aligned_feature).fillna(method='ffill').fillna(method='bfill').values
                features.append(aligned_feature)
                feature_names.append(col)
        
        # 2. 时间特征
        features.append(df['day_sin'].values if 'day_sin' in df.columns 
                       else np.sin(2 * np.pi * df['day_of_year'] / 365.25))
        features.append(df['day_cos'].values if 'day_cos' in df.columns 
                       else np.cos(2 * np.pi * df['day_of_year'] / 365.25))
        feature_names.extend(['day_sin', 'day_cos'])
        
        # 3. 太阳位置特征
        if 'solar_elevation' in df.columns:
            features.append(df['solar_elevation'].values)
            feature_names.append('solar_elevation')
        
        # 组合所有特征
        X = np.column_stack(features)
        
        # 处理缺失值
        X = np.nan_to_num(X, nan=0.0)
        
        self.feature_names = feature_names
        return X
    
    def _find_optimal_k(self, X: np.ndarray, max_k: int = 8) -> int:
        """使用肘部法则和轮廓系数确定最优K值"""
        wcss = []
        silhouette_scores = []
        
        for k in range(2, max_k + 1):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X)
            wcss.append(kmeans.inertia_)
            
            if k > 1:
                score = silhouette_score(X, kmeans.labels_)
                silhouette_scores.append(score)
        
        # 肘部法则：找到拐点
        wcss_diff = np.diff(wcss)
        wcss_diff_ratio = wcss_diff[1:] / wcss_diff[:-1]
        
        if len(wcss_diff_ratio) > 0:
            elbow_k = np.argmax(wcss_diff_ratio > 0.7) + 3
        else:
            elbow_k = 4
        
        # 轮廓系数最大
        if len(silhouette_scores) > 0:
            silhouette_k = np.argmax(silhouette_scores) + 2
        else:
            silhouette_k = 4
        
        # 综合选择
        optimal_k = max(3, min(elbow_k, silhouette_k, 6))
        print(f"最优K值: {optimal_k} (肘部法则: {elbow_k}, 轮廓系数: {silhouette_k})")
        
        return optimal_k
    
    def _map_clusters_to_seasons(self, df: pd.DataFrame, cluster_labels: np.ndarray) -> np.ndarray:
        """将聚类标签映射到季节名称"""
        # 计算每个聚类的平均日期
        unique_dates = df['date'].unique()
        date_to_day = {d: (d - pd.Timestamp('2023-01-01')).days for d in unique_dates}
        
        cluster_avg_days = {}
        for cluster_id in np.unique(cluster_labels):
            mask = cluster_labels == cluster_id
            cluster_dates = df.loc[mask, 'date'].unique()
            if len(cluster_dates) > 0:
                avg_day = np.mean([date_to_day[d] for d in cluster_dates])
                cluster_avg_days[cluster_id] = avg_day
        
        # 按平均日期排序
        sorted_clusters = sorted(cluster_avg_days.items(), key=lambda x: x[1])
        
        # 定义季节顺序
        season_names = ['Winter', 'Spring', 'Summer', 'Autumn']
        
        # 映射到季节
        season_map = {}
        for i, (cluster_id, avg_day) in enumerate(sorted_clusters):
            if i < len(season_names):
                season_map[cluster_id] = season_names[i]
            else:
                # 如果聚类数>4，按时间比例分配
                season_idx = int((avg_day / 365) * 4) % 4
                season_map[cluster_id] = season_names[season_idx]
        
        self.season_map = season_map
        
        # 应用映射
        season_labels = np.array([season_map[label] for label in cluster_labels])
        
        return season_labels
    
    def _get_season_by_month(self, month: int) -> str:
        """传统月份划分法"""
        if 3 <= month <= 5:
            return 'Spring'
        elif 6 <= month <= 8:
            return 'Summer'
        elif 9 <= month <= 11:
            return 'Autumn'
        else:
            return 'Winter'
    
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """预测新数据的季节"""
        if self.method == 'monthly':
            return np.array([self._get_season_by_month(m) for m in df['month']])
        
        elif self.method == 'kmeans' and self.kmeans is not None:
            # 提取特征
            season_features = self._extract_season_features(df)
            X_scaled = self.scaler.transform(season_features)
            
            # 预测聚类
            cluster_labels = self.kmeans.predict(X_scaled)
            
            # 映射到季节
            season_labels = np.array([self.season_map[label] for label in cluster_labels])
            
            return season_labels
        
        else:
            raise ValueError("模型未训练或方法不支持")