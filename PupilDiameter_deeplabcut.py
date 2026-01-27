# 计算瞳孔直径完整代码（Windows路径版本）
# Created by DS with KW's logic
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
import os

# ====================== 参数设置 ======================
csv_filename = "_2025-07-04_17_10_38_172_cropDLC_Resnet50_pupil_model2Jul31shuffle1_snapshot_050.csv"
folder_path = r"D:\DLC\20270704"  # 原始数据路径
confidence_threshold = 0.05   # 可信度阈值（0-1）
smooth_sigma = 2             # 高斯平滑参数
output_filename = "pupil_diameters.csv"  # 结果保存文件名

# ====================== 数据加载 ======================
full_path = os.path.join(folder_path, csv_filename)

# 读取CSV（注意三层表头）
raw_df = pd.read_csv(full_path, 
                    header=[0,1,2],  # 使用前三行作为多级列名
                    index_col=0)     # 第一列为帧号

# ==================== 数据预处理 ======================
# 1. 重命名列
new_columns = []
for col in raw_df.columns:
    # 合并三级列名（示例格式：scorer > bodyparts > coords）
    bodypart = col[1].lower()    # top/bottom/left/right
    coord = col[2].lower()       # x/y/likelihood
    new_columns.append(f"{bodypart}_{coord}")

raw_df.columns = new_columns

# 2. 筛选列
required_columns = [
    'top_x', 'top_y', 'top_likelihood',
    'bottom_x', 'bottom_y', 'bottom_likelihood',
    'left_x', 'left_y', 'left_likelihood',
    'right_x', 'right_y', 'right_likelihood'
]

processed_df = raw_df[required_columns].copy()

# 3. 数据有效性过滤
valid_mask = (
    (processed_df['top_likelihood'] >= confidence_threshold) &
    (processed_df['bottom_likelihood'] >= confidence_threshold) &
    (processed_df['left_likelihood'] >= confidence_threshold) &
    (processed_df['right_likelihood'] >= confidence_threshold)
)

filtered_df = processed_df[valid_mask]

# ================== 直径计算函数 =====================
def calculate_pupil_diameter(df):
    """计算四个方向的直径"""
    # 垂直直径（top-bottom）
    dx_vert = df['bottom_x'] - df['top_x']
    dy_vert = df['bottom_y'] - df['top_y']
    vertical = np.sqrt(dx_vert**2 + dy_vert**2)
    
    # 水平直径（left-right）
    dx_horiz = df['right_x'] - df['left_x']
    dy_horiz = df['right_y'] - df['left_y']
    horizontal = np.sqrt(dx_horiz**2 + dy_horiz**2)
    
    # 平均直径（直接平均）
    diameter_avg = (vertical + horizontal) / 2
    
    # 面积等效直径（π*(d/2)^2 = π*(a/2)*(b/2) ）
    diameter_area = np.sqrt(vertical * horizontal)
    
    return pd.DataFrame({
        'vertical_diameter': vertical,
        'horizontal_diameter': horizontal,
        'average_diameter': diameter_avg,
        'area_diameter': diameter_area
    }, index=df.index)

# 执行计算
diameter_df = calculate_pupil_diameter(filtered_df)

# ================== 数据后处理 ======================
# 1. 数据平滑
diameter_df['smooth_diameter'] = gaussian_filter1d(
    diameter_df['average_diameter'], 
    sigma=smooth_sigma
)

# 2. 生成统计指标
baseline_window = 30
baseline = diameter_df['average_diameter'].iloc[:baseline_window].mean()
diameter_df['relative_change'] = (diameter_df['smooth_diameter'] - baseline) / baseline * 100

# ================== 结果保存 ======================
output_path = os.path.join(folder_path, output_filename)
diameter_df.to_csv(output_path)
print(f"结果已保存至：{output_path}")

# ================== 可视化 ========================
plt.figure(figsize=(12, 6))
plt.plot(diameter_df.index, diameter_df['average_diameter'], 
        alpha=0.3, label='Original Diameter')
plt.plot(diameter_df.index, diameter_df['smooth_diameter'], 
        color='red', linewidth=2, label='smooth_diameter')
plt.xlabel('Frame#', fontsize=12)
plt.ylabel('Pupil iameter (pixel)', fontsize=12)
plt.title('Pupil Size', fontsize=14)
plt.legend()
plt.grid(True)
plt.tight_layout()

# 保存图像
plot_path = os.path.join(folder_path, "pupil_diameter_plot.png")
plt.savefig(plot_path, dpi=300)
print(f"可视化结果已保存至：{plot_path}")

plt.show()

# ================== 输出统计摘要 ===================
print("\n统计摘要：")
print(f"- 基线直径（前{baseline_window}帧）: {baseline:.2f} 像素")
print(f"- 最大扩张直径: {diameter_df['smooth_diameter'].max():.2f} 像素")
print(f"- 最小收缩直径: {diameter_df['smooth_diameter'].min():.2f} 像素")
print(f"- 相对变化幅度: {diameter_df['relative_change'].max():.1f}%")
