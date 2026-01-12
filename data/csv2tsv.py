import pandas as pd

# 配置路径（确保文件名和实际一致）
CSV_PATH = "/home/ubuntuzjh/gym-test/data/massspecgym_农药化合物筛选结果.csv"
TSV_PATH = "/home/ubuntuzjh/gym-test/data/massspecgym_农药化合物筛选结果.tsv"

# 关键：读取CSV时，只把列分隔符识别为逗号，列内逗号保留
try:
    # 优先用utf-8-sig（兼容中文+无BOM）
    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
except UnicodeDecodeError:
    # 若报错，换gbk（中文Windows生成的CSV常用）
    df = pd.read_csv(CSV_PATH, encoding="gbk")

# 保存为TSV：列分隔符改为制表符，列内逗号完全保留
df.to_csv(
    TSV_PATH,
    sep="\t",        # 列之间用制表符分隔
    index=False,     # 不保存行索引
    encoding="utf-8" # 保证中文正常
)

# 验证：打印mzs列前2行，确认列内逗号还在
print("转换后mzs列示例（列内逗号保留）：")
print(df["mzs"].head(2).tolist())
print(f"\n✅ 转换完成！TSV文件路径：{TSV_PATH}")
print(f"📊 数据行数：{len(df)}，列数：{len(df.columns)}")