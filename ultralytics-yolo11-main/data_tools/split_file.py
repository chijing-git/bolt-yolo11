import os

# 指向你截图中那个 3.87 GB 的大包路径
source_file = r"E:\Bolt_Assembly_MLOps\bolt_training_pack.zip"
# 设定每块大小为 1GB
chunk_size = 1024 * 1024 * 1024 

print("正在开始专家级物理切块...")
with open(source_file, 'rb') as f:
    part_num = 1
    while True:
        chunk = f.read(chunk_size)
        if not chunk:
            break
        # 生成形如 bolt_training_pack.zip.part1 的分卷
        output_name = f"{source_file}.part{part_num}"
        with open(output_name, 'wb') as chunk_file:
            chunk_file.write(chunk)
        print(f"✅ 已成功生成第 {part_num} 个分卷: {os.path.basename(output_name)}")
        part_num += 1
print("解体完成！你可以去文件夹里查看它们了。")