# 这个脚本的作用是批量修改 LabelMe 标注工具生成的 JSON 文件中的标签名称。
# 你可以在 REPLACE_MAP 字典里定义你想替换的标签对（旧标签 → 新标签），脚本会自动扫描指定文件夹下的所有 JSON 文件，找到匹配的标签并替换成新的标签。
# 这个脚本还会尝试修改标注框的 description 字段中的 text 字段，确保标签名称在所有相关位置都得到统一修改。
# 使用前请务必修改 FOLDER_PATH 和 REPLACE_MAP 以适配你的具体需求。
import os
import json

# ================= 专家级配置区 =================

# 1. 请把这里的路径替换为你存放图片和 JSON 文件的真实文件夹路径
# 注意：路径前面的 'r' 必须保留，防止 Windows 路径斜杠报错
FOLDER_PATH = r"E:\xwechat_files\wxid_e16798i193qw22_032d\msg\file\2026-02\2222\2222\紫花地丁\json"

# 2. 核心映射字典：左边是旧的英文提示词，右边是你想替换成的中文标签
# 我已经预置了几个，你可以根据需要随意增加或删除
REPLACE_MAP = {
    "zihua-diting": "zihuadiding",  # 紫花地丁

    # "small purple flower": "金钱草",
    # "green seed pod": "金钱草",
    # "single round orange berry": "沙棘",
    # "long purple flower spike": "益母草",
    # "purple flower": "番红花",
    # "crocus": "番红花",
    # "small red berry": "枸杞"
}

# ================================================

def clean_labelme_jsons():
    if not os.path.exists(FOLDER_PATH):
        print(f"[错误] 找不到文件夹: {FOLDER_PATH}，请核查路径！")
        return

    print(f"[*] 专家级扫描开始，目标目录: {FOLDER_PATH}")
    
    # 统计修改情况
    files_processed = 0
    labels_changed = 0

    # 遍历文件夹下所有的文件
    for filename in os.listdir(FOLDER_PATH):
        if not filename.endswith(".json"):
            continue
            
        filepath = os.path.join(FOLDER_PATH, filename)
        
        # 以安全模式读取 JSON 文件
        with open(filepath, 'r', encoding='utf-8') as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                print(f"[警告] 文件格式损坏，跳过: {filename}")
                continue

        # 标记当前文件是否发生了实质性修改
        is_modified = False

        # 如果文件里没有 shapes 字段，说明还没标过，直接跳过
        if "shapes" not in data:
            continue

        # 开始解剖：遍历每一个标注框
        for shape in data["shapes"]:
            old_label = shape.get("label", "")
            
            # 如果这个框的 label 在我们的替换字典里
            if old_label in REPLACE_MAP:
                new_label = REPLACE_MAP[old_label]
                
                # 1. 修改外壳 label
                shape["label"] = new_label
                
                # 2. 深度挖掘并修改 description 里的 text 字段
                description_str = shape.get("description", "")
                if description_str:
                    try:
                        # 解析里面嵌套的 JSON
                        desc_data = json.loads(description_str)
                        if desc_data.get("text") == old_label:
                            desc_data["text"] = new_label
                            # 修改完再压包转回字符串格式
                            shape["description"] = json.dumps(desc_data, ensure_ascii=False)
                    except json.JSONDecodeError:
                        # 兼容处理：如果 description 不是标准 JSON，则跳过深层修改
                        pass

                is_modified = True
                labels_changed += 1

        # 如果这个文件被修改过，就将清洗后的数据重新写入覆盖
        if is_modified:
            with open(filepath, 'w', encoding='utf-8') as f:
                # indent=2 保证写入的 JSON 依然拥有漂亮的缩进格式
                json.dump(data, f, indent=2, ensure_ascii=False)
            files_processed += 1
            print(f"[成功] 已清洗并保存: {filename}")

    print(f"\n[*] 扫描完毕！共处理了 {files_processed} 个 JSON 文件，成功修正了 {labels_changed} 个错误标签。")

if __name__ == "__main__":
    clean_labelme_jsons()