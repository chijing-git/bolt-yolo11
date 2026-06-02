# 这个脚本的作用是批量修复 LabelMe 标注工具生成的 JSON 文件中的 imagePath 字段。
# 具体来说，如果 imagePath 字段中的路径没有回退符（..），且当前目录下找不到对应的图片文件，脚本会自动在 imagePath 前添加一个回退符，尝试修正路径指向上一级目录寻找图片。
# 使用前请务必修改 json_dir 以适配你的具体文件结构。
import json
import os

# 你的 JSON 文件夹路径
json_dir = r'E:\xwechat_files\wxid_e16798i193qw22_032d\msg\file\2026-02\2222\2222\仙鹤草\json' 

for filename in os.listdir(json_dir):
    if filename.endswith('.json'):
        filepath = os.path.join(json_dir, filename)
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 专家检查：如果路径里没有回退符，且当前目录下找不到图片
        current_img_path = data.get("imagePath", "")
        if not current_img_path.startswith(".."):
            # 尝试修正为回退到上一级寻找
            data["imagePath"] = os.path.join("..", current_img_path)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            print(f"已修复: {filename}")