# 这个脚本的作用是将 XAnyLabeling 标注工具生成的 JSON 文件批量转换为 YOLO 格式的 TXT 文件。
# 【专家修正版】修复了多类别字符串匹配失败的问题，彻底解决了四点多边形导致高度为0的致命BUG。
import json
import os
import glob

def convert_xanylabeling_to_yolo(json_dir, output_dir):
    """
    专家级优化版本：支持多类别映射，彻底解决多边形/四点矩形坐标提取的致命错误，增加边界安全保护。
    """
    # ======================== 核心配置（专家修正）========================
    # ❌ 原错误：TARGET_CLASS = "socket_bolt hex_bolt" 无法精确匹配
    # ✅ 修正为字典映射：同时支持你的两个类别，并分别赋予正确的 ID
    CLASS_MAP = {
        "hex_bolt": 0,
        "socket_bolt": 1,
        "flange_bolt": 2,
        "crosshead_bolt": 3
    }
    # 💡 提示：如果你执意要把这俩当作同一个类别训练（即合并为单类别），改成 {"hex_bolt": 0, "socket_bolt": 0} 即可。
    # =========================================================================

    # 创建输出文件夹
    os.makedirs(output_dir, exist_ok=True)
    
    # 查找所有JSON文件
    json_files = glob.glob(os.path.join(json_dir, "*.json"))
    if not json_files:
        print(f"❌ 错误：{json_dir} 路径下未找到任何JSON文件！")
        return

    converted_count = 0
    for json_path in json_files:
        try:
            # 读取JSON文件
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 提取图片宽高
            img_w = data.get('imageWidth', data.get('width', 0))
            img_h = data.get('imageHeight', data.get('height', 0))
            if img_w == 0 or img_h == 0:
                print(f"⚠️ {json_path} 缺少图片宽高，跳过")
                continue
            
            # 提取标注
            annotations = data.get('shapes', data.get('objects', []))
            if not annotations:
                continue
            
            # 💡 修正：先用列表暂存有效行，确认有数据后再写文件，拒绝生成垃圾空文件
            valid_lines = []
            txt_path = os.path.join(output_dir, os.path.basename(json_path).replace('.json', '.txt'))
            
            for anno in annotations:
                label = anno.get('label', '').strip()
                
                # 精确匹配字典中的标签
                if label not in CLASS_MAP:
                    continue
                
                class_id = CLASS_MAP[label]
                points = anno.get('points', [])
                if len(points) < 2:
                    continue
                
                # ======================== 核心修复：降维打击坐标提取 ========================
                # 无论它是 2 点、4 点还是 N 点多边形，提取所有 X 和 Y，取最大最小值，得到绝对安全的正规外接矩形
                if isinstance(points[0], list):
                    x_coords = [float(p[0]) for p in points]
                    y_coords = [float(p[1]) for p in points]
                else:
                    x_coords = [float(p) for p in points[0::2]]
                    y_coords = [float(p) for p in points[1::2]]
                
                xmin, xmax = min(x_coords), max(x_coords)
                ymin, ymax = min(y_coords), max(y_coords)
                
                # YOLO格式：中心x 中心y 宽 高（归一化）
                x_center = ((xmin + xmax) / 2.0) / img_w
                y_center = ((ymin + ymax) / 2.0) / img_h
                w = (xmax - xmin) / img_w
                h = (ymax - ymin) / img_h
                
                # ======================== 边界安全锁 ========================
                # 强制裁剪 (Clip) 限制在 0.0~1.0 之间，防止人工标注越过图片边缘导致 YOLO 训练时报坐标越界错
                x_center = max(0.0, min(1.0, x_center))
                y_center = max(0.0, min(1.0, y_center))
                w = max(0.0, min(1.0, w))
                h = max(0.0, min(1.0, h))
                
                # 写入行（保留6位小数）
                valid_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}")
            
            # 只有提取到有效目标时，才创建文件并写入
            if valid_lines:
                with open(txt_path, 'w', encoding='utf-8') as f:
                    f.write('\n'.join(valid_lines))
                converted_count += 1
                
        except Exception as e:
            print(f"⚠️ 处理 {json_path} 失败：{str(e)}")
            continue
    
    # 转换完成提示
    print(f"\n✅ 转换完成！总计扫描 {len(json_files)} 个文件，成功生成 {converted_count} 个有效 TXT 文件")
    print(f"📁 结果保存在：{output_dir}")

# ======================== 仅需修改这两个路径 ========================
if __name__ == "__main__":
    # 1. 你的XAnyLabeling JSON标注文件所在路径
    INPUT_JSON_DIR = r"E:\Bolt_Assembly_MLOps\data\boundingbox\data_images_orin\images"   
    
    # 2. 转换后的YOLO TXT保存路径
    OUTPUT_TXT_DIR = r"E:\Bolt_Assembly_MLOps\data\boundingbox\data_images_orin\labels_4classes"
    
    # 执行转换
    convert_xanylabeling_to_yolo(INPUT_JSON_DIR, OUTPUT_TXT_DIR)