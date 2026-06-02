ig_img_path = os.path.join(output_img_dir, f"{save_name}.jpg")
                aug_lbl_path = os.path.join(output_lbl_dir, f"{save_name}.txt")

                cv2.imwrite(aug_img_path, aug_img_bgr)
                lbl_content = yolo_seg_to_txt(aug_polygons, aug_cls_ids, w_aug, h_aug)
                with open(aug_lbl_path, 'w') as f:
                    f.write(lbl_content)

                aug_count += 1

            except Exception as e:
                error_msg = f"处理 {base_name} 变体 aug{aug_idx} 时异常: {str(e)}"
                error_log.append(error_msg)

    print(f"\n✅ Train 集处理完成！")
    print(f"   原始样本（直接复制）: {copy_count}")
    print(f"   增强生成样本: {aug_count}")
    print(f"   train 集总样本数: {copy_count + aug_count}")

    if error_log:
        print(f"\n⚠️ 质检报告：发现 {len(error_log)} 个增强错误，已丢弃。前5条：")
        for err in error_log[:5]:
            print("  -", err)


def copy_val_set():
    """复制 val 集：不做任何增强，保持评估客观性"""
    for sub in ["images", "labels"]:
        src = os.path.join(INPUT_BASE, sub, "val")
        dst = os.path.join(OUTPUT_BASE, sub, "val")

        if not os.path.exists(src):
            print(f"⚠️ 源 val 目录不存在: {src}，跳过")
            continue

        os.makedirs(dst, exist_ok=True)

        file_count = 0
        for fname in os.listdir(src):
            src_file = os.path.join(src, fname)
            dst_file = os.path.join(dst, fname)
            if os.path.isfile(src_file):
                shutil.copy2(src_file, dst_file)
                file_count += 1

        print(f"   val/{sub}: 复制 {file_count} 个文件（无增强）")


# ================= 主流程 =================

if __name__ == "__main__":
    print("=" * 60)
    print("螺栓分割数据集离线增强 (YOLO Polygon)")
    print(f"输入路径: {INPUT_BASE}")
    print(f"输出路径: {OUTPUT_BASE}")
    print(f"增强倍数: {AUG_TIMES}x")
    print(f"仅增强 train 集，val 集原封不动")
    print("=" * 60)

    print("\n📦 Step 1/3: 清理输出目录...")
    if os.path.exists(OUTPUT_BASE):
        shutil.rmtree(OUTPUT_BASE)
    os.makedirs(OUTPUT_BASE, exist_ok=True)

    print("\n🚀 Step 2/3: 增强 train 集...")
    process_train_set()

    print("\n📋 Step 3/3: 复制 val 集（无增强）...")
    copy_val_set()

    print("\n" + "=" * 60)
    print("✨ 全部完成！新数据集位于:")
    print(f"   {OUTPUT_BASE}")
    print()
    print("下一步：更新 YAML 中的 path 字段为以上路径，即可开始训练。")
    print("=" * 60)