detections = [["bolt", 0.95], ["nut", 0.88], ["screw", 0.92]]
num_detections = len(detections)
print(f"总共检测到 {num_detections} 个目标。")
for  name,score in detections:
    if score > 0.9:
        print(f"检测到 {name}，置信度: {score:.2f}")