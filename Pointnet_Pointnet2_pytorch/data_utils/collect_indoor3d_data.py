import os
import sys

# 基础路径配置
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
sys.path.append(BASE_DIR)

from indoor3d_util import DATA_PATH, collect_point_label

# --- 配置区 ---
MAX_COUNT = 20  # 核心修改：每次运行最多只处理 20 个新房间，防止内存堆积
# --------------

anno_paths = [line.rstrip() for line in open(os.path.join(BASE_DIR, 'meta/anno_paths.txt'))]
anno_paths = [os.path.join(DATA_PATH, p) for p in anno_paths]

output_folder = os.path.join(ROOT_DIR, 'data/stanford_indoor3d')
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

processed_this_round = 0

for anno_path in anno_paths:
    # 达到本轮上限，主动退出
    if processed_this_round >= MAX_COUNT:
        print(f"\n[OK] 本轮已完成 {MAX_COUNT} 个房间，正在主动退出以释放内存...")
        sys.exit(0)

    try:
        elements = anno_path.split('/')
        out_filename = elements[-3]+'_'+elements[-2]+'.npy'
        save_path = os.path.join(output_folder, out_filename)

        # 断点续传：跳过已存在的文件
        if os.path.exists(save_path):
            continue

        print(f"正在转换 ({processed_this_round+1}/{MAX_COUNT}): {out_filename}")
        collect_point_label(anno_path, save_path, 'numpy')
        processed_this_round += 1

    except Exception as e:
        print(f"跳过错误房间 {anno_path}: {e}")

print("\n[FINISH] 所有符合条件的房间已处理完毕！")