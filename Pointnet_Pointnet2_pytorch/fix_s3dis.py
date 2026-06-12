import os
import sys
import glob
import shutil

# 引入项目自带的 S3DIS 处理工具
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, 'data_utils'))
import indoor3d_util

# 根据你之前的日志自动修正路径
# 原始 txt 路径: data/s3dis/Stanford3dDataset_v1.2_Aligned_Version/Area_6/...
RAW_DATA_PATH = os.path.join(BASE_DIR, 'data', 's3dis', 'Stanford3dDataset_v1.2_Aligned_Version')
# 目标 npy 路径: data/stanford_indoor3d/
SAVE_PATH = os.path.join(BASE_DIR, 'data', 'stanford_indoor3d')

def fix_area6_complete():
    print("🚀 开始全量重构 Area 6 数据集...")
    
    area_target = "Area_6"
    area_path = os.path.join(RAW_DATA_PATH, area_target)
    
    if not os.path.exists(area_path):
        print(f"❌ 找不到原始 Area_6 目录: {area_path}")
        return

    # 获取 Area_6 下所有的房间文件夹
    rooms = [d for d in os.listdir(area_path) if os.path.isdir(os.path.join(area_path, d))]
    rooms.sort()
    
    print(f"📁 检索到 {len(rooms)} 个房间，准备重新处理...")

    success_count = 0
    for room_folder in rooms:
        target_room_name = f"{area_target}_{room_folder}"
        out_filename = os.path.join(SAVE_PATH, target_room_name + '.npy')
        room_full_path = os.path.join(area_path, room_folder)
        
        # 1. 如果已存在（无论是否损坏），先删除旧文件，确保重写
        if os.path.exists(out_filename):
            os.remove(out_filename)
            
        print(f"🛠️  正在处理: {target_room_name}...", end="\r")
        
        try:
            # 2. 调用内核函数进行解析
            indoor3d_util.collect_point_label(room_full_path, out_filename, 'numpy')
            success_count += 1
        except Exception as e:
            print(f"\n❌ 处理 {target_room_name} 时出错: {e}")

    print(f"\n✨ Area 6 重构完成！")
    print(f"📊 成功生成: {success_count}/{len(rooms)} 个文件。")
    print(f"📍 存储路径: {SAVE_PATH}")

if __name__ == '__main__':
    fix_area6_complete()