#!/bin/bash


ROOT_DIR="/root/autodl-tmp/Pointnet_Pointnet2_pytorch"
DATA_DIR="$ROOT_DIR/data/stanford_indoor3d"
SCRIPT_PATH="$ROOT_DIR/data_utils/collect_indoor3d_data.py"

mkdir -p "$DATA_DIR"

while true; do
    echo "------------------------------------------"
    echo "正在启动 Python 转换脚本..."
    
    python "$SCRIPT_PATH"

    # 统计已完成的文件数
    count=$(ls "$DATA_DIR" | wc -l)

    echo "当前进度: 已完成 $count / 271"
    echo "------------------------------------------"

    if [ $count -ge 271 ]; then
        echo "全部 271 个文件已转换完成！"
        break
    fi

    echo "本轮结束，清理内存并重启进程 (3秒后)..."
    sleep 3
done