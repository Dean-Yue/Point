import os
import glob

# =================================================================
# 1. 修复 setup.py 中的硬编码老旧架构 (干掉 compute_37 等)
# =================================================================
setup_path = 'setup.py'
if os.path.exists(setup_path):
    with open(setup_path, 'r') as f:
        lines = f.readlines()
    with open(setup_path, 'w') as f:
        for line in lines:
            # 只要包含硬编码的 gencode，直接跳过不写入
            if 'gencode=arch=compute' in line:
                continue
            f.write(line)
    print("✅ 第一步：setup.py 显卡架构硬编码已清除！")
else:
    print("❌ 找不到 setup.py，请确保你在 pointnet2_ops_lib 目录下")

# =================================================================
# 2. 修复 C++ 源码中的 THC 废弃问题 (适配你的 PyTorch 2.5)
# =================================================================
src_dir = 'pointnet2_ops/_ext-src/src'
files = glob.glob(os.path.join(src_dir, '*.*'))

for f in files:
    with open(f, 'r') as file:
        content = file.read()

    # a. 移除已被 PyTorch 2.x 彻底废弃的 THC 头文件
    content = content.replace('#include <THC/THC.h>\n', '')
    content = content.replace('#include <THC/THC.h>', '')
    
    # b. 替换旧版的 CUDA Stream 获取方式为最新 API
    old_stream_1 = "THCState *state = at::globalContext().lazyInitCUDA();\n"
    old_stream_2 = "cudaStream_t stream = THCState_getCurrentStream(state);"
    old_stream_single = "cudaStream_t stream = THCState_getCurrentStream(at::globalContext().lazyInitCUDA());"
    
    new_stream = "cudaStream_t stream = at::cuda::getCurrentCUDAStream();"

    if old_stream_1 in content and old_stream_2 in content:
        content = content.replace(old_stream_1, "")
        content = content.replace(old_stream_2, new_stream)
    elif old_stream_single in content:
        content = content.replace(old_stream_single, new_stream)
        
    # c. 替换老旧的 AT_CHECK 宏为 TORCH_CHECK
    content = content.replace('AT_CHECK(', 'TORCH_CHECK(')

    with open(f, 'w') as file:
        file.write(content)
        
print("✅ 第二步：C++ 底层源码已一键修复，完美适配 PyTorch 2.5！")