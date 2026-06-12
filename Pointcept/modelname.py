import torch

file_path = 'exp/s3dis/semseg-ptv3m1-0-base/model/model_best.pth'

try:
    # 强制加载到 CPU，避免显存不足或设备不匹配
    checkpoint = torch.load(file_path, map_location='cpu')
    
    # 尝试定位到真正的权重字典 (state_dict)
    state_dict = None
    if isinstance(checkpoint, dict):
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
            print("[+] 成功从 checkpoint 中提取到 'state_dict'")
        elif 'model' in checkpoint: # 有些代码库习惯用 'model' 键
            state_dict = checkpoint['model']
            print("[+] 成功从 checkpoint 中提取到 'model' 权重")
        else:
            # 假设整个字典就是权重
            state_dict = checkpoint
            print("[!] 警告：未找到明确的 state_dict 键，假设整个文件即为权重字典。")
    
    if state_dict:
        print("\n" + "="*95)
        print(f"{'网络层名称 (Layer Name)':<70} | {'参数形状 (Tensor Shape)'}")
        print("="*95)
        
        layer_count = 0
        for layer_name, weight_tensor in state_dict.items():
            if isinstance(weight_tensor, torch.Tensor):
                shape_str = str(list(weight_tensor.shape))
                print(f"{layer_name:<70} | {shape_str}")
                layer_count += 1
                
        print("="*95)
        print(f"总计发现 {layer_count} 个带有权重的网络层。")
    else:
        print("[-] 无法在文件中解析出合法的权重字典结构。")

except Exception as e:
    print(f"[-] 发生错误: {e}")