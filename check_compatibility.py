#!/usr/bin/env python3
"""
PyTorch兼容性检查脚本
"""

import torch
import sys

def check_pytorch_compatibility():
    """检查PyTorch版本和兼容性"""
    print("="*50)
    print("🔍 PyTorch兼容性检查")
    print("="*50)

    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    print(f"CUDA版本: {torch.version.cuda}")

    # 检查autocast API
    print("\n🔍 检查autocast API兼容性:")

    # 检查新的autocast API
    try:
        from torch.amp import autocast
        print("✅ 支持新的autocast API (torch.amp.autocast)")
    except ImportError:
        print("❌ 不支持新的autocast API")

    # 检查旧的autocast API
    try:
        from torch.cuda.amp import autocast
        print("✅ 支持旧的autocast API (torch.cuda.amp.autocast)")
    except ImportError:
        print("❌ 不支持旧的autocast API")

    # 测试autocast功能
    print("\n🧪 测试autocast功能:")
    try:
        if torch.cuda.is_available():
            # 测试旧的autocast API
            with torch.cuda.amp.autocast():
                x = torch.randn(10, 10).cuda()
                y = torch.randn(10, 10).cuda()
                z = torch.matmul(x, y)
            print("✅ 旧的autocast API测试通过")
    except Exception as e:
        print(f"❌ 旧的autocast API测试失败: {e}")

    # 测试新的autocast API
    try:
        if torch.cuda.is_available():
            # 测试新的autocast API
            with torch.amp.autocast('cuda'):
                x = torch.randn(10, 10).cuda()
                y = torch.randn(10, 10).cuda()
                z = torch.matmul(x, y)
            print("✅ 新的autocast API测试通过")
    except Exception as e:
        print(f"❌ 新的autocast API测试失败: {e}")

    print("\n💡 建议:")
    if torch.__version__.startswith('1.'):
        print("   - 您的PyTorch版本较低，建议升级到1.10+")
    else:
        print("   - 您的PyTorch版本较新，应该支持两种API")

    print("="*50)

if __name__ == "__main__":
    check_pytorch_compatibility()