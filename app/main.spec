# -*- mode: python ; coding: utf-8 -*-
import os
import sys
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

# Đường dẫn đến thư viện torch trong venv
import torch
TORCH_PATH = os.path.dirname(torch.__file__)
TORCH_LIB_PATH = os.path.join(TORCH_PATH, 'lib')

# Thu thập tất cả DLL từ torch/lib
torch_binaries = []
if os.path.exists(TORCH_LIB_PATH):
    for file in os.listdir(TORCH_LIB_PATH):
        if file.endswith('.dll'):
            torch_binaries.append((os.path.join(TORCH_LIB_PATH, file), 'torch/lib'))

# Thu thập dữ liệu và submodules của torch
torch_datas, torch_binaries_extra, torch_hiddenimports = collect_all('torch')
torchvision_datas, torchvision_binaries, torchvision_hiddenimports = collect_all('torchvision')

# Kết hợp binaries
all_binaries = torch_binaries + torch_binaries_extra + torchvision_binaries

# Hidden imports cần thiết
hiddenimports = [
    'torch',
    'torch.utils',
    'torch.utils.data',
    'torchvision',
    'torchvision.models',
    'torchvision.transforms',
    'PIL',
    'PIL.Image',
    'cv2',
    'numpy',
] + torch_hiddenimports + torchvision_hiddenimports

# Dữ liệu ứng dụng (model và icon)
datas = [
    ('best_convnext_weighted_new.pth', '.'),
    ('icon-main.png', '.'),
] + torch_datas + torchvision_datas

block_cipher = None

a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=all_binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'matplotlib',
        'tkinter',
        'tensorboard',
        'torch.utils.tensorboard',
        'torch.distributed',
        'torch.jit',
        'numpy.random._examples',
        'mkl',
        'intel_openmp', # Chặn triệt để gói này
        'intel-openmp', 
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='DermAI',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,  # Tắt UPX để tránh lỗi nén DLL
    console=False,  # Ẩn cửa sổ console
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon='icon-main.png',
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='DermAI',
)
