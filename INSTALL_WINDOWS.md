# CUDA and NVIDIA Driver Installation Guide for Windows

This guide provides step-by-step instructions for installing NVIDIA GPU drivers and CUDA Toolkit on Windows.

## Prerequisites

- Windows 10 or Windows 11 (64-bit)
- NVIDIA GPU (Check compatibility: https://developer.nvidia.com/cuda-gpus)
- Administrator access

## Installation Steps

### Step 1: Check Your GPU

Open PowerShell and run:
```powershell
wmic path win32_VideoController get name
```

Or use Device Manager:
```powershell
devmgmt.msc
```
Navigate to "Display adapters" to verify you have an NVIDIA GPU.

### Step 2: Uninstall Old NVIDIA Drivers (Optional but Recommended)

If you have existing NVIDIA software, clean installation is recommended:

```powershell
# Open Programs and Features
appwiz.cpl
```

Uninstall all NVIDIA-related programs, then restart your computer.

Alternatively, use DDU (Display Driver Uninstaller) for a complete clean:
- Download DDU from: https://www.guru3d.com/files-details/display-driver-uninstaller-download.html
- Boot into Safe Mode
- Run DDU and select "Clean and Restart"

### Step 3: Install NVIDIA GPU Drivers

#### Option A: Automatic Installation (Recommended)
```powershell
# Download and install NVIDIA GeForce Experience
# Visit: https://www.nvidia.com/en-us/geforce/geforce-experience/

# Or download drivers directly from:
# https://www.nvidia.com/Download/index.aspx
```

#### Option B: Using PowerShell (Download and Install)
```powershell
# Create download directory
New-Item -ItemType Directory -Force -Path "$env:USERPROFILE\Downloads\NVIDIA"

# Visit NVIDIA driver download page and download the appropriate driver
# https://www.nvidia.com/Download/index.aspx

# After downloading, install the driver
Start-Process -FilePath "$env:USERPROFILE\Downloads\NVIDIA\<driver-file>.exe" -ArgumentList "/s", "/noreboot" -Wait
```

### Step 4: Install CUDA Toolkit

#### Option A: Download and Install CUDA Toolkit 12.x (Latest)
```powershell
# Visit CUDA Toolkit download page:
# https://developer.nvidia.com/cuda-downloads

# Select:
# - Operating System: Windows
# - Architecture: x86_64
# - Version: 10 or 11
# - Installer Type: exe (local) - Recommended

# Download the installer (example for CUDA 12.6)
# File size: ~3.5 GB
```

#### Option B: Install CUDA 11.8 (Compatible with most deep learning frameworks)
```powershell
# Download CUDA 11.8:
# https://developer.nvidia.com/cuda-11-8-0-download-archive

# Run the installer with silent mode (optional):
# cuda_11.8.0_522.06_windows.exe -s
```

After download, run the installer:
```powershell
# Navigate to download folder
cd $env:USERPROFILE\Downloads

# Run installer (replace with your downloaded version)
.\cuda_12.6.0_560.76_windows.exe
```

**Installation Options:**
- Express Installation (Recommended): Installs all components
- Custom Installation: Choose specific components

### Step 5: Set Environment Variables

CUDA installer usually sets these automatically, but verify:

```powershell
# Check CUDA environment variables
echo $env:CUDA_PATH
echo $env:CUDA_PATH_V12_6  # or your version

# If not set, add them manually:
[System.Environment]::SetEnvironmentVariable("CUDA_PATH", "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6", "Machine")
[System.Environment]::SetEnvironmentVariable("CUDA_HOME", "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6", "Machine")

# Add CUDA bin to PATH
$currentPath = [System.Environment]::GetEnvironmentVariable("Path", "Machine")
$cudaBinPath = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin"
$cudaLibPath = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\libnvvp"

if ($currentPath -notlike "*$cudaBinPath*") {
    [System.Environment]::SetEnvironmentVariable("Path", "$currentPath;$cudaBinPath;$cudaLibPath", "Machine")
}

# Refresh environment variables in current session
$env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine")
```

### Step 6: Install cuDNN (Optional - Required for Deep Learning)

cuDNN accelerates deep learning frameworks like PyTorch and TensorFlow.

```powershell
# 1. Register for NVIDIA Developer Program (free):
#    https://developer.nvidia.com/cudnn

# 2. Download cuDNN (matching your CUDA version)
#    Example: cuDNN 8.9.7 for CUDA 12.x
#    https://developer.nvidia.com/rdp/cudnn-download

# 3. Extract the downloaded zip file

# 4. Copy files to CUDA installation directory:
# Copy-Item -Path "cudnn-windows-x86_64-8.9.7.29_cuda12-archive\bin\*" -Destination "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin\" -Force
# Copy-Item -Path "cudnn-windows-x86_64-8.9.7.29_cuda12-archive\include\*" -Destination "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\include\" -Force
# Copy-Item -Path "cudnn-windows-x86_64-8.9.7.29_cuda12-archive\lib\*" -Destination "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\lib\x64\" -Force
```

### Step 7: Verify Installation

```powershell
# Check NVIDIA driver
nvidia-smi

# Check CUDA version
nvcc --version

# Check CUDA compiler
cd "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\extras\demo_suite"
.\deviceQuery.exe
.\bandwidthTest.exe
```

### Step 8: Install PyTorch with CUDA Support (Optional)

```powershell
# For CUDA 12.x
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# For CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Verify PyTorch CUDA installation
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}'); print(f'Device name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"
```

### Step 9: Install TensorFlow with CUDA Support (Optional)

```powershell
# TensorFlow 2.10+ has CUDA bundled
pip install tensorflow

# Verify TensorFlow GPU support
python -c "import tensorflow as tf; print('Num GPUs Available:', len(tf.config.list_physical_devices('GPU')))"
```

## Troubleshooting

### Issue: "nvidia-smi" not recognized
```powershell
# Add to PATH manually
$env:Path += ";C:\Program Files\NVIDIA Corporation\NVSMI"
```

### Issue: "nvcc" not recognized
```powershell
# Add CUDA bin to PATH
$env:Path += ";C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin"
```

### Issue: CUDA out of memory
```powershell
# Check GPU memory usage
nvidia-smi

# Monitor GPU in real-time (updates every 1 second)
nvidia-smi -l 1
```

### Issue: Version mismatch
Make sure your PyTorch/TensorFlow CUDA version matches your installed CUDA Toolkit version.

## Quick Reference Commands

```powershell
# Check driver version
nvidia-smi

# Check CUDA version
nvcc --version

# Check GPU details
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

# Monitor GPU usage
nvidia-smi dmon

# Check CUDA device properties
nvidia-smi -q
```

## Recommended Versions for Deep Learning (as of 2024)

- **NVIDIA Driver**: Latest Game Ready or Studio Driver
- **CUDA Toolkit**: 11.8 or 12.1 (best compatibility with PyTorch/TensorFlow)
- **cuDNN**: 8.9.x (matching CUDA version)
- **PyTorch**: Latest stable with CUDA 11.8 or 12.1
- **TensorFlow**: 2.15+ (includes CUDA dependencies)

## Additional Resources

- NVIDIA Driver Downloads: https://www.nvidia.com/Download/index.aspx
- CUDA Toolkit Archive: https://developer.nvidia.com/cuda-toolkit-archive
- cuDNN Archive: https://developer.nvidia.com/rdp/cudnn-archive
- PyTorch Installation: https://pytorch.org/get-started/locally/
- TensorFlow Installation: https://www.tensorflow.org/install/gpu
