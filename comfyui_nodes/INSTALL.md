# Installation Guide for ComfyUI Nodes

## Quick Start

### Option 1: Symbolic Link (Recommended for Development)

```bash
# Navigate to your ComfyUI custom_nodes directory
cd /path/to/ComfyUI/custom_nodes/

# Create a symbolic link to the comfyui_nodes folder
ln -s /path/to/candy-dungeon-music-forge/comfyui_nodes ./candy-dungeon-music-forge
```

### Option 2: Copy Files

```bash
# Navigate to your ComfyUI custom_nodes directory
cd /path/to/ComfyUI/custom_nodes/

# Copy the entire folder
cp -r /path/to/candy-dungeon-music-forge/comfyui_nodes ./candy-dungeon-music-forge
```

### Option 3: Git Clone (If using GitHub)

```bash
cd /path/to/ComfyUI/custom_nodes/
git clone https://github.com/yourusername/candy-dungeon-music-forge.git
```

## Install Python Dependencies

### Using pip (Recommended)

```bash
cd /path/to/ComfyUI

# Activate your ComfyUI virtual environment if you have one
# source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate     # Windows

# Install from requirements file
pip install -r custom_nodes/candy-dungeon-music-forge/requirements.txt
```

### Manual Installation

```bash
pip install "ace-step[gui]"
pip install pydub audio-separator torchaudio huggingface-hub transformers diffusers loguru tqdm
```

## Download Models

Models will be automatically downloaded on first use (~10-15 GB).

To pre-download:

```bash
python -c "from cdmf_pipeline_ace_step import ACEStepPipeline; p = ACEStepPipeline(); p.load_checkpoint()"
```

Models will be cached to:
- Linux/Mac: `~/.cache/huggingface/`
- Windows: `%USERPROFILE%\.cache\huggingface\`

## Verify Installation

1. Restart ComfyUI
2. Look for "Candy Dungeon Music Forge" in the node menu
3. Try the example workflow: `comfyui_nodes/example_workflow.json`

## Troubleshooting

### Nodes don't appear in ComfyUI

- Make sure you restarted ComfyUI after installation
- Check the ComfyUI console for error messages
- Verify the folder is in `custom_nodes/`
- Ensure all dependencies are installed

### Import errors

```bash
# Check if ace-step is installed
python -c "import acestep; print('OK')"

# Check if pipeline can be imported
python -c "from cdmf_pipeline_ace_step import ACEStepPipeline; print('OK')"
```

### CUDA/GPU issues

- Ensure you have CUDA 11.7+ or 12.x installed
- Install PyTorch with CUDA support:
  ```bash
  pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
  ```

### Model download fails

- Check your internet connection
- Ensure you have enough disk space (~15 GB)
- Try manually downloading from: https://huggingface.co/ACE-Step/ACE-Step-v1-3.5B
- Set environment variable: `export HF_HUB_CACHE=/path/to/large/drive`

## System Requirements

### Minimum
- GPU: NVIDIA with 10-12 GB VRAM (RTX 3080+)
- RAM: 16 GB
- Disk: 15 GB free space
- OS: Windows 10/11, Linux, macOS (with CUDA-compatible GPU)

### Recommended
- GPU: NVIDIA with 16-24 GB VRAM (RTX 4090, A5000+)
- RAM: 32 GB
- Disk: 30 GB free space on SSD
- OS: Ubuntu 22.04 or Windows 11

## Additional Resources

- [ComfyUI Documentation](https://github.com/comfyanonymous/ComfyUI)
- [ACE-Step GitHub](https://github.com/ace-step/ACE-Step)
- [Candy Dungeon Music Forge](../README.md)
