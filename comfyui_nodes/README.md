# Candy Dungeon Music Forge - ComfyUI Nodes

ComfyUI integration for **ACE-Step** music generation from the Candy Dungeon Music Forge project.

## Overview

These nodes enable you to generate AI music directly within ComfyUI using the ACE-Step text-to-music diffusion model. You can:

- Generate music from text prompts
- Apply LoRA adapters for custom styles
- Transform existing audio (audio2audio)
- Edit/retake/repaint sections of audio
- Extend audio clips

## Installation

### 1. Install ComfyUI Custom Nodes

Copy the `comfyui_nodes` folder to your ComfyUI custom nodes directory:

```bash
# From the candy-dungeon-music-forge directory
cp -r comfyui_nodes /path/to/ComfyUI/custom_nodes/candy-dungeon-music-forge
```

Or create a symbolic link:

```bash
ln -s /path/to/candy-dungeon-music-forge/comfyui_nodes /path/to/ComfyUI/custom_nodes/candy-dungeon-music-forge
```

### 2. Install Dependencies

Install the required Python packages in your ComfyUI environment:

```bash
cd /path/to/ComfyUI
pip install "ace-step[gui]"
pip install pydub audio-separator
```

### 3. Download ACE-Step Models

The nodes will automatically download the ACE-Step models on first use. You can also pre-download them:

```bash
python -c "from cdmf_pipeline_ace_step import ACEStepPipeline; p = ACEStepPipeline(); p.load_checkpoint()"
```

## Available Nodes

### ACE-Step Model Loader

Loads the ACE-Step model for music generation.

**Inputs:**
- `checkpoint_dir` (STRING): Path to checkpoint directory (leave empty for auto-download)
- `device_id` (INT): GPU device ID (default: 0)
- `dtype` (CHOICE): Model precision - "bfloat16" or "float32"
- `torch_compile` (BOOLEAN): Enable torch.compile optimization
- `cpu_offload` (BOOLEAN): Enable CPU offloading to save VRAM
- `quantized` (BOOLEAN): Use quantized model (lower VRAM usage)

**Outputs:**
- `ACE_PIPELINE`: Loaded pipeline for use in other nodes

### ACE-Step LoRA Loader

Load and apply a LoRA adapter to customize the model's output style.

**Inputs:**
- `pipeline` (ACE_PIPELINE): Pipeline from Model Loader
- `lora_path` (STRING): Path to LoRA adapter folder or file
- `lora_weight` (FLOAT): LoRA strength (0.0-2.0, default: 0.75)

**Outputs:**
- `pipeline` (ACE_PIPELINE): Pipeline with LoRA applied
- `lora_path` (STRING): Applied LoRA path
- `lora_weight` (FLOAT): Applied LoRA weight

### ACE-Step Text to Music

Generate music from a text prompt.

**Required Inputs:**
- `pipeline` (ACE_PIPELINE): Pipeline from Model Loader or LoRA Loader
- `prompt` (STRING): Text description of the music (genre, mood, instruments, etc.)
- `audio_duration` (FLOAT): Length in seconds (1-240, default: 60)
- `infer_steps` (INT): Number of diffusion steps (10-200, default: 60)
- `guidance_scale` (FLOAT): How closely to follow the prompt (1-30, default: 15)
- `seed` (INT): Random seed (0 for random)

**Optional Inputs:**
- `lyrics` (STRING): Song lyrics (leave empty for instrumental)
- `lora_path` (STRING): LoRA adapter path
- `lora_weight` (FLOAT): LoRA strength
- `scheduler_type` (CHOICE): "euler", "heun", or "pingpong"
- `cfg_type` (CHOICE): "apg", "cfg", or "cfg_star"
- `omega_scale` (FLOAT): Granularity control (1-20, default: 10)
- `guidance_interval` (FLOAT): CFG application range (0-1, default: 0.5)
- `use_erg_tag` (BOOLEAN): Enable ERG for tags
- `use_erg_lyric` (BOOLEAN): Enable ERG for lyrics
- `use_erg_diffusion` (BOOLEAN): Enable ERG for diffusion

**Outputs:**
- `audio` (AUDIO): Generated audio waveform
- `sample_rate` (INT): Audio sample rate (typically 48000)

### ACE-Step Audio to Audio

Transform existing audio using a new prompt.

**Inputs:**
- `pipeline` (ACE_PIPELINE): Pipeline from Model Loader
- `audio` (AUDIO): Input audio to transform
- `sample_rate` (INT): Input audio sample rate
- `prompt` (STRING): Target style/description
- `ref_audio_strength` (FLOAT): How much to preserve original (0-1, default: 0.5)
- `infer_steps` (INT): Diffusion steps
- `guidance_scale` (FLOAT): Guidance strength
- `seed` (INT): Random seed

**Outputs:**
- `audio` (AUDIO): Transformed audio
- `sample_rate` (INT): Output sample rate

### ACE-Step Retake/Repaint

Re-generate or edit specific sections of audio.

**Inputs:**
- `pipeline` (ACE_PIPELINE): Pipeline from Model Loader
- `audio` (AUDIO): Input audio to edit
- `sample_rate` (INT): Audio sample rate
- `prompt` (STRING): Description for the edited section
- `task` (CHOICE): "retake" (regenerate all), "repaint" (edit section), or "extend"
- `repaint_start` (FLOAT): Start time in seconds (for repaint/extend)
- `repaint_end` (FLOAT): End time in seconds (for repaint/extend)
- `retake_variance` (FLOAT): Amount of variation (0-1, default: 0.5)
- `infer_steps` (INT): Diffusion steps
- `guidance_scale` (FLOAT): Guidance strength
- `seed` (INT): Random seed

**Outputs:**
- `audio` (AUDIO): Edited audio
- `sample_rate` (INT): Output sample rate

### Save Audio

Save generated audio to a file.

**Inputs:**
- `audio` (AUDIO): Audio to save
- `sample_rate` (INT): Audio sample rate
- `filename` (STRING): Output filename (saved to output/audio/)

**Outputs:**
- None (output node)

## Example Workflows

### Basic Text-to-Music Generation

1. Add **ACE-Step Model Loader** node
2. Add **ACE-Step Text to Music** node
3. Connect Model Loader → Text to Music
4. Set your prompt (e.g., "lofi hip hop, chill beats, relaxing piano")
5. Add **Save Audio** node and connect the audio output
6. Run the workflow

### Using LoRA Adapters

1. Add **ACE-Step Model Loader** node
2. Add **ACE-Step LoRA Loader** node
3. Connect Model Loader → LoRA Loader
4. Set LoRA path to your trained adapter
5. Add **ACE-Step Text to Music** node
6. Connect LoRA Loader → Text to Music
7. Generate!

### Audio Transformation

1. Load your existing audio (use ComfyUI audio loader)
2. Add **ACE-Step Model Loader** node
3. Add **ACE-Step Audio to Audio** node
4. Connect your audio and the model to the Audio2Audio node
5. Set a new prompt to transform the style
6. Adjust `ref_audio_strength` (higher = closer to original)
7. Generate transformed audio

### Editing Sections (Repaint)

1. Load your audio
2. Add **ACE-Step Model Loader** node
3. Add **ACE-Step Retake/Repaint** node
4. Set task to "repaint"
5. Set `repaint_start` and `repaint_end` to define the section to regenerate
6. Provide a prompt for the new section
7. Generate!

## Tips

### Performance

- **VRAM Usage**: ACE-Step requires ~10-12 GB VRAM. If you run out of memory:
  - Enable `cpu_offload` in the Model Loader
  - Use `quantized=True` for lower VRAM
  - Reduce `audio_duration` or `infer_steps`

- **Speed**:
  - Enable `torch_compile=True` for faster generation (first run will be slow)
  - Use "euler" scheduler for fastest results
  - Reduce `infer_steps` (50-60 is usually sufficient)

### Quality

- **Better Results**:
  - Increase `infer_steps` (80-100 for high quality)
  - Use `guidance_scale` 12-18 for most prompts
  - Try `scheduler_type="heun"` for smoother audio
  - Enable all ERG options for better prompt adherence

- **Prompt Writing**:
  - Be specific about genre, instruments, mood, and tempo
  - Example: "upbeat synthwave, 120 bpm, retro 80s synths, driving bassline"
  - For instrumental: explicitly mention "instrumental, no vocals"
  - For vocals: provide lyrics in the lyrics field

### Lyrics

- Use structure tags: `[verse]`, `[chorus]`, `[bridge]`, `[solo]`, `[outro]`
- For instrumental tracks, leave lyrics empty or use `[inst]`
- Separate lines with newlines

## System Requirements

**Minimum:**
- NVIDIA GPU with 10-12 GB VRAM (RTX 3080 or better)
- 16 GB RAM
- 10 GB free disk space for models

**Recommended:**
- NVIDIA GPU with 16-24 GB VRAM (RTX 4090, A5000, etc.)
- 32 GB RAM
- SSD with 20+ GB free space

## Troubleshooting

### Models not downloading
- Check your internet connection
- Ensure you have enough disk space
- Try manually downloading from `https://huggingface.co/ACE-Step/ACE-Step-v1-3.5B`

### CUDA out of memory
- Enable `cpu_offload=True` in Model Loader
- Use `quantized=True`
- Reduce `audio_duration` to 30-60 seconds
- Close other GPU-intensive applications

### Poor audio quality
- Increase `infer_steps` to 80-100
- Increase `guidance_scale` to 15-20
- Try different schedulers (euler, heun, pingpong)
- Ensure your prompt is detailed and specific

### Audio sounds wrong
- Try a different seed
- Adjust `guidance_scale` (too high can cause artifacts)
- For vocals, ensure lyrics are properly formatted
- Check that ERG options are enabled

## License

This code is licensed under the Apache License 2.0 (same as the main Candy Dungeon Music Forge project).

Model weights and third-party dependencies (ACE-Step, PyTorch, etc.) are covered by their own licenses.

## Credits

- **ACE-Step**: [ACE-Step Team](https://github.com/ace-step/ACE-Step)
- **Candy Dungeon Music Forge**: Original project by David Hagar
- **ComfyUI Integration**: Created for community use

## Support

For issues and questions:
- GitHub Issues: [candy-dungeon-music-forge](https://github.com/yourusername/candy-dungeon-music-forge)
- ACE-Step Repo: [ACE-Step GitHub](https://github.com/ace-step/ACE-Step)

## Version

ComfyUI Nodes v1.0 - Compatible with ACE-Step v1 3.5B
