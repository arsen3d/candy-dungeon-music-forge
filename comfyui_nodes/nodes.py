"""
ComfyUI Nodes for Candy Dungeon Music Forge (ACE-Step Text-to-Music)

These nodes enable music generation using ACE-Step directly within ComfyUI.
"""

import os
import sys
from pathlib import Path
import torch
import numpy as np
import torchaudio

# Add parent directory to path to import CDMF modules
SCRIPT_DIR = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(SCRIPT_DIR))

from cdmf_pipeline_ace_step import ACEStepPipeline


class ACEStepModelLoader:
    """Load ACE-Step model for music generation."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "checkpoint_dir": ("STRING", {
                    "default": "",
                    "multiline": False
                }),
                "device_id": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 7
                }),
                "dtype": (["bfloat16", "float32"], {"default": "bfloat16"}),
                "torch_compile": ("BOOLEAN", {"default": False}),
                "cpu_offload": ("BOOLEAN", {"default": False}),
                "quantized": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("ACE_PIPELINE",)
    FUNCTION = "load_model"
    CATEGORY = "Candy Dungeon Music Forge"

    def load_model(self, checkpoint_dir, device_id, dtype, torch_compile, cpu_offload, quantized):
        """Load the ACE-Step pipeline."""
        checkpoint_dir = checkpoint_dir.strip() or None

        pipeline = ACEStepPipeline(
            checkpoint_dir=checkpoint_dir,
            device_id=device_id,
            dtype=dtype,
            torch_compile=torch_compile,
            cpu_offload=cpu_offload,
            quantized=quantized,
        )

        # Load checkpoint
        if quantized:
            pipeline.load_quantized_checkpoint(checkpoint_dir)
        else:
            pipeline.load_checkpoint(checkpoint_dir)

        return (pipeline,)


class ACEStepLoRALoader:
    """Load and apply LoRA adapter to ACE-Step model."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": ("ACE_PIPELINE",),
                "lora_path": ("STRING", {
                    "default": "",
                    "multiline": False
                }),
                "lora_weight": ("FLOAT", {
                    "default": 0.75,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.05
                }),
            }
        }

    RETURN_TYPES = ("ACE_PIPELINE", "STRING", "FLOAT")
    RETURN_NAMES = ("pipeline", "lora_path", "lora_weight")
    FUNCTION = "load_lora"
    CATEGORY = "Candy Dungeon Music Forge"

    def load_lora(self, pipeline, lora_path, lora_weight):
        """Load LoRA adapter into the pipeline."""
        lora_path = lora_path.strip()

        if lora_path and lora_path != "none":
            pipeline.load_lora(lora_path, lora_weight)

        return (pipeline, lora_path, lora_weight)


class ACEStepTextToMusic:
    """Generate music from text prompt using ACE-Step."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": ("ACE_PIPELINE",),
                "prompt": ("STRING", {
                    "default": "lofi hip hop, chill beats, relaxing",
                    "multiline": True
                }),
                "audio_duration": ("FLOAT", {
                    "default": 60.0,
                    "min": 1.0,
                    "max": 240.0,
                    "step": 1.0
                }),
                "infer_steps": ("INT", {
                    "default": 60,
                    "min": 10,
                    "max": 200,
                    "step": 1
                }),
                "guidance_scale": ("FLOAT", {
                    "default": 15.0,
                    "min": 1.0,
                    "max": 30.0,
                    "step": 0.5
                }),
                "seed": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 2**31 - 1
                }),
            },
            "optional": {
                "lyrics": ("STRING", {
                    "default": "",
                    "multiline": True
                }),
                "lora_path": ("STRING", {"default": ""}),
                "lora_weight": ("FLOAT", {"default": 0.75}),
                "scheduler_type": (["euler", "heun", "pingpong"], {"default": "euler"}),
                "cfg_type": (["apg", "cfg", "cfg_star"], {"default": "apg"}),
                "omega_scale": ("FLOAT", {
                    "default": 10.0,
                    "min": 1.0,
                    "max": 20.0,
                    "step": 0.5
                }),
                "guidance_interval": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05
                }),
                "use_erg_tag": ("BOOLEAN", {"default": True}),
                "use_erg_lyric": ("BOOLEAN", {"default": True}),
                "use_erg_diffusion": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("AUDIO", "INT")
    RETURN_NAMES = ("audio", "sample_rate")
    FUNCTION = "generate"
    CATEGORY = "Candy Dungeon Music Forge"

    def generate(self, pipeline, prompt, audio_duration, infer_steps, guidance_scale, seed,
                 lyrics="", lora_path="", lora_weight=0.75, scheduler_type="euler",
                 cfg_type="apg", omega_scale=10.0, guidance_interval=0.5,
                 use_erg_tag=True, use_erg_lyric=True, use_erg_diffusion=True):
        """Generate music from text prompt."""

        # Generate to temporary path
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            save_path = tmp.name

        try:
            # Call the pipeline
            output_paths = pipeline(
                format="wav",
                audio_duration=audio_duration,
                prompt=prompt,
                lyrics=lyrics,
                infer_step=infer_steps,
                guidance_scale=guidance_scale,
                scheduler_type=scheduler_type,
                cfg_type=cfg_type,
                omega_scale=omega_scale,
                manual_seeds=seed if seed > 0 else None,
                guidance_interval=guidance_interval,
                use_erg_tag=use_erg_tag,
                use_erg_lyric=use_erg_lyric,
                use_erg_diffusion=use_erg_diffusion,
                lora_name_or_path=lora_path if lora_path else "none",
                lora_weight=lora_weight,
                save_path=save_path,
                batch_size=1,
            )

            # Load the generated audio
            if output_paths and len(output_paths) > 0:
                audio_path = output_paths[0]
                if isinstance(audio_path, str):
                    waveform, sample_rate = torchaudio.load(audio_path)

                    # Clean up temp file
                    try:
                        os.unlink(audio_path)
                    except:
                        pass

                    return (waveform, sample_rate)

            raise RuntimeError("Failed to generate audio")

        finally:
            # Clean up temp file if it still exists
            try:
                if os.path.exists(save_path):
                    os.unlink(save_path)
            except:
                pass


class ACEStepAudio2Audio:
    """Transform existing audio using ACE-Step."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": ("ACE_PIPELINE",),
                "audio": ("AUDIO",),
                "sample_rate": ("INT", {"default": 48000}),
                "prompt": ("STRING", {
                    "default": "",
                    "multiline": True
                }),
                "ref_audio_strength": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05
                }),
                "infer_steps": ("INT", {
                    "default": 60,
                    "min": 10,
                    "max": 200,
                    "step": 1
                }),
                "guidance_scale": ("FLOAT", {
                    "default": 15.0,
                    "min": 1.0,
                    "max": 30.0,
                    "step": 0.5
                }),
                "seed": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 2**31 - 1
                }),
            },
            "optional": {
                "lyrics": ("STRING", {"default": ""}),
                "scheduler_type": (["euler", "heun", "pingpong"], {"default": "euler"}),
                "cfg_type": (["apg", "cfg", "cfg_star"], {"default": "apg"}),
            }
        }

    RETURN_TYPES = ("AUDIO", "INT")
    RETURN_NAMES = ("audio", "sample_rate")
    FUNCTION = "transform"
    CATEGORY = "Candy Dungeon Music Forge"

    def transform(self, pipeline, audio, sample_rate, prompt, ref_audio_strength,
                  infer_steps, guidance_scale, seed, lyrics="",
                  scheduler_type="euler", cfg_type="apg"):
        """Transform audio using audio2audio mode."""

        import tempfile

        # Save input audio to temporary file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_in:
            input_path = tmp_in.name

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_out:
            output_path = tmp_out.name

        try:
            # Save input audio
            torchaudio.save(input_path, audio, sample_rate)

            # Call pipeline in audio2audio mode
            output_paths = pipeline(
                format="wav",
                audio_duration=0.0,  # Will be inferred from input
                prompt=prompt,
                lyrics=lyrics,
                infer_step=infer_steps,
                guidance_scale=guidance_scale,
                scheduler_type=scheduler_type,
                cfg_type=cfg_type,
                manual_seeds=seed if seed > 0 else None,
                audio2audio_enable=True,
                ref_audio_strength=ref_audio_strength,
                ref_audio_input=input_path,
                save_path=output_path,
                batch_size=1,
            )

            # Load the generated audio
            if output_paths and len(output_paths) > 0:
                audio_path = output_paths[0]
                if isinstance(audio_path, str):
                    waveform, out_sample_rate = torchaudio.load(audio_path)

                    # Clean up temp files
                    try:
                        os.unlink(input_path)
                        os.unlink(audio_path)
                    except:
                        pass

                    return (waveform, out_sample_rate)

            raise RuntimeError("Failed to transform audio")

        finally:
            # Clean up temp files
            for path in [input_path, output_path]:
                try:
                    if os.path.exists(path):
                        os.unlink(path)
                except:
                    pass


class ACEStepRetakeRepaint:
    """Retake/repaint sections of audio."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": ("ACE_PIPELINE",),
                "audio": ("AUDIO",),
                "sample_rate": ("INT", {"default": 48000}),
                "prompt": ("STRING", {
                    "default": "",
                    "multiline": True
                }),
                "task": (["retake", "repaint", "extend"], {"default": "retake"}),
                "repaint_start": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 240.0,
                    "step": 0.1
                }),
                "repaint_end": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 240.0,
                    "step": 0.1
                }),
                "retake_variance": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05
                }),
                "infer_steps": ("INT", {
                    "default": 60,
                    "min": 10,
                    "max": 200
                }),
                "guidance_scale": ("FLOAT", {
                    "default": 15.0,
                    "min": 1.0,
                    "max": 30.0
                }),
                "seed": ("INT", {"default": 0}),
            },
            "optional": {
                "lyrics": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("AUDIO", "INT")
    RETURN_NAMES = ("audio", "sample_rate")
    FUNCTION = "edit"
    CATEGORY = "Candy Dungeon Music Forge"

    def edit(self, pipeline, audio, sample_rate, prompt, task, repaint_start,
             repaint_end, retake_variance, infer_steps, guidance_scale, seed,
             lyrics=""):
        """Edit audio using retake/repaint/extend."""

        import tempfile

        # Save input audio to temporary file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_in:
            input_path = tmp_in.name

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_out:
            output_path = tmp_out.name

        try:
            # Save input audio
            torchaudio.save(input_path, audio, sample_rate)

            # Calculate duration from audio
            duration = audio.shape[-1] / sample_rate

            # Call pipeline
            output_paths = pipeline(
                format="wav",
                audio_duration=duration,
                prompt=prompt,
                lyrics=lyrics,
                infer_step=infer_steps,
                guidance_scale=guidance_scale,
                manual_seeds=seed if seed > 0 else None,
                task=task,
                repaint_start=repaint_start,
                repaint_end=repaint_end,
                retake_variance=retake_variance,
                src_audio_path=input_path,
                save_path=output_path,
                batch_size=1,
            )

            # Load the generated audio
            if output_paths and len(output_paths) > 0:
                audio_path = output_paths[0]
                if isinstance(audio_path, str):
                    waveform, out_sample_rate = torchaudio.load(audio_path)

                    # Clean up temp files
                    try:
                        os.unlink(input_path)
                        os.unlink(audio_path)
                    except:
                        pass

                    return (waveform, out_sample_rate)

            raise RuntimeError("Failed to edit audio")

        finally:
            # Clean up temp files
            for path in [input_path, output_path]:
                try:
                    if os.path.exists(path):
                        os.unlink(path)
                except:
                    pass


class SaveAudio:
    """Save audio to file."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "sample_rate": ("INT", {"default": 48000}),
                "filename": ("STRING", {
                    "default": "output.wav",
                    "multiline": False
                }),
            }
        }

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "save"
    CATEGORY = "Candy Dungeon Music Forge"

    def save(self, audio, sample_rate, filename):
        """Save audio to file."""
        output_dir = Path("output/audio")
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = output_dir / filename
        torchaudio.save(str(output_path), audio, sample_rate)

        return {"ui": {"audio": [str(output_path)]}}


# Node class mappings for ComfyUI
NODE_CLASS_MAPPINGS = {
    "ACEStepModelLoader": ACEStepModelLoader,
    "ACEStepLoRALoader": ACEStepLoRALoader,
    "ACEStepTextToMusic": ACEStepTextToMusic,
    "ACEStepAudio2Audio": ACEStepAudio2Audio,
    "ACEStepRetakeRepaint": ACEStepRetakeRepaint,
    "SaveAudio": SaveAudio,
}

# Display name mappings for ComfyUI
NODE_DISPLAY_NAME_MAPPINGS = {
    "ACEStepModelLoader": "ACE-Step Model Loader",
    "ACEStepLoRALoader": "ACE-Step LoRA Loader",
    "ACEStepTextToMusic": "ACE-Step Text to Music",
    "ACEStepAudio2Audio": "ACE-Step Audio to Audio",
    "ACEStepRetakeRepaint": "ACE-Step Retake/Repaint",
    "SaveAudio": "Save Audio",
}
