# ⚡ AI Attribute Wrangle: Autonomous AI Copilot for SideFX Houdini

<div align="center">

![Houdini Support](https://img.shields.io/badge/SideFX_Houdini-20.0_%7C_20.5_%7C_21.0-orange.svg)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Qwen3--8B--Houdini--VEX--v46-yellow.svg)](https://huggingface.co/anshulVashist/Qwen3-8B-Houdini-VEX-v46)
![Model Size](https://img.shields.io/badge/Model_Weights-5.45_GB_Standalone_Merged-blue.svg)
![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)
![Platform](https://img.shields.io/badge/Platform-Windows_x64-lightgrey.svg)
![CITL Verified](https://img.shields.io/badge/CITL-Compiler_Checked-brightgreen.svg)

**A local-first, zero-cloud AI copilot for procedural geometry and VEX programming inside SideFX Houdini.**

[📥 Download Model Weights (Hugging Face)](https://huggingface.co/anshulVashist/Qwen3-8B-Houdini-VEX-v46) • [🚀 Quickstart](#-quickstart--installation) • [✨ Key Features](#-key-features) • [💡 Examples](#-example-prompts--generated-vex)

</div>

---

## 📖 Overview

**AI Attribute Wrangle** is a custom Houdini SOP digital asset (`ai_attribwrangle.hda`) powered by a domain-specialized neural model (**Qwen3-Houdini-VEX**). It enables procedural artists and Technical Directors (TDs) to generate, refine, explain, and optimize complex Houdini VEX code using plain English instructions.

Unlike generic cloud LLMs that hallucinate C++ / Python syntax or emit incompatible code, **AI Attribute Wrangle** operates with:
- **Fully Offline Inference**: Inference runs on your local GPU/CPU; prompts and scene data are not sent to any cloud service.
- **Autonomous Compiler-in-the-Loop (CITL) Self-Healing**: Automatically catches compiler syntax warnings and repairs them on-the-fly.
- **Dynamic Parameter Synthesis**: Automatically builds interactive UI sliders (`chf`, `chv`, `chramp`, `chi`) on the node.
- **VEX Time Machine**: Non-destructively navigate forward and backward through your prompt history.

---

## ✨ Key Features

```mermaid
graph TD
    A["Artist Prompt in Houdini"] --> B{"Execution Mode"}
    B -->|Turbo Mode| C["Direct VEX Synthesis (< 2s)"]
    B -->|Deep Reasoning Mode| D["3D Math & Vector Analysis (<think>)"]
    C --> E["Autonomous AST & Syntax Sanitizer"]
    D --> E
    E --> F["CITL Live Compiler Test in Houdini"]
    F -->|Success| G["Apply VEX Snippet & Synthesize Parameters (chf, chv, chramp)"]
    F -->|Syntax Error| H["Autonomous 1-Shot Compiler Self-Repair"]
    H --> F
    G --> I["Log to VEX Time Machine Stack"]
```

### 1. 🧠 Deep Reasoning Mode (`<think>`)
Solves complex 3D procedural problems involving:
- 3D Transformation matrices & intrinsic transforms
- Quaternion rotations (`qmultiply`, `quaternion`, angle-axis)
- Curl noise vector fields, Voronoi metrics, and geodesic falloffs
- Point, Primitive, Detail, and Vertex wrangle contexts

### 2. 🪄 Autonomous CITL Self-Repair Loop
If code compilation fails, the system automatically captures Houdini's live compiler error stream, performs a self-healing diagnostic pass, and applies the corrected snippet before you even notice.

### 3. 🎛️ Dynamic Parameter Synthesis
Whenever the AI references `chf("scale")`, `chv("direction")`, or `chramp("falloff", dist)`, the node dynamically creates the corresponding float sliders, vector fields, and spline ramps in the Houdini parameter interface.

### 4. ⏳ VEX Time Machine
Non-destructively step backward (`◀ Prev Version`) and forward (`▶ Next Version`) through previous VEX iterations with timestamps and cook benchmark times.

### 5. 💡 Explain & Document
One click annotates any existing messy VEX code with clean, educational inline comments and vector math docstrings without altering functional logic.

---

## 🚀 Quickstart & Installation

### Option 1: Native 1-Click GUI Setup (Recommended)
1. Clone or download this repository.
2. Download the standalone model [`Qwen3-8B-Houdini-VEX-v10-Q5_K_M.gguf`](https://huggingface.co/anshulVashist/Qwen3-8B-Houdini-VEX-v10/resolve/main/Qwen3-8B-Houdini-VEX-v10-Q5_K_M.gguf) (5.45 GB) from Hugging Face and place it in the `models/` folder.
3. Double-click **`Install.bat`** (or run `python installer_gui.py`).
4. Select your target Houdini version(s) and click **"🚀 1-Click Install"**.
5. Launch SideFX Houdini.

### Option 2: 1-Click Drag-and-Drop (Inside Houdini, Zero Restart)
1. Open SideFX Houdini.
2. Drag and drop **`install_in_houdini.py`** into your Houdini viewport or Python Shell (or select `File -> Run Script`).
3. The node is installed and loaded live into your active session immediately!

### Option 3: Manual Package Setup (Git Clone into packages/)
If you cloned or extracted this repository directly into your Houdini `packages/` directory:
1. Copy **`ai_attribwrangle.json`** from this repository into your parent `packages/` folder (`$HOUDINI_USER_PREF_DIR/packages/ai_attribwrangle.json`).
2. If `bin/llama-server.exe` is not already bundled, install the inference engine in 5 seconds via PowerShell:
   ```powershell
   winget install ggml.llamacpp
   ```
3. Launch SideFX Houdini!

---

## 🎯 How to Use in Houdini

1. In any Geometry Network (`/obj/geo`), press **TAB** and add an **`AI Attribute Wrangle`** (or `ai_attribwrangle`) node.
2. In the **AI Prompt** field, describe what you want in natural language:
   > *"Create a spiral vortex pulling points inward with curl noise turbulence and velocity-aligned normals."*
3. Click **🪄 Generate VEX**!
4. The generated VEX code compiles immediately, and any parameters (`chf`, `chv`, `chramp`) appear interactively on the node.

---

## 💡 Example Prompts & Generated VEX

### Prompt:
> *"Create an audio-reactive ripple wave displacing points outward with dampening falloff and normal recalculation."*

### Generated VEX:
```c
// Calculate planar distance from origin
vector pos = @P;
float dist = length(set(pos.x, 0, pos.z));

// Dynamic Parameters
float freq = chf("wave_frequency");
float speed = chf("wave_speed");
float amp = chf("wave_amplitude");
float decay = chf("damping_decay");

// Compute concentric wave with exponential damping
float wave = sin(dist * freq - @Time * speed) * exp(-dist * decay);
@P.y += wave * amp;

// Analytical normal recalculation for smooth shading
float d_wave = (freq * cos(dist * freq - @Time * speed) - decay * sin(dist * freq - @Time * speed)) * exp(-dist * decay) * amp;
vector grad = normalize(set(pos.x, 0, pos.z)) * d_wave;
vector tangent_x = set(1.0, grad.x, 0.0);
vector tangent_z = set(0.0, grad.z, 1.0);
@N = normalize(cross(tangent_z, tangent_x));

// Color ramp visualization
@Cd = chramp("wave_color", fit(wave, -1.0, 1.0, 0.0, 1.0));
```

---

## 📂 Repository Structure

```
Houdini-Ai-Attribute-Wrangle/
├── 📂 bin/                            <- Standalone C++ Inference Engine (llama.cpp)
│   ├── 📄 llama-server.exe            <- Local server sidecar (Port 58421)
│   └── 📄 ggml-*.dll / llama.dll      <- Vulkan & CPU hardware acceleration runtimes
├── 📂 otls/
│   └── 📄 ai_attribwrangle.hda        <- SideFX Houdini SOP Digital Asset
├── 📂 python/
│   ├── 📄 houdini_ai_wrangle.py       <- Core SOP Controller, CITL loop, & parameter sync
│   ├── 📄 engine_manager.py           <- Embedded engine lifecycle & dynamic VRAM allocator
│   ├── 📄 vex_rag_engine.py           <- Domain RAG context & VEX function database
│   ├── 📄 license_validator.py        <- Machine fingerprinting & offline security
│   └── 📄 model_vault.py              <- Model loading & decryption utilities
├── 📄 ai_attribwrangle.json           <- Portable Houdini package definition
├── 🚀 Install.bat                     <- Windows 1-Click Desktop Setup Wizard
├── 📄 installer_gui.py                <- Cross-Platform Tkinter Setup Wizard
├── 📄 install_in_houdini.py           <- In-Houdini 1-Click Drag & Drop Installer
├── 📂 release/                        <- EULA, Third-Party Notices, & Documentation
├── 📂 tools/                          <- Developer test harnesses & showcase generators
├── 📄 .gitignore
├── 📄 LICENSE                         <- Apache 2.0 License
└── 📄 README.md
```

---

## ⚙️ AI Inference Engine (Powered by llama.cpp)

**AI Attribute Wrangle** includes an embedded, zero-external-dependency local inference sidecar powered by **`llama.cpp`** (`bin/llama-server.exe`):
- **Port `58421`**: Launched seamlessly in the background with hidden windows (`CREATE_NO_WINDOW`).
- **Hardware Acceleration**: Automatically utilizes your GPU via Vulkan / CUDA with dynamic VRAM detection (`nvidia-smi`), leaving safe headroom for Houdini viewport playback and renderers.
- **WinGet Fallback**: If you prefer a system-wide llama.cpp runtime, simply run:
  ```powershell
  winget install ggml.llamacpp
  ```
  The plugin will automatically detect it and use it.

---

## 🔗 Model Weights & Downloads
 
* **Hugging Face Model Repository**: [anshulVashist/Qwen3-8B-Houdini-VEX-v10](https://huggingface.co/anshulVashist/Qwen3-8B-Houdini-VEX-v10) | [anshulVashist/Qwen3-8B-Houdini-VEX-v11](https://huggingface.co/anshulVashist/Qwen3-8B-Houdini-VEX-v11)
* **Standalone Merged Model (Recommended, 5.45 GB)**: [Download `Qwen3-8B-Houdini-VEX-v10-Q5_K_M.gguf`](https://huggingface.co/anshulVashist/Qwen3-8B-Houdini-VEX-v10/resolve/main/Qwen3-8B-Houdini-VEX-v10-Q5_K_M.gguf)
* **LoRA Adapter (Optional / Research, 698 MB)**: [Download `qwen3-vex-v10-lora.gguf`](https://huggingface.co/anshulVashist/Qwen3-8B-Houdini-VEX-v10/resolve/main/qwen3-vex-v10-lora.gguf)

---

## 📜 License

This project is licensed under the **Apache License 2.0** - see the [LICENSE](LICENSE) file for details.

Developed with ❤️ for the Houdini & VFX community by **Anshul Vashist**.
