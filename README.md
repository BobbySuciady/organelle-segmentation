# AIVE Partial Organelle Segmentation Pipeline

Semi-automated organelle segmentation for FIB-SEM data that integrates with the AIVE 3D reconstruction pipeline.

## Features

- **EMPANADA AI Models**: Automated segmentation using MitoNet, NucleoNet, and DropNet
- **Multi-Organelle Support**: Nucleus, lipid droplets, and mitochondria segmentation
- **Interactive refinement**: Manual correction through napari interface
- **AIVE Integration**: Direct export to AIVE-compatible format
- **Dramatic Time Savings**: Reduces manual work from 20-40 hours to <2 hours

## Installation

### Step 1: Set up conda environment

```bash
# Create conda environment
conda create -y -n empanada -c conda-forge python=3.9
conda activate empanada
```

### Step 2: Export EMPANADA models from napari

The EMPANADA models need to be exported from the napari plugin:

1. **Install napari and empanada plugin** (if not done):

   ```bash
   pip install napari[all]
   pip install empanada-napari
   ```

2. **Launch napari and export models**:
   ```bash
   napari
   ```
3. **In napari**:
   - Go to `Plugins` → `empanada`
   - Export the following models to the project directory:
     - **MitoNet_v1** → Save as `MitoNet_v1_quantized.pth`
     - **NucleoNet_base_v1** → Save as `NucleoNet_base_v1_quantized.pth`
     - **DropNet_base_v1** → Save as `DropNet_base_v1_quantized.pth`

### Step 3: Test the pipeline

```bash
python run_segmentation.py --input test_data/HeLa_testAG.tif
```

**Note**: The `.pth` model files are not included in the repository due to size. You must export them from the napari empanada plugin as described above.

## Usage

```bash
# Run complete pipeline
python run_segmentation.py --input your_fibsem_stack.tif
```

## Workflow

1. **Raw Data Loading**: Direct loading of FIB-SEM data (no preprocessing needed)
2. **EMPANADA AI Segmentation**:
   - **NucleoNet_base_v1**: Automatic nucleus detection
   - **DropNet_base_v1**: Lipid droplet segmentation
   - **MitoNet_v1**: Mitochondria segmentation
3. **Interactive Editing**: Manual refinement and correction in napari
4. **AIVE Export**: Generate 3D reconstruction-compatible segmentation masks

**Key Innovation**: AI models run automatically BEFORE napari opens, so researchers see high-quality results instead of starting from scratch.

## Project Structure

```
aive-organelle/
├── src/
│   ├── ai_models_simplified.py  # EMPANADA integration (MitoNet, NucleoNet, DropNet)
│   ├── napari_interface.py      # Interactive editing interface
│   └── aive_exporter.py         # AIVE-compatible export
├── configs/
│   └── default_config.yaml     # Default parameters
├── run_segmentation.py         # Main pipeline
└── requirements.txt            # Dependencies
```

## EMPANADA Models

This pipeline leverages three pre-trained EMPANADA models optimized for electron microscopy:

| Model                 | Organelle      | Architecture    | Purpose                                  |
| --------------------- | -------------- | --------------- | ---------------------------------------- |
| **MitoNet_v1**        | Mitochondria   | PanopticDeepLab | Complex, branched organelle segmentation |
| **NucleoNet_base_v1** | Nucleus        | PanopticDeepLab | Large, single organelle detection        |
| **DropNet_base_v1**   | Lipid Droplets | PanopticDeepLab | Small, spherical organelle detection     |

**Technical Details**:

- Uses slice-by-slice 2D processing for 3D stacks
- Combines semantic segmentation with center heatmaps for instance segmentation
- Automatically handles confidence thresholding and post-processing
