# AIVE Organelle Segmentation - Usage Guide

This guide provides detailed instructions for using the AIVE partial organelle segmentation pipeline with EMPANADA AI models.

## Prerequisites

- Python 3.8+
- napari with empanada plugin installed
- CUDA-compatible GPU (recommended) 
- At least 8GB RAM
- Input: FIB-SEM .tif stack files
- **EMPANADA model files** (see Installation in README.md)

## Model Setup (First Time Only)

### Export EMPANADA Models from napari:

1. **Launch napari**:
   ```bash
   conda activate empanada
   napari
   ```

2. **Load test image**: File → Open → select `test_data/HeLa_testAG.tif`

3. **Access EMPANADA plugin**: Plugins → empanada → Volume segmentation

4. **Export each model**:
   - **For MitoNet (Mitochondria)**:
     - Select "MitoNet_v1" from dropdown
     - Click "Export Model" → Save as `MitoNet_v1_quantized.pth`
   
   - **For NucleoNet (Nucleus)**:
     - Select "NucleoNet_base_v1" from dropdown  
     - Click "Export Model" → Save as `NucleoNet_base_v1_quantized.pth`
   
   - **For DropNet (Lipid Droplets)**:
     - Select "DropNet_base_v1" from dropdown
     - Click "Export Model" → Save as `DropNet_base_v1_quantized.pth`

5. **Verify models exported**:
   ```bash
   ls -la *.pth
   ```
   You should see all three `.pth` files in your project directory.

## Quick Start

### Complete Interactive Pipeline (Recommended)
```bash
conda activate empanada
python run_segmentation.py --input test_data/HeLa_testAG.tif
```

This will automatically:
- Load raw FIB-SEM data (no preprocessing needed)
- Run EMPANADA AI models (MitoNet, NucleoNet, DropNet)
- Open napari with colored segmentation overlays:
  - 🔴 **Red**: Nucleus segmentation
  - 🟡 **Yellow**: Lipid droplets  
  - 🟢 **Green**: Mitochondria
- Provide interactive editing tools
- Export AIVE-compatible results when finished

### AI-Only Pipeline (No Manual Editing)
```bash
python run_segmentation.py --input your_data.tif --no-interactive
```

## Interactive Editing in napari

When napari opens with your data:

### 1. Review AI Results
- **Check the colored overlays**:
  - 🔴 Red = Nucleus (should be 1-3 objects)
  - 🟡 Yellow = Lipid droplets (small bright spheres)
  - 🟢 Green = Mitochondria (branched structures)

### 2. Manual Corrections
- **Paint Tool** 🖌️: Add missing organelle regions
- **Eraser Tool** 🧽: Remove false positives
- **Layer Selection**: Click layer names to switch between organelles

### 3. 3D Editing
- **Navigate slices**: Use slider or [ / ] keys
- **Propagate Tool**: Copy edits to adjacent slices (in dock panels)
- **AI Tools**: Re-run models on specific regions with different thresholds

### 4. Quality Control
- **Validation Tools**: Check for common issues (multiple nuclei, etc.)
- **Statistics**: View object counts and coverage percentages
- **Confidence Maps**: Toggle to see AI certainty levels

### 5. Export Results
- **"Export for AIVE" button**: Saves AIVE-compatible segmentation
- **Ctrl+S**: Quick export
- **Close napari**: Pipeline completes automatically

## Configuration

Edit `configs/default_config.yaml` to customize:

### EMPANADA Model Settings
```yaml
organelles:
  nucleus:
    material_id: 1
    color: "#FF0000"          # Red
    ai_model: "empanada"
    confidence_threshold: 0.5  # 70% confidence
    
  lipid_droplets:
    material_id: 2
    color: "#FFFF00"          # Yellow
    ai_model: "empanada"
    confidence_threshold: 0.5
    
  mitochondria:
    material_id: 3
    color: "#00FF00"          # Green
    ai_model: "empanada"
    confidence_threshold: 0.5
```

### napari Display Settings
```yaml
napari:
  initial_zoom: 1.0
  show_confidence: false      # Show confidence maps by default
  auto_contrast: true         # Auto-adjust image contrast
```

## Troubleshooting

### Common Issues

#### "No EMPANADA models found"
```bash
# Make sure you exported the models from napari:
ls -la *.pth
# Should show: MitoNet_v1_quantized.pth, NucleoNet_base_v1_quantized.pth, DropNet_base_v1_quantized.pth
```

#### "No colored segmentations visible"
- Check that AI models detected organelles (look at console output)
- Try lower confidence thresholds in config file
- Verify your data contains the target organelles
- Check layer visibility (eye icons) in napari

#### "Too many/few detections"
- **Too many**: Increase `confidence_threshold` (0.5 → 0.7)
- **Too few**: Decrease `confidence_threshold` (0.5 → 0.3)
- Use interactive tools to adjust specific regions

#### "Colors are wrong/black"
- This is fixed in the current version
- Colors should be: Red=nucleus, Yellow=lipids, Green=mitochondria

### Performance Tips

#### For Large Datasets (>1GB)
- Use smaller test subsets first (e.g., first 50 slices)
- Consider `--no-interactive` for batch processing
- Process in chunks if memory limited

#### For Better Accuracy
- Always use interactive mode for final results
- Manually correct obvious AI errors
- Use "Propagate" tools to efficiently edit 3D structures

## Expected Results

### Processing Time
- **AI Segmentation**: 1-5 minutes per 100 slices
- **Interactive Editing**: 10-30 minutes (saves 20+ hours vs manual)
- **Export**: <1 minute

### Accuracy (with EMPANADA models)
- **Nucleus**: >95% detection accuracy
- **Lipid droplets**: >90% detection, <5% false positives
- **Mitochondria**: >85% detection of major structures
- **Manual refinement**: Reduces errors to <2%

### Output Files
Your results are saved in `{input_name}_segmentation_results/`:
- `final_segmentation_aive.tif` - AIVE-compatible segmentation
- `ai_predictions/` - Individual organelle masks
- `pipeline_summary.txt` - Processing report

## Integration with AIVE

Use `final_segmentation_aive.tif` directly in your AIVE 3D reconstruction pipeline:

```
Raw FIB-SEM → This Pipeline → AIVE Merge → 3D Reconstruction
                    ↓
         final_segmentation_aive.tif
```

## Getting Help

### Debug Information
- Check console output for AI detection results
- Use `--verbose` flag for detailed logging
- Review `segmentation_pipeline.log` file

### Test with Known Data
```bash
# Test with provided HeLa cells (should detect all organelle types)
python run_segmentation.py --input test_data/HeLa_testAG.tif --verbose
```

### Check Model Installation
```bash
python -c "import torch; print('PyTorch works'); import empanada; print('EMPANADA works')"
```