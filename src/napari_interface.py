"""
napari interface for interactive organelle segmentation editing
Provides tools for manual refinement of AI predictions
"""

import numpy as np
import napari
from napari.layers import Labels, Image
from magicgui import magicgui
from pathlib import Path
import tifffile
import yaml
import logging
from typing import Dict, Optional, Tuple

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OrganelleEditor:
    """Interactive organelle segmentation editor using napari"""
    
    def __init__(self, config_path="configs/default_config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.viewer = None
        self.current_materials = {}
        self.confidence_maps = {}
        self.napari_config = self.config.get('napari', {})
        
        # Material definitions from config
        self.organelle_configs = self.config.get('organelles', {})
        
    def launch_editor(self, image_stack, ai_predictions=None, confidence_maps=None):
        """Launch napari with image data and AI predictions"""
        logger.info("Launching napari organelle editor...")
        
        # Initialize napari viewer
        self.viewer = napari.Viewer(
            title='AIVE Organelle Segmentation Editor',
            ndisplay=2  # Start in 2D mode
        )
        
        # Add original FIB-SEM data
        self.viewer.add_image(
            image_stack,
            name='FIB-SEM',
            colormap='gray',
            contrast_limits=self._get_contrast_limits(image_stack)
        )
        
        # Add AI predictions as editable layers
        if ai_predictions:
            self._add_ai_predictions(ai_predictions, confidence_maps)
        
        # Add empty layers for manual annotation
        self._add_manual_layers(image_stack.shape)
        
        # Add interactive tools
        self._add_segmentation_tools()
        self._add_quality_control_tools()
        self._add_export_tools()
        
        # Set initial view
        self._setup_initial_view()
        
        # Show instructions
        self._show_instructions()
        
        logger.info("napari editor ready!")
        return self.viewer
    
    def _get_contrast_limits(self, image_stack):
        """Calculate good contrast limits for display"""
        if self.napari_config.get('auto_contrast', True):
            p1, p99 = np.percentile(image_stack, [1, 99])
            return (p1, p99)
        return None
    
    def _add_ai_predictions(self, ai_predictions, confidence_maps=None):
        """Add AI predictions as editable label layers"""
        logger.info("Adding AI predictions to napari...")
        
        for organelle, mask in ai_predictions.items():
            if organelle not in self.organelle_configs:
                continue
            
            # Skip if mask is None (segmentation failed)
            if mask is None:
                logger.warning(f"Skipping {organelle} - segmentation failed")
                continue
                
            config = self.organelle_configs[organelle]
            material_id = config.get('material_id', 1)
            color_hex = config.get('color', '#FF0000')
            
            # Convert hex to RGB and normalize to 0-1 for napari
            color_rgb = tuple(int(color_hex[i:i+2], 16) / 255.0 for i in (1, 3, 5))
            color_dict = {material_id: color_rgb}
            
            # Remap mask values to material_id for correct colors
            remapped_mask = np.zeros_like(mask)
            if np.max(mask) > 0:
                # Map all non-zero values to material_id
                remapped_mask[mask > 0] = material_id
            
            # Add layer
            layer_name = f"Material {material_id}: {organelle.replace('_', ' ').title()} (AI)"
            self.viewer.add_labels(
                remapped_mask,
                name=layer_name,
                color=color_dict,
                metadata={
                    'material_id': material_id,
                    'organelle': organelle,
                    'ai_generated': True,
                    'editable': True
                }
            )
            
            self.current_materials[material_id] = organelle
            
            # Add confidence map if available
            if confidence_maps and organelle in confidence_maps:
                confidence_layer_name = f"{organelle.title()} Confidence"
                self.viewer.add_image(
                    confidence_maps[organelle],
                    name=confidence_layer_name,
                    colormap='viridis',
                    opacity=0.5,
                    visible=False  # Hidden by default
                )
                self.confidence_maps[organelle] = confidence_layer_name
    
    def _add_manual_layers(self, shape):
        """Add empty layers for manual annotation"""
        logger.info("Adding manual annotation layers...")
        
        # Find unused material IDs
        used_ids = set(self.current_materials.keys())
        available_ids = [i for i in range(1, 10) if i not in used_ids]
        
        # Add layers for organelles without AI models
        for organelle, config in self.organelle_configs.items():
            if config.get('ai_model') == 'manual_only' and organelle not in [v for v in self.current_materials.values()]:
                if not available_ids:
                    break
                    
                material_id = available_ids.pop(0)
                color_hex = config.get('color', '#00FF00')
                color_rgb = tuple(int(color_hex[i:i+2], 16) / 255.0 for i in (1, 3, 5))
                color_dict = {material_id: color_rgb}
                
                layer_name = f"Material {material_id}: {organelle.replace('_', ' ').title()} (Manual)"
                self.viewer.add_labels(
                    np.zeros(shape, dtype=np.uint16),
                    name=layer_name,
                    color=color_dict,
                    metadata={
                        'material_id': material_id,
                        'organelle': organelle,
                        'ai_generated': False,
                        'editable': True
                    }
                )
                
                self.current_materials[material_id] = organelle
        
        # Add general purpose manual layer
        if available_ids:
            material_id = available_ids[0]
            self.viewer.add_labels(
                np.zeros(shape, dtype=np.uint16),
                name=f"Material {material_id}: Additional Structures (Manual)",
                color={material_id: (1.0, 1.0, 1.0)},
                metadata={
                    'material_id': material_id,
                    'organelle': 'additional',
                    'ai_generated': False,
                    'editable': True
                }
            )
    
    def _add_segmentation_tools(self):
        """Add segmentation tool widgets"""
        
        @magicgui(
            call_button="Run AI on Region",
            organelle={'choices': list(self.organelle_configs.keys())},
            auto_call=False
        )
        def run_ai_segmentation(
            organelle: str = 'nucleus',
            confidence_threshold: float = 0.7,
            current_slice_only: bool = True
        ):
            """Run AI segmentation on current view"""
            self._run_ai_on_region(organelle, confidence_threshold, current_slice_only)
        
        @magicgui(
            call_button="Propagate to Adjacent Slices",
            auto_call=False
        )
        def propagate_selection(
            num_slices: int = 3,
            direction: str = 'both'
        ):
            """Propagate current selection through z-stack"""
            self._propagate_selection(num_slices, direction)
        
        @magicgui(
            call_button="Clear Current Layer",
            auto_call=False
        )
        def clear_current_layer():
            """Clear the currently selected layer"""
            self._clear_current_layer()
        
        # Add widgets to napari
        self.viewer.window.add_dock_widget(run_ai_segmentation, name='AI Tools')
        self.viewer.window.add_dock_widget(propagate_selection, name='3D Tools')
        self.viewer.window.add_dock_widget(clear_current_layer, name='Edit Tools')
    
    def _add_quality_control_tools(self):
        """Add quality control widgets"""
        
        @magicgui(
            call_button="Show/Hide Confidence",
            auto_call=False
        )
        def toggle_confidence():
            """Toggle confidence map visibility"""
            self._toggle_confidence_maps()
        
        @magicgui(
            call_button="Validate Segmentation",
            auto_call=False
        )
        def validate_segmentation():
            """Check segmentation quality"""
            issues = self._validate_current_segmentation()
            if issues:
                logger.warning("Validation issues found:")
                for issue in issues:
                    logger.warning(f"  - {issue}")
                print("\\n".join([f"⚠️  {issue}" for issue in issues]))
            else:
                logger.info("Segmentation validation passed!")
                print("✅ Segmentation looks good!")
        
        @magicgui(
            call_button="Statistics",
            auto_call=False
        )
        def show_statistics():
            """Show segmentation statistics"""
            stats = self._compute_statistics()
            self._display_statistics(stats)
        
        # Add widgets
        self.viewer.window.add_dock_widget(toggle_confidence, name='Quality Control')
        self.viewer.window.add_dock_widget(validate_segmentation, name='Validation')
        self.viewer.window.add_dock_widget(show_statistics, name='Statistics')
    
    def _add_export_tools(self):
        """Add export functionality"""
        
        @magicgui(
            call_button="Export for AIVE",
            filename={'mode': 'w', 'filter': '*.tif'},
            auto_call=False
        )
        def export_for_aive(filename: Path = Path("segmentation_export.tif")):
            """Export segmentation in AIVE-compatible format"""
            try:
                from .aive_exporter import AIVEExporter
                exporter = AIVEExporter(self.config)
                success = exporter.export_from_napari(self.viewer, filename)
                if success:
                    print(f"✅ Exported to {filename}")
                    logger.info(f"Successfully exported to {filename}")
                else:
                    print("❌ Export failed")
                    logger.error("Export failed")
            except Exception as e:
                print(f"❌ Export error: {str(e)}")
                logger.error(f"Export error: {str(e)}")
        
        @magicgui(
            call_button="Save napari Session",
            filename={'mode': 'w', 'filter': '*.zarr'},
            auto_call=False
        )
        def save_session(filename: Path = Path("segmentation_session.zarr")):
            """Save current napari session"""
            try:
                # Note: This would require napari-zarr plugin
                print(f"💾 Session saving to {filename} (requires napari-zarr plugin)")
                logger.info(f"Session save requested: {filename}")
            except Exception as e:
                print(f"❌ Save error: {str(e)}")
                logger.error(f"Save error: {str(e)}")
        
        # Add widgets
        self.viewer.window.add_dock_widget(export_for_aive, name='Export')
        self.viewer.window.add_dock_widget(save_session, name='Session')
    
    def _setup_initial_view(self):
        """Configure initial napari view"""
        if hasattr(self.viewer.dims, 'current_step'):
            # Go to middle slice
            middle_slice = len(self.viewer.layers[0].data) // 2
            self.viewer.dims.current_step = (middle_slice, 0, 0)
        
        # Set zoom
        initial_zoom = self.napari_config.get('initial_zoom', 1.0)
        self.viewer.camera.zoom = initial_zoom
    
    def _show_instructions(self):
        """Show usage instructions to the user"""
        instructions = """
🎯 AIVE Organelle Segmentation Editor

✅ EMPANADA AI models have already processed your data!
   • Red layers: Nucleus (NucleoNet_base_v1)
   • Yellow layers: Lipid Droplets (DropNet_base_v1) 
   • Green layers: Mitochondria (MitoNet_v1)

🛠️ EDITING TOOLS:
   • Paint brush: Add segmentation
   • Eraser: Remove segmentation  
   • AI Tools (dock): Re-run models on regions
   • 3D Tools (dock): Propagate through slices
   
💾 WHEN FINISHED:
   • Use "Export for AIVE" to save final results
   • This creates AIVE-compatible 3D masks
   
🔍 QUALITY CONTROL:
   • Use Validation tools to check for issues
   • Toggle confidence maps to see AI certainty
        """
        
        print(instructions)
        logger.info("Instructions displayed to user")
    

    
    def _run_ai_on_region(self, organelle, confidence_threshold, current_slice_only):
        """Run AI model on current field of view"""
        try:
            # Get current image data
            image_layer = self.viewer.layers['FIB-SEM']
            
            if current_slice_only:
                # Get current slice
                z_pos = self.viewer.dims.current_step[0]
                image_data = image_layer.data[z_pos:z_pos+1]
            else:
                image_data = image_layer.data
            
            # Import and run AI model
            from .ai_models_simplified import SimplifiedOrganelleSegmentationPipeline
            pipeline = SimplifiedOrganelleSegmentationPipeline()
            
            # Update confidence threshold
            if organelle in pipeline.segmenters:
                pipeline.segmenters[organelle].confidence_threshold = confidence_threshold
            
            result = pipeline.segment_organelle(image_data, organelle)
            
            # Update appropriate layer
            for layer in self.viewer.layers:
                if (isinstance(layer, Labels) and 
                    layer.metadata.get('organelle') == organelle):
                    if current_slice_only:
                        layer.data[z_pos] = result[0]
                    else:
                        layer.data = result
                    layer.refresh()
                    break
            
            print(f"✅ AI segmentation completed for {organelle}")
            
        except Exception as e:
            print(f"❌ AI segmentation failed: {str(e)}")
            logger.error(f"AI segmentation error: {str(e)}")
    
    def _propagate_selection(self, num_slices, direction):
        """Propagate current selection to adjacent slices"""
        current_layer = self.viewer.layers.selection.active
        
        if not isinstance(current_layer, Labels):
            print("❌ Please select a label layer first")
            return
        
        z_pos = self.viewer.dims.current_step[0]
        current_slice_data = current_layer.data[z_pos].copy()
        
        if np.sum(current_slice_data) == 0:
            print("❌ Current slice is empty - nothing to propagate")
            return
        
        # Determine slice range
        start_z = z_pos
        end_z = z_pos + 1
        
        if direction in ['forward', 'both']:
            end_z = min(z_pos + num_slices + 1, len(current_layer.data))
        if direction in ['backward', 'both']:
            start_z = max(z_pos - num_slices, 0)
        
        # Propagate
        for z in range(start_z, end_z):
            if z != z_pos:  # Don't overwrite current slice
                current_layer.data[z] = current_slice_data
        
        current_layer.refresh()
        print(f"✅ Propagated to {end_z - start_z - 1} slices")
    
    def _clear_current_layer(self):
        """Clear the currently selected layer"""
        current_layer = self.viewer.layers.selection.active
        
        if isinstance(current_layer, Labels):
            current_layer.data[:] = 0
            current_layer.refresh()
            print(f"✅ Cleared {current_layer.name}")
        else:
            print("❌ Please select a label layer to clear")
    
    def _toggle_confidence_maps(self):
        """Toggle confidence map visibility"""
        for confidence_layer_name in self.confidence_maps.values():
            if confidence_layer_name in self.viewer.layers:
                layer = self.viewer.layers[confidence_layer_name]
                layer.visible = not layer.visible
    
    def _validate_current_segmentation(self):
        """Validate current segmentation"""
        issues = []
        
        # Check each label layer
        for layer in self.viewer.layers:
            if isinstance(layer, Labels) and layer.metadata.get('editable'):
                organelle = layer.metadata.get('organelle', 'unknown')
                data = layer.data
                
                # Check if empty when it shouldn't be
                if organelle in ['nucleus'] and np.sum(data) == 0:
                    issues.append(f"{organelle}: No segmentation found (expected at least one)")
                
                # Check for multiple nuclei
                if organelle == 'nucleus' and np.max(data) > 1:
                    issues.append(f"{organelle}: Multiple nuclei detected (expected only one)")
                
                # Check for disconnected components in 3D
                if np.sum(data) > 0:
                    from skimage.measure import label
                    from scipy.ndimage import binary_dilation
                    
                    # Check 3D connectivity
                    labeled_3d = label(data > 0)
                    num_components = np.max(labeled_3d)
                    
                    if organelle == 'nucleus' and num_components > 1:
                        issues.append(f"{organelle}: Nucleus appears fragmented ({num_components} pieces)")
        
        return issues
    
    def _compute_statistics(self):
        """Compute segmentation statistics"""
        stats = {}
        
        for layer in self.viewer.layers:
            if isinstance(layer, Labels) and layer.metadata.get('editable'):
                organelle = layer.metadata.get('organelle', 'unknown')
                data = layer.data
                
                layer_stats = {
                    'total_voxels': int(np.sum(data > 0)),
                    'num_objects': int(np.max(data)),
                    'volume_um3': 0,  # Would need pixel spacing
                    'slices_present': int(np.sum(np.any(data > 0, axis=(1,2))))
                }
                
                stats[organelle] = layer_stats
        
        return stats
    
    def _display_statistics(self, stats):
        """Display segmentation statistics"""
        print("\\n📊 SEGMENTATION STATISTICS")
        print("=" * 40)
        
        for organelle, stat in stats.items():
            print(f"\\n{organelle.upper()}:")
            print(f"  Objects: {stat['num_objects']}")
            print(f"  Total voxels: {stat['total_voxels']:,}")
            print(f"  Slices with data: {stat['slices_present']}")

def launch_interactive_segmentation(image_path, ai_predictions_dir=None, config_path="configs/default_config.yaml"):
    """
    Main function to launch interactive segmentation
    
    Args:
        image_path: Path to preprocessed FIB-SEM stack
        ai_predictions_dir: Directory containing AI prediction masks
        config_path: Configuration file path
    """
    # Load image data
    logger.info(f"Loading image stack from {image_path}")
    image_stack = tifffile.imread(image_path)
    
    # Load AI predictions if available
    ai_predictions = {}
    confidence_maps = {}
    
    if ai_predictions_dir:
        pred_dir = Path(ai_predictions_dir)
        for mask_file in pred_dir.glob("*_mask.tif"):
            organelle = mask_file.stem.replace('_mask', '')
            ai_predictions[organelle] = tifffile.imread(mask_file)
            
            # Look for confidence maps
            confidence_file = pred_dir / f"{organelle}_confidence.tif"
            if confidence_file.exists():
                confidence_maps[organelle] = tifffile.imread(confidence_file)
    
    # Launch editor
    editor = OrganelleEditor(config_path)
    viewer = editor.launch_editor(image_stack, ai_predictions, confidence_maps)
    
    return viewer

def main():
    """Command line interface"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Launch interactive organelle segmentation editor')
    parser.add_argument('--input', required=True, help='Input preprocessed stack path')
    parser.add_argument('--predictions', help='Directory with AI prediction masks')
    parser.add_argument('--config', default='configs/default_config.yaml', help='Config file path')
    
    args = parser.parse_args()
    
    viewer = launch_interactive_segmentation(args.input, args.predictions, args.config)
    napari.run()

if __name__ == "__main__":
    main()