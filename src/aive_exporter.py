"""
Export functionality to generate AIVE-compatible segmentation files
Handles conversion from napari layers to MIB format and AIVE post-processing
"""

import numpy as np
import tifffile
from pathlib import Path
import yaml
import logging
import subprocess
from scipy.ndimage import binary_dilation, gaussian_filter
from skimage import morphology
import napari

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AIVEExporter:
    """Handles export of segmentation data for AIVE pipeline"""
    
    def __init__(self, config_path="configs/default_config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.export_config = self.config.get('aive_export', {})
        self.organelle_configs = self.config.get('organelles', {})
    
    def export_from_napari(self, viewer, output_path):
        """
        Export napari segmentation to AIVE format
        
        Args:
            viewer: napari Viewer instance
            output_path: Path for output file
            
        Returns:
            bool: Success status
        """
        try:
            logger.info("Starting export from napari to AIVE format...")
            
            # Extract segmentation data from napari layers
            combined_segmentation = self._extract_napari_layers(viewer)
            
            if combined_segmentation is None:
                logger.error("No valid segmentation data found in napari layers")
                return False
            
            # Apply AIVE-specific post-processing
            processed_segmentation = self._apply_aive_postprocessing(combined_segmentation)
            
            # Save main segmentation file
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            self._save_segmentation_model(processed_segmentation, output_path)
            
            # Generate additional AIVE files
            self._generate_aive_files(processed_segmentation, output_path)
            
            # Run AIVE post-processing macros
            self._run_aive_macros(output_path)
            
            logger.info(f"Export completed successfully: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Export failed: {str(e)}")
            return False
    
    def _extract_napari_layers(self, viewer):
        """Extract segmentation data from napari label layers"""
        logger.info("Extracting data from napari layers...")
        
        # Find image dimensions
        image_layer = None
        for layer in viewer.layers:
            if isinstance(layer, napari.layers.Image):
                image_layer = layer
                break
        
        if image_layer is None:
            logger.error("No image layer found")
            return None
        
        shape = image_layer.data.shape
        combined = np.zeros(shape, dtype=np.uint8)
        
        # Extract each label layer
        material_mapping = {}
        
        for layer in viewer.layers:
            if isinstance(layer, napari.layers.Labels):
                metadata = layer.metadata
                
                # Skip if not editable (e.g., confidence maps)
                if not metadata.get('editable', True):
                    continue
                
                material_id = metadata.get('material_id', 0)
                organelle = metadata.get('organelle', 'unknown')
                
                if material_id > 0:
                    # Get mask data
                    mask = layer.data > 0
                    
                    # Handle conflicts (later layers override earlier ones)
                    combined[mask] = material_id
                    material_mapping[material_id] = organelle
                    
                    logger.info(f"Added material {material_id}: {organelle} "
                              f"({np.sum(mask)} voxels)")
        
        if len(material_mapping) == 0:
            logger.warning("No segmentation data found in napari layers")
            return None
        
        # Store material mapping for later use
        self.current_materials = material_mapping
        
        logger.info(f"Combined segmentation shape: {combined.shape}, "
                   f"materials: {len(material_mapping)}")
        
        return combined
    
    def _apply_aive_postprocessing(self, segmentation):
        """
        Apply AIVE-specific post-processing steps
        Based on ImageJ macros: dilation + gaussian blur
        """
        logger.info("Applying AIVE post-processing...")
        
        dilation_size = self.export_config.get('dilation_size', 1)
        blur_sigma = self.export_config.get('gaussian_sigma', 1.0)
        
        processed = np.zeros_like(segmentation, dtype=np.float32)
        
        # Process each material separately
        unique_materials = np.unique(segmentation)
        unique_materials = unique_materials[unique_materials > 0]  # Exclude background
        
        for material_id in unique_materials:
            logger.info(f"Processing material {material_id}...")
            
            # Extract binary mask for this material
            binary_mask = (segmentation == material_id)
            
            # Apply isotropic dilation (1 pixel as per AIVE macro)
            if dilation_size > 0:
                # Use ball structuring element for isotropic dilation
                struct_elem = morphology.ball(dilation_size)
                dilated = binary_dilation(binary_mask, structure=struct_elem)
            else:
                dilated = binary_mask
            
            # Apply Gaussian blur
            if blur_sigma > 0:
                blurred = gaussian_filter(dilated.astype(np.float32), sigma=blur_sigma)
            else:
                blurred = dilated.astype(np.float32)
            
            # Add to processed volume (weighted by material ID)
            processed += blurred * material_id
        
        # Convert back to integer labels
        # Take the material with highest probability at each voxel
        final_segmentation = np.zeros_like(segmentation, dtype=np.uint8)
        
        for material_id in unique_materials:
            mask = processed == np.max(processed * (processed <= material_id + 0.5) * (processed >= material_id - 0.5), axis=0)
            final_segmentation[mask] = material_id
        
        logger.info("AIVE post-processing completed")
        return final_segmentation
    
    def _save_segmentation_model(self, segmentation, output_path):
        """Save main segmentation model file"""
        logger.info(f"Saving segmentation model to {output_path}")
        
        # Save as 8-bit TIFF (MIB compatible)
        tifffile.imwrite(
            output_path,
            segmentation.astype(np.uint8),
            metadata={
                'Software': 'AIVE-Organelle-Segmentation',
                'Description': 'Semi-automated organelle segmentation for AIVE pipeline',
                'Materials': str(self.current_materials)
            }
        )
        
        # Also save as 16-bit for compatibility
        output_16bit = output_path.parent / f"{output_path.stem}_16bit.tif"
        tifffile.imwrite(output_16bit, segmentation.astype(np.uint16))
    
    def _generate_aive_files(self, segmentation, output_path):
        """Generate additional AIVE-compatible files"""
        output_dir = output_path.parent
        
        # Create materials list file
        materials_file = output_dir / "materials.txt"
        with open(materials_file, 'w') as f:
            f.write("# Material definitions for AIVE\\n")
            f.write("# Format: ID\\tName\\n")
            for material_id, organelle in self.current_materials.items():
                f.write(f"{material_id}\\t{organelle}\\n")
        
        # Create processing log
        log_file = output_dir / "processing_log.txt"
        with open(log_file, 'w') as f:
            f.write("AIVE Organelle Segmentation Export Log\\n")
            f.write("=" * 50 + "\\n")
            f.write(f"Output file: {output_path.name}\\n")
            f.write(f"Materials: {len(self.current_materials)}\\n")
            f.write(f"Segmentation shape: {segmentation.shape}\\n")
            f.write(f"Total segmented voxels: {np.sum(segmentation > 0)}\\n")
            f.write(f"Post-processing applied: dilation={self.export_config.get('dilation_size', 1)}, ")
            f.write(f"blur_sigma={self.export_config.get('gaussian_sigma', 1.0)}\\n\\n")
            
            f.write("Materials breakdown:\\n")
            for material_id, organelle in self.current_materials.items():
                voxel_count = np.sum(segmentation == material_id)
                f.write(f"  {material_id}: {organelle} - {voxel_count:,} voxels\\n")
    
    def _run_aive_macros(self, output_path):
        """
        Run AIVE ImageJ macros for final processing
        This is the Python equivalent of the ImageJ macros
        """
        logger.info("Running AIVE macro equivalents...")
        
        try:
            # Python implementation of Macro1: Split to binary stacks
            self._macro1_split_to_binary(output_path)
            
            # Python implementation of Macro1b: Apply blur
            self._macro1b_blur_models(output_path)
            
            logger.info("AIVE macro processing completed")
            
        except Exception as e:
            logger.warning(f"AIVE macro processing failed: {str(e)}")
            logger.warning("You may need to run ImageJ macros manually")
    
    def _macro1_split_to_binary(self, segmentation_path):
        """
        Python equivalent of Macro1_MIBmodelToBinaryStacks.ijm
        Splits multi-material image into separate binary stacks
        """
        logger.info("Running Macro1: Split to binary stacks")
        
        # Load segmentation
        segmentation = tifffile.imread(segmentation_path)
        
        # Create output directory
        output_dir = segmentation_path.parent / "binary_stacks"
        output_dir.mkdir(exist_ok=True)
        
        # Split each material
        unique_materials = np.unique(segmentation)
        unique_materials = unique_materials[unique_materials > 0]
        
        for material_id in unique_materials:
            # Create binary mask (0 or 255)
            binary = (segmentation == material_id).astype(np.uint8) * 255
            
            # Get organelle name
            organelle_name = self.current_materials.get(material_id, f"material_{material_id}")
            
            # Save binary stack
            output_file = output_dir / f"{organelle_name}.tif"
            tifffile.imwrite(output_file, binary)
            
            logger.info(f"Created binary stack: {output_file}")
    
    def _macro1b_blur_models(self, segmentation_path):
        """
        Python equivalent of Macro1b_BatchBLURTHEMIBMODELS.ijm
        Applies additional blur to binary stacks
        """
        logger.info("Running Macro1b: Blur binary models")
        
        binary_dir = segmentation_path.parent / "binary_stacks"
        if not binary_dir.exists():
            logger.warning("Binary stacks directory not found, skipping blur step")
            return
        
        blur_sigma = self.export_config.get('gaussian_sigma', 1.0)
        
        # Process each binary stack
        for binary_file in binary_dir.glob("*.tif"):
            logger.info(f"Blurring {binary_file.name}")
            
            # Load binary stack
            binary_stack = tifffile.imread(binary_file)
            
            # Apply Gaussian blur
            blurred = gaussian_filter(
                binary_stack.astype(np.float32), 
                sigma=blur_sigma
            )
            
            # Convert back to 8-bit
            blurred_8bit = (blurred * 255 / np.max(blurred)).astype(np.uint8)
            
            # Save blurred version
            blurred_file = binary_dir / f"{binary_file.stem}_blurred.tif"
            tifffile.imwrite(blurred_file, blurred_8bit)
    
    def export_single_organelle(self, mask, organelle_name, output_path):
        """
        Export single organelle mask
        
        Args:
            mask: 3D numpy array of segmentation mask
            organelle_name: Name of the organelle
            output_path: Output file path
        """
        logger.info(f"Exporting single organelle: {organelle_name}")
        
        # Apply post-processing
        processed = self._apply_single_organelle_postprocessing(mask)
        
        # Save
        output_path = Path(output_path)
        tifffile.imwrite(output_path, processed.astype(np.uint8))
        
        # Generate metadata
        metadata_file = output_path.parent / f"{output_path.stem}_metadata.txt"
        with open(metadata_file, 'w') as f:
            f.write(f"Organelle: {organelle_name}\\n")
            f.write(f"Shape: {processed.shape}\\n")
            f.write(f"Voxel count: {np.sum(processed > 0)}\\n")
            f.write(f"Max label: {np.max(processed)}\\n")
        
        logger.info(f"Single organelle export completed: {output_path}")
    
    def _apply_single_organelle_postprocessing(self, mask):
        """Apply post-processing to single organelle mask"""
        dilation_size = self.export_config.get('dilation_size', 1)
        blur_sigma = self.export_config.get('gaussian_sigma', 1.0)
        
        # Convert to binary
        binary = mask > 0
        
        # Apply dilation
        if dilation_size > 0:
            struct_elem = morphology.ball(dilation_size)
            binary = binary_dilation(binary, structure=struct_elem)
        
        # Apply blur and threshold back
        if blur_sigma > 0:
            blurred = gaussian_filter(binary.astype(np.float32), sigma=blur_sigma)
            # Threshold at 0.5 to get back to binary
            binary = blurred > 0.5
        
        return binary.astype(np.uint8) * 255
    
    def validate_export(self, output_path):
        """Validate exported segmentation"""
        logger.info("Validating export...")
        
        validation_results = {
            'file_exists': output_path.exists(),
            'file_size': output_path.stat().st_size if output_path.exists() else 0,
            'materials_found': 0,
            'shape': None,
            'total_voxels': 0
        }
        
        if validation_results['file_exists']:
            try:
                segmentation = tifffile.imread(output_path)
                validation_results['shape'] = segmentation.shape
                validation_results['materials_found'] = len(np.unique(segmentation)) - 1  # Exclude background
                validation_results['total_voxels'] = int(np.sum(segmentation > 0))
                
                logger.info("Export validation results:")
                for key, value in validation_results.items():
                    logger.info(f"  {key}: {value}")
                    
            except Exception as e:
                logger.error(f"Validation failed: {str(e)}")
                validation_results['error'] = str(e)
        
        return validation_results

def main():
    """Command line interface for export"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Export segmentation for AIVE pipeline')
    parser.add_argument('--segmentation', required=True, help='Input segmentation file')
    parser.add_argument('--output', required=True, help='Output path for AIVE format')
    parser.add_argument('--config', default='configs/default_config.yaml', help='Config file')
    
    args = parser.parse_args()
    
    # Load segmentation
    segmentation = tifffile.imread(args.segmentation)
    
    # Create exporter
    exporter = AIVEExporter(args.config)
    
    # For command line, assume simple single-material export
    exporter.export_single_organelle(segmentation, "unknown", args.output)
    
    # Validate
    validation = exporter.validate_export(Path(args.output))
    logger.info(f"Export completed with validation: {validation}")

if __name__ == "__main__":
    main()