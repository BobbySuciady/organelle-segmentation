#!/usr/bin/env python3
"""
AIVE Partial Organelle Segmentation Pipeline
Main script to run the complete segmentation workflow
"""

import argparse
import os
import sys
import logging
from pathlib import Path

# Add src directory to Python path
src_dir = Path(__file__).parent / "src"
sys.path.insert(0, str(src_dir))

from src.ai_models_simplified import SimplifiedOrganelleSegmentationPipeline
from src.napari_interface import OrganelleEditor
from src.aive_exporter import AIVEExporter
import yaml
import tifffile

def setup_logging(verbose=False):
    """Set up logging configuration"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('segmentation_pipeline.log'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)

def load_config(config_path="configs/default_config.yaml"):
    """Load configuration from YAML file"""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except FileNotFoundError:
        print(f"Warning: Config file {config_path} not found. Using default settings.")
        return {
            'organelles': {
                'nucleus': {'material_id': 1, 'color': '#FF0000', 'ai_model': 'empanada', 'confidence_threshold': 0.7},
                'lipid_droplets': {'material_id': 2, 'color': '#FFFF00', 'ai_model': 'empanada', 'confidence_threshold': 0.7},
                'mitochondria': {'material_id': 3, 'color': '#00FF00', 'ai_model': 'empanada', 'confidence_threshold': 0.7}
            }
        }

def main():
    parser = argparse.ArgumentParser(description='AIVE Partial Organelle Segmentation Pipeline')
    parser.add_argument('--input', '-i', required=True, help='Input FIB-SEM .tif file')
    parser.add_argument('--output', '-o', help='Output directory (default: auto-generated)')
    parser.add_argument('--config', '-c', default='configs/default_config.yaml', 
                       help='Configuration file path')
    parser.add_argument('--no-interactive', action='store_true', 
                       help='Skip interactive napari editing')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose logging')
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging(args.verbose)
    logger.info("Starting AIVE Partial Organelle Segmentation Pipeline")
    
    # Validate input file
    if not os.path.exists(args.input):
        logger.error(f"Input file not found: {args.input}")
        sys.exit(1)
    
    # Setup output directory
    if args.output:
        output_dir = args.output
    else:
        input_name = Path(args.input).stem
        output_dir = f"{input_name}_segmentation_results"
    
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"Output directory: {output_dir}")
    
    # Load configuration
    config = load_config(args.config)
    logger.info(f"Loaded configuration from: {args.config}")
    
    try:
        # Step 1: AI Segmentation with EMPANADA models
        logger.info("Step 1: Running EMPANADA AI segmentation...")
        segmentation_pipeline = SimplifiedOrganelleSegmentationPipeline(config)
        
        # Load the raw FIB-SEM data (no preprocessing)
        logger.info(f"Loading input file: {args.input}")
        
        # Load image stack
        image_stack = tifffile.imread(args.input)
        
        # Run AI segmentation
        ai_results = segmentation_pipeline.segment_all_available(image_stack)
        
        if not ai_results:
            logger.error("AI segmentation failed - no results generated")
            sys.exit(1)
            
        # Log AI detection summary
        for organelle_type, mask in ai_results.items():
            if mask is not None:
                unique_labels = len(set(mask.flatten())) - 1  # subtract background
                total_pixels = (mask > 0).sum()
                logger.info(f"{organelle_type.title()}: {unique_labels} objects, {total_pixels} pixels")
            else:
                logger.warning(f"{organelle_type.title()}: No detections")
        
        # Step 2: Interactive napari editing (unless skipped)
        if not args.no_interactive:
            logger.info("Step 2: Opening napari for interactive editing...")
            
            # Launch napari with AI results
            napari_interface = OrganelleEditor(args.config)
            napari_interface.launch_editor(image_stack, ai_predictions=ai_results)
            
            # Run napari - this will block until user closes napari
            import napari
            napari.run()
            
            # For now, just use the AI results (user can save from napari interface)
            logger.info("Interactive editing completed")
            final_results = ai_results
        else:
            logger.info("Skipping interactive editing (--no-interactive specified)")
            final_results = ai_results
        
        # Step 3: Export for AIVE
        logger.info("Step 3: Exporting AIVE-compatible results...")
        exporter = AIVEExporter(config)
        
        # Export the final segmentation
        aive_output_path = os.path.join(output_dir, "final_segmentation_aive.tif")
        exporter.export_for_aive(final_results, aive_output_path)
        logger.info(f"AIVE-compatible segmentation saved: {aive_output_path}")
        
        # Save individual masks for debugging/analysis
        masks_dir = os.path.join(output_dir, "ai_predictions")
        os.makedirs(masks_dir, exist_ok=True)
        
        for organelle_type, mask in final_results.items():
            if mask is not None:
                mask_path = os.path.join(masks_dir, f"{organelle_type}_mask.tif")
                exporter.save_mask(mask, mask_path)
                logger.info(f"Individual mask saved: {mask_path}")
        
        # Generate processing summary
        summary_path = os.path.join(output_dir, "pipeline_summary.txt")
        with open(summary_path, 'w') as f:
            f.write("AIVE Partial Organelle Segmentation Pipeline - Processing Summary\n")
            f.write("="*60 + "\n\n")
            f.write(f"Input file: {args.input}\n")
            f.write(f"Output directory: {output_dir}\n")
            f.write(f"Interactive editing: {'Yes' if not args.no_interactive else 'No'}\n\n")
            
            f.write("AI Detection Results:\n")
            for organelle_type, mask in final_results.items():
                if mask is not None:
                    unique_labels = len(set(mask.flatten())) - 1
                    total_pixels = (mask > 0).sum()
                    coverage = (total_pixels / mask.size) * 100
                    f.write(f"  {organelle_type.title()}:\n")
                    f.write(f"    - Objects detected: {unique_labels}\n")
                    f.write(f"    - Total pixels: {total_pixels}\n")
                    f.write(f"    - Coverage: {coverage:.2f}%\n")
                else:
                    f.write(f"  {organelle_type.title()}: No detections\n")
            
            f.write(f"\nProcessing completed successfully!\n")
            f.write(f"Use '{aive_output_path}' in your AIVE 3D reconstruction pipeline.\n")
        
        logger.info(f"Processing summary saved: {summary_path}")
        logger.info("Pipeline completed successfully!")
        logger.info(f"Next step: Use '{aive_output_path}' in your AIVE 3D reconstruction pipeline")
        
    except Exception as e:
        logger.error(f"Pipeline failed with error: {str(e)}")
        if args.verbose:
            import traceback
            logger.error(traceback.format_exc())
        sys.exit(1)

if __name__ == "__main__":
    main()