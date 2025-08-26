"""
AI segmentation models for organelle detection in FIB-SEM images
Uses EMPANADA models only
"""

import numpy as np
import logging
from pathlib import Path
import yaml

# Import AI libraries
try:
    import empanada
    from empanada.inference import engines
    EMPANADA_AVAILABLE = True
    print("EMPANADA available")
except ImportError:
    EMPANADA_AVAILABLE = False
    print("EMPANADA not available. Install with: pip install empanada-napari")
    raise ImportError("EMPANADA is required for this pipeline. Install with: pip install empanada-napari")

from skimage import measure

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EMPANADASegmenter:
    """EMPANADA-based segmentation using real exported pre-trained models"""
    
    def __init__(self, config, organelle_type='mitochondria'):
        self.config = config
        self.organelle_type = organelle_type
        self.model = None
        self.confidence_threshold = config.get('confidence_threshold', 0.7)
        
        # Map organelle types to exported model files and proper confidence thresholds
        self.model_mapping = {
            'mitochondria': {
                'file': 'MitoNet_v1_quantized.pth',
                'sigmoid_threshold': 0.7,  # 70% confidence
                'name': 'MitoNet_v1'
            },
            'nucleus': {
                'file': 'NucleoNet_base_v1_quantized.pth',
                'sigmoid_threshold': 0.7,  # 70% confidence  
                'name': 'NucleoNet_base_v1'
            },
            'lipid_droplets': {
                'file': 'DropNet_base_v1_quantized.pth',
                'sigmoid_threshold': 0.7,  # 70% confidence
                'name': 'DropNet_base_v1'
            }
        }
        
        self._initialize_model()
    
    def _initialize_model(self):
        """Load the actual exported EMPANADA model"""
        if not EMPANADA_AVAILABLE:
            raise ImportError("EMPANADA is required but not available")
        
        model_info = self.model_mapping.get(self.organelle_type)
        if not model_info:
            raise ValueError(f"No EMPANADA model available for {self.organelle_type}")
        
        model_path = model_info['file']
        self.model_name = model_info['name']
        self.sigmoid_threshold = model_info['sigmoid_threshold']
        
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"EMPANADA model not found: {model_path}\\n"
                f"Please export {self.model_name} from napari empanada plugin first."
            )
        
        try:
            # Load the quantized model
            import torch
            self.model = torch.load(model_path, map_location='cpu', weights_only=False)
            self.model.eval()
            
            logger.info(f"Loaded EMPANADA model: {self.model_name} from {model_path}")
            
        except Exception as e:
            raise RuntimeError(f"Failed to load EMPANADA model {model_path}: {str(e)}")
    
    def segment(self, image_stack, return_confidence=False):
        """Segment organelles using EMPANADA models"""
        if self.model is None:
            raise RuntimeError("EMPANADA model not initialized")
        
        logger.info(f"Running EMPANADA {self.model_name} on {len(image_stack)} slices...")
        
        try:
            results = []
            confidence_maps = []
            
            # Process each slice
            for i, slice_img in enumerate(image_stack):
                # Prepare input tensor with z-score normalization (like napari plugin)
                mean_val = np.mean(slice_img)
                std_val = np.std(slice_img)
                if std_val > 0:
                    normalized_img = (slice_img.astype(np.float32) - mean_val) / std_val
                else:
                    normalized_img = slice_img.astype(np.float32)
                
                # Convert to torch tensor and add batch/channel dimensions
                import torch
                input_tensor = torch.from_numpy(normalized_img).unsqueeze(0).unsqueeze(0).float()
                
                # Run inference
                with torch.no_grad():
                    outputs = self.model(input_tensor)
                    
                    # Handle different output formats from EMPANADA models
                    if isinstance(outputs, dict):
                        # EMPANADA models return dict with 'sem_seg' key
                        if 'sem_seg' in outputs:
                            semantic_logits = outputs['sem_seg']
                        elif 'semantic' in outputs:
                            semantic_logits = outputs['semantic']
                        else:
                            # Try the first value in the dict
                            semantic_logits = list(outputs.values())[0]
                    elif isinstance(outputs, (list, tuple)):
                        semantic_logits = outputs[0]  # semantic segmentation
                    else:
                        semantic_logits = outputs
                    
                    # Convert logits to probabilities using sigmoid
                    logits_np = semantic_logits.squeeze().cpu().numpy()
                    sigmoid_probs = 1 / (1 + np.exp(-logits_np))
                    
                    # Apply threshold to get binary mask
                    binary_mask = sigmoid_probs > self.sigmoid_threshold
                    
                    # Create instance segmentation using connected components
                    if np.sum(binary_mask) > 0:
                        instances = measure.label(binary_mask)
                    else:
                        instances = np.zeros_like(binary_mask, dtype=np.uint16)
                    
                    results.append(instances.astype(np.uint16))
                    confidence_maps.append(sigmoid_probs.astype(np.float32))
            
            segmentation_3d = np.stack(results, axis=0)
            total_objects = np.max(segmentation_3d)
            
            logger.info(f"EMPANADA {self.model_name} completed: found {total_objects} objects")
            
            if return_confidence:
                confidence_3d = np.stack(confidence_maps, axis=0)
                return segmentation_3d, confidence_3d
            else:
                return segmentation_3d
                
        except Exception as e:
            logger.error(f"EMPANADA {self.model_name} segmentation failed: {str(e)}")
            raise RuntimeError(f"EMPANADA segmentation failed: {str(e)}")

class SimplifiedOrganelleSegmentationPipeline:
    """Pipeline using EMPANADA models only"""
    
    def __init__(self, config_input="configs/default_config.yaml"):
        # Accept either config dict or config file path
        if isinstance(config_input, dict):
            self.config = config_input
        else:
            with open(config_input, 'r') as f:
                self.config = yaml.safe_load(f)
        
        self.segmenters = {}
        self._initialize_segmenters()
    
    def _initialize_segmenters(self):
        """Initialize EMPANADA segmentation models"""
        organelle_config = self.config.get('organelles', {})
        
        for organelle, config in organelle_config.items():
            model_type = config.get('ai_model', 'empanada')
            
            if model_type != 'empanada':
                logger.warning(f"Only EMPANADA models supported. Skipping {organelle} with model_type: {model_type}")
                continue
                
            try:
                if EMPANADA_AVAILABLE:
                    self.segmenters[organelle] = EMPANADASegmenter(config, organelle)
                    logger.info(f"Initialized EMPANADA segmenter for: {organelle}")
                else:
                    raise ImportError("EMPANADA not available")
                    
            except Exception as e:
                logger.error(f"Failed to initialize {organelle} segmenter: {str(e)}")
                # Don't create fallback - just skip this organelle
                
        if not self.segmenters:
            raise RuntimeError("No segmenters could be initialized. Check EMPANADA installation and model files.")
    
    def segment_organelle(self, image_stack, organelle_type):
        """Segment specific organelle type"""
        if organelle_type not in self.segmenters:
            raise ValueError(f"No segmenter available for {organelle_type}")
        
        return self.segmenters[organelle_type].segment(image_stack)
    
    def segment_all_available(self, image_stack):
        """Run all available EMPANADA segmentation models"""
        logger.info(f"Running segmentation on {len(self.segmenters)} organelle types...")
        
        results = {}
        for organelle_type, segmenter in self.segmenters.items():
            try:
                logger.info(f"Segmenting {organelle_type}...")
                mask = segmenter.segment(image_stack)
                results[organelle_type] = mask
                
                # Log detection summary
                unique_labels = len(np.unique(mask)) - 1  # subtract background
                total_pixels = np.sum(mask > 0)
                logger.info(f"{organelle_type}: {unique_labels} objects, {total_pixels} pixels")
                
            except Exception as e:
                logger.error(f"Failed to segment {organelle_type}: {str(e)}")
                results[organelle_type] = None
        
        return results
    
    def validate_segmentation(self, segmentation_dict, image_stack):
        """Validate segmentation results"""
        validation_results = {}
        
        for organelle, mask in segmentation_dict.items():
            if mask is None:
                validation_results[organelle] = {'status': 'failed', 'message': 'Segmentation failed'}
                continue
            
            # Basic validation
            num_objects = np.max(mask)
            total_pixels = np.sum(mask > 0)
            coverage = total_pixels / mask.size * 100
            
            validation_results[organelle] = {
                'status': 'success',
                'num_objects': int(num_objects),
                'total_pixels': int(total_pixels),
                'coverage_percent': float(coverage)
            }
        
        return validation_results

def main():
    """Command line test"""
    import argparse
    import tifffile
    
    parser = argparse.ArgumentParser(description='Test EMPANADA organelle segmentation')
    parser.add_argument('--input', required=True, help='Input FIB-SEM stack')
    parser.add_argument('--config', default='configs/default_config.yaml', help='Config file')
    
    args = parser.parse_args()
    
    # Load image
    image_stack = tifffile.imread(args.input)
    logger.info(f"Loaded image stack: {image_stack.shape}")
    
    # Run segmentation
    pipeline = SimplifiedOrganelleSegmentationPipeline(args.config)
    results = pipeline.segment_all_available(image_stack)
    
    # Show results
    for organelle, mask in results.items():
        if mask is not None:
            print(f"{organelle}: {np.max(mask)} objects detected")
        else:
            print(f"{organelle}: segmentation failed")

if __name__ == "__main__":
    main()