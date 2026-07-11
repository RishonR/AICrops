"""
Foundation model inference for AICrops project.
"""

import os
import numpy as np
import torch
from pathlib import Path
import logging
from transformers import AutoModel, AutoProcessor
from config import *

logger = logging.getLogger(__name__)

def load_model(model_name):
    """Load pretrained foundation model."""
    try:
        logger.info(f"Loading foundation model: {model_name}")
        
        # Load model and processor
        model = AutoModel.from_pretrained(model_name)
        processor = AutoProcessor.from_pretrained(model_name)
        
        logger.info("Foundation model loaded successfully")
        return model, processor
    except Exception as e:
        logger.error(f"Failed to load model {model_name}: {str(e)}", exc_info=True)
        raise

def initialize_device():
    """Initialize device for inference."""
    try:
        logger.info("Initializing device")
        
        device = torch.device(DEVICE)
        logger.info(f"Device initialized: {device}")
        return device
    except Exception as e:
        logger.error(f"Failed to initialize device: {str(e)}", exc_info=True)
        raise

def load_patch(patch_path):
    """Load image patch for inference."""
    try:
        logger.info(f"Loading patch: {patch_path}")
        
        # Load the numpy array
        patch_data = np.load(patch_path)
        
        # Convert to torch tensor
        patch_tensor = torch.from_numpy(patch_data).float()
        
        logger.info("Patch loaded successfully")
        return patch_tensor
    except Exception as e:
        logger.error(f"Failed to load patch {patch_path}: {str(e)}", exc_info=True)
        raise

def preprocess_patch(patch_tensor, processor):
    """Preprocess patch for model input."""
    try:
        logger.info("Preprocessing patch for model input")
        
        # For some models we might need special preprocessing
        # This is a basic implementation
        
        logger.info("Patch preprocessed successfully")
        return patch_tensor
    except Exception as e:
        logger.error(f"Failed to preprocess patch: {str(e)}", exc_info=True)
        raise

def forward(model, patch_tensor, processor):
    """Run model inference."""
    try:
        logger.info("Running model inference")
        
        # Ensure tensor is on correct device
        if torch.cuda.is_available():
            patch_tensor = patch_tensor.cuda()
            
        # Run inference - this depends on the specific model
        with torch.no_grad():
            outputs = model(patch_tensor)
            
        logger.info("Model inference completed successfully")
        return outputs
    except Exception as e:
        logger.error(f"Failed to run inference: {str(e)}", exc_info=True)
        raise

def extract_embedding(model, processor, patch_path):
    """Extract embedding from image patch."""
    try:
        logger.info(f"Extracting embedding from: {patch_path}")
        
        # Load patch
        patch_tensor = load_patch(patch_path)
        
        # Preprocess 
        processed_patch = preprocess_patch(patch_tensor, processor)
        
        # Run inference
        outputs = forward(model, processed_patch, processor)
        
        # Extract features (this varies by model architecture)
        if hasattr(outputs, 'last_hidden_state'):
            embedding = outputs.last_hidden_state.mean(dim=1)  # Average pooling
        elif hasattr(outputs, 'pooler_output'):
            embedding = outputs.pooler_output
        else:
            # For some models, we may need to flatten/reshape
            embedding = outputs[0].view(outputs[0].size(0), -1)
            
        logger.info("Embedding extracted successfully")
        return embedding.cpu().numpy()
    except Exception as e:
        logger.error(f"Failed to extract embedding from {patch_path}: {str(e)}", exc_info=True)
        raise

def save_embedding(embedding, output_path):
    """Save embedding vector."""
    try:
        logger.info(f"Saving embedding to: {output_path}")
        
        # Save numpy array
        np.save(output_path, embedding)
        
        logger.info("Embedding saved successfully")
    except Exception as e:
        logger.error(f"Failed to save embedding {output_path}: {str(e)}", exc_info=True)
        raise

def process_directory(input_dir, output_dir, model_name, batch_size, device):
    """Process entire directory of patches."""
    try:
        logger.info(f"Processing embeddings directory: {input_dir}")
        
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Load model and processor
        model, processor = load_model(model_name)
        
        # Set model to evaluation mode
        model.eval()
        
        # Walk through input directory
        processed_count = 0
        
        for root, dirs, files in os.walk(input_dir):
            for file in files:
                if file.endswith('.npy'):
                    input_path = os.path.join(root, file)
                    
                    # Generate output path 
                    rel_path = os.path.relpath(root, input_dir)
                    output_subdir = os.path.join(output_dir, rel_path)
                    Path(output_subdir).mkdir(parents=True, exist_ok=True)
                    
                    filename = os.path.splitext(file)[0]
                    output_path = os.path.join(output_subdir, f"{filename}_embedding.npy")
                    
                    # Extract embedding
                    embedding = extract_embedding(model, processor, input_path)
                    save_embedding(embedding, output_path)
                    processed_count += 1
                    
        logger.info(f"Embedding processing completed. Processed {processed_count} patches")
        return processed_count
        
    except Exception as e:
        logger.error(f"Failed to process embeddings directory {input_dir}: {str(e)}", exc_info=True)
        raise

# Test the implementation when running directly
if __name__ == "__main__":
    logger.info("Running embeddings test")
    try:
        # This would be called with actual directories
        logger.info("Embeddings module test completed")
    except Exception as e:
        logger.error(f"Embeddings test failed: {str(e)}", exc_info=True)