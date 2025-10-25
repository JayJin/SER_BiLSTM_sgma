"""
Memory-efficient data loading for large datasets like E-72
Uses chunked loading and processing to avoid memory overflow
"""
import numpy as np
from typing import List, Dict, Tuple
import gc

class ChunkedDatasetMixer:
    """
    Mix datasets in chunks to avoid loading all data into memory at once
    """
    
    def __init__(self, feature_loader, chunk_size=1000):
        self.feature_loader = feature_loader
        self.chunk_size = chunk_size
        self.random_seed = 42
        
    def load_dataset_in_chunks(self, dataset_name: str, split: str, 
                               is_synthetic: bool, ratio: float):
        """
        Load dataset and return iterator of chunks
        """
        # Load full metadata first (lightweight)
        data = self.feature_loader.load_dataset_split(
            dataset_name, split, is_synthetic=is_synthetic
        )
        
        # Sample balanced data
        samples, features = self.feature_loader.sample_balanced_data(
            data, ratio, self.random_seed
        )
        
        # Split into chunks
        num_samples = len(samples)
        chunks = []
        
        for i in range(0, num_samples, self.chunk_size):
            end_idx = min(i + self.chunk_size, num_samples)
            chunk_samples = samples[i:end_idx]
            chunk_features = features[i:end_idx]
            chunks.append((chunk_samples, chunk_features))
            
        return chunks
    
    def mix_datasets_chunked(self, test_config: Dict, split: str = 'train',
                            max_seq_len: int = 500) -> Tuple[List, np.ndarray]:
        """
        Mix datasets using chunked approach to save memory
        """
        print(f"\n[ChunkedMixer] Processing {split} split...")
        
        all_chunks = []
        
        # Process real data
        real_dataset, real_ratio = test_config['real']
        if real_ratio > 0:
            print(f"  Loading {real_dataset} (real, ratio={real_ratio})...")
            chunks = self.load_dataset_in_chunks(
                real_dataset, split, is_synthetic=False, ratio=real_ratio
            )
            all_chunks.extend(chunks)
            print(f"    Loaded {len(chunks)} chunks")
        
        # Process synthetic data
        syn_data = test_config['syn']
        if not isinstance(syn_data[0], list):
            syn_data = [syn_data]
        
        for syn_dataset, syn_ratio in syn_data:
            if syn_ratio > 0:
                print(f"  Loading {syn_dataset} (synthetic, ratio={syn_ratio})...")
                chunks = self.load_dataset_in_chunks(
                    syn_dataset, split, is_synthetic=True, ratio=syn_ratio
                )
                all_chunks.extend(chunks)
                print(f"    Loaded {len(chunks)} chunks")
                
                # Force garbage collection
                gc.collect()
        
        # Process chunks one by one to normalize sequence length
        print(f"\n  Processing {len(all_chunks)} chunks...")
        processed_samples = []
        processed_features = []
        
        for idx, (chunk_samples, chunk_features) in enumerate(all_chunks):
            # Ensure 3D
            if chunk_features.ndim == 2:
                chunk_features = np.expand_dims(chunk_features, axis=1)
            
            # Truncate/pad to max_seq_len
            current_len = chunk_features.shape[1]
            if current_len > max_seq_len:
                chunk_features = chunk_features[:, :max_seq_len, :]
            elif current_len < max_seq_len:
                pad_width = ((0, 0), (0, max_seq_len - current_len), (0, 0))
                chunk_features = np.pad(chunk_features, pad_width, 
                                       mode='constant', constant_values=0)
            
            processed_samples.extend(chunk_samples)
            processed_features.append(chunk_features)
            
            if (idx + 1) % 5 == 0:
                print(f"    Processed {idx+1}/{len(all_chunks)} chunks")
        
        # Final concatenation (still needed but done on pre-processed chunks)
        print(f"  Final concatenation of {len(processed_features)} chunks...")
        mixed_features = np.concatenate(processed_features, axis=0)
        
        print(f"  Final shape: {mixed_features.shape}")
        print(f"  Total samples: {len(processed_samples)}")
        
        # Shuffle
        import random
        indices = list(range(len(processed_samples)))
        random.seed(self.random_seed)
        random.shuffle(indices)
        
        processed_samples = [processed_samples[i] for i in indices]
        mixed_features = mixed_features[indices]
        
        # Final cleanup
        gc.collect()
        
        return processed_samples, mixed_features
