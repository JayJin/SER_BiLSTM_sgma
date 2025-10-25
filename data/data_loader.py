"""
Data loading utilities for SHAP-based SER training
"""
import os
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import random
import torch
from torch.utils.data import Dataset, DataLoader
import gc


class SHAPValueLoader:
    """Load and manage SHAP values for different datasets and emotions"""
    
    def __init__(self, shap_csv_path: str):
        self.shap_df = pd.read_csv(shap_csv_path)
        self.shap_dict = self._build_shap_dict()
        
    def _build_shap_dict(self) -> Dict[str, Dict[str, np.ndarray]]:
        """Build nested dictionary: {dataset: {emotion: shap_values}}"""
        shap_dict = {}
        
        for _, row in self.shap_df.iterrows():
            dataset = row['dataset']
            emotion = row['emotion']
            
            # Extract SHAP values (39 features)
            shap_values = row.iloc[2:].values.astype(np.float32)
            
            if dataset not in shap_dict:
                shap_dict[dataset] = {}
            shap_dict[dataset][emotion] = shap_values
            
        return shap_dict
    
    def get_shap_values(self, dataset: str, emotion: str) -> np.ndarray:
        """Get SHAP values for specific dataset and emotion"""
        dataset_lower = dataset.lower()
        emotion_lower = emotion.lower()
        
        # Map synthetic datasets to real datasets for SHAP values
        if dataset_lower.startswith('ce-') or dataset_lower.startswith('cr-'):
            # Use emodb for CE (conversational emotion) or ravdess for CR
            dataset_lower = 'emodb' if dataset_lower.startswith('ce-') else 'ravdess'
        
        if dataset_lower not in self.shap_dict:
            raise ValueError(f"Dataset {dataset} not found in SHAP values")
        if emotion_lower not in self.shap_dict[dataset_lower]:
            raise ValueError(f"Emotion {emotion} not found for dataset {dataset}")
            
        return self.shap_dict[dataset_lower][emotion_lower]
    
    def get_dataset_shap_matrix(self, dataset: str, emotions: List[str]) -> np.ndarray:
        """Get SHAP matrix for dataset: shape (n_emotions, n_features)"""
        shap_matrix = []
        for emotion in emotions:
            shap_values = self.get_shap_values(dataset, emotion)
            shap_matrix.append(shap_values)
        return np.array(shap_matrix)


class FeatureLoader:
    """Load and manage MFCC features from different datasets"""
    
    def __init__(self, feature_base_path: str):
        self.feature_base_path = feature_base_path
        self.real_path = os.path.join(feature_base_path, "real")
        self.synthetic_path = os.path.join(feature_base_path, "synthetic")
        
    def load_dataset_split(self, dataset_name: str, split: str, 
                          is_synthetic: bool = False) -> Dict:
        """Load feature data for a specific dataset and split"""
        base_path = self.synthetic_path if is_synthetic else self.real_path
        
        # Normalize dataset name
        dataset_name = dataset_name.upper() if is_synthetic else dataset_name.lower()
        
        dataset_path = os.path.join(base_path, dataset_name, split)
        json_file = f"feature_{dataset_name}-{split}-full.json"
        npy_file = f"feature_{dataset_name}-{split}-full.npy"
        
        json_path = os.path.join(dataset_path, json_file)
        npy_path = os.path.join(dataset_path, npy_file)
        
        if not os.path.exists(json_path) or not os.path.exists(npy_path):
            raise FileNotFoundError(
                f"Feature files not found: {json_path} or {npy_path}"
            )
        
        # Load metadata
        with open(json_path, 'r') as f:
            metadata = json.load(f)
        
        # Load feature array
        features = np.load(npy_path)
        
        return {
            'metadata': metadata,
            'features': features,
            'samples': metadata['samples']
        }
    
    def sample_balanced_data(self, data: Dict, ratio: float, 
                            random_seed: int = 42) -> Tuple[List, np.ndarray]:
        """Sample data with emotion and actor balance"""
        samples = data['samples']
        features = data['features']
        
        # Group by emotion and actor (if actor exists, for synthetic data use emotion only)
        grouped = defaultdict(lambda: defaultdict(list))
        for i, sample in enumerate(samples):
            emotion = sample['class']
            actor = sample.get('actor', 'synthetic')  # Use 'synthetic' as default for synthetic data
            grouped[emotion][actor].append(i)
        
        # Calculate samples per emotion
        total_samples = len(samples)
        target_samples = int(total_samples * ratio)
        
        emotions = list(grouped.keys())
        samples_per_emotion = target_samples // len(emotions)
        
        # Sample balanced indices
        random.seed(random_seed)
        selected_indices = []
        
        for emotion in emotions:
            actors = list(grouped[emotion].keys())
            samples_per_actor = max(1, samples_per_emotion // len(actors))
            
            for actor in actors:
                indices = grouped[emotion][actor]
                n_samples = min(samples_per_actor, len(indices))
                selected = random.sample(indices, n_samples)
                selected_indices.extend(selected)
        
        # Ensure we don't exceed target
        if len(selected_indices) > target_samples:
            random.shuffle(selected_indices)
            selected_indices = selected_indices[:target_samples]
        
        # Extract selected samples and features
        selected_samples = [samples[i] for i in selected_indices]
        selected_features = features[selected_indices]
        
        return selected_samples, selected_features


class DatasetMixer:
    """Mix multiple datasets according to test configuration"""
    
    def __init__(self, feature_loader, random_seed=42):
        self.feature_loader = feature_loader
        self.random_seed = random_seed
    
    def mix_datasets(self, test_config: Dict, split: str = 'train', 
                     use_chunked: bool = False, chunk_size: int = 1000) -> Tuple[List, np.ndarray]:
        """
        Mix datasets according to test configuration
        
        Args:
            test_config: Test configuration with real and synthetic data
            split: Data split (train/val/test)
            use_chunked: Use chunked loading for large datasets (saves memory)
            chunk_size: Size of each chunk when use_chunked=True
        """
        if use_chunked:
            return self._mix_datasets_chunked(test_config, split, chunk_size)
        else:
            return self._mix_datasets_standard(test_config, split)
    
    def _mix_datasets_standard(self, test_config: Dict, split: str = 'train') -> Tuple[List, np.ndarray]:
        """Standard mixing (load all data at once)"""
        all_samples = []
        all_features = []
        
        # Process real data
        real_dataset, real_ratio = test_config['real']
        if real_ratio > 0:
            real_data = self.feature_loader.load_dataset_split(
                real_dataset, split, is_synthetic=False
            )
            samples, features = self.feature_loader.sample_balanced_data(
                real_data, real_ratio, self.random_seed
            )
            all_samples.extend(samples)
            all_features.append(features)
        
        # Process synthetic data
        syn_data = test_config['syn']
        if isinstance(syn_data[0], str):
            # Single synthetic dataset
            syn_dataset, syn_ratio = syn_data
            if syn_ratio > 0:
                syn_data_loaded = self.feature_loader.load_dataset_split(
                    syn_dataset, split, is_synthetic=True
                )
                samples, features = self.feature_loader.sample_balanced_data(
                    syn_data_loaded, syn_ratio, self.random_seed
                )
                all_samples.extend(samples)
                all_features.append(features)
        else:
            # Multiple synthetic datasets
            for syn_dataset, syn_ratio in syn_data:
                if syn_ratio > 0:
                    syn_data_loaded = self.feature_loader.load_dataset_split(
                        syn_dataset, split, is_synthetic=True
                    )
                    samples, features = self.feature_loader.sample_balanced_data(
                        syn_data_loaded, syn_ratio, self.random_seed
                    )
                    all_samples.extend(samples)
                    all_features.append(features)
        
        # Concatenate all features with padding/truncation if necessary
        if len(all_features) > 1:
            # Ensure all features are 3D (batch, seq_len, features)
            features_3d = []
            for feat in all_features:
                if feat.ndim == 2:
                    # Add sequence dimension: (batch, features) -> (batch, 1, features)
                    feat = np.expand_dims(feat, axis=1)
                features_3d.append(feat)
            
            # Find max sequence length with a reasonable limit to save memory
            MAX_SEQ_LEN = 500  # Limit to prevent excessive memory usage
            max_seq_len = min(MAX_SEQ_LEN, max(feat.shape[1] for feat in features_3d))
            
            print(f"  [DatasetMixer] Padding/truncating to max_seq_len={max_seq_len}")
            
            # Pad or truncate all features to same length
            padded_features = []
            for i, feat in enumerate(features_3d):
                current_len = feat.shape[1]
                if current_len < max_seq_len:
                    # Pad with zeros
                    pad_width = ((0, 0), (0, max_seq_len - current_len), (0, 0))
                    feat_padded = np.pad(feat, pad_width, mode='constant', constant_values=0)
                    padded_features.append(feat_padded)
                elif current_len > max_seq_len:
                    # Truncate
                    padded_features.append(feat[:, :max_seq_len, :])
                else:
                    padded_features.append(feat)
                
                # Progress indicator for large datasets
                if (i + 1) % 5 == 0 or i == len(features_3d) - 1:
                    print(f"    Processed {i+1}/{len(features_3d)} feature arrays")
            
            print(f"  [DatasetMixer] Concatenating {len(padded_features)} arrays...")
            mixed_features = np.concatenate(padded_features, axis=0)
            print(f"  [DatasetMixer] Final shape: {mixed_features.shape}")
        else:
            mixed_features = all_features[0] if all_features else np.array([])
        
        # Shuffle
        indices = list(range(len(all_samples)))
        random.seed(self.random_seed)
        random.shuffle(indices)
        
        all_samples = [all_samples[i] for i in indices]
        mixed_features = mixed_features[indices]
        
        return all_samples, mixed_features
    
    def _mix_datasets_chunked(self, test_config: Dict, split: str = 'train', 
                              chunk_size: int = 1000) -> Tuple[List, np.ndarray]:
        """
        Mix datasets using chunked approach to save memory
        Processes data in smaller batches to avoid loading everything at once
        """
        print(f"\n[ChunkedMixer] Processing {split} split with chunk_size={chunk_size}...")
        
        MAX_SEQ_LEN = 500
        all_chunk_samples = []
        all_chunk_features = []
        
        # Helper function to load and chunk a dataset
        def load_dataset_chunked(dataset_name: str, is_synthetic: bool, ratio: float):
            print(f"  Loading {dataset_name} ({'synthetic' if is_synthetic else 'real'}, ratio={ratio})...")
            
            # Load full dataset
            data = self.feature_loader.load_dataset_split(
                dataset_name, split, is_synthetic=is_synthetic
            )
            
            # Sample balanced data
            samples, features = self.feature_loader.sample_balanced_data(
                data, ratio, self.random_seed
            )
            
            # Ensure 3D
            if features.ndim == 2:
                features = np.expand_dims(features, axis=1)
            
            # Normalize sequence length
            current_len = features.shape[1]
            if current_len > MAX_SEQ_LEN:
                features = features[:, :MAX_SEQ_LEN, :]
            elif current_len < MAX_SEQ_LEN:
                pad_width = ((0, 0), (0, MAX_SEQ_LEN - current_len), (0, 0))
                features = np.pad(features, pad_width, mode='constant', constant_values=0)
            
            # Split into chunks
            num_samples = len(samples)
            for i in range(0, num_samples, chunk_size):
                end_idx = min(i + chunk_size, num_samples)
                chunk_samples = samples[i:end_idx]
                chunk_features = features[i:end_idx]
                all_chunk_samples.append(chunk_samples)
                all_chunk_features.append(chunk_features)
            
            print(f"    Loaded {num_samples} samples in {len(range(0, num_samples, chunk_size))} chunks")
            
            # Clean up to free memory
            del data, samples, features
            gc.collect()
        
        # Process real data
        real_dataset, real_ratio = test_config['real']
        if real_ratio > 0:
            load_dataset_chunked(real_dataset, is_synthetic=False, ratio=real_ratio)
        
        # Process synthetic data
        syn_data = test_config['syn']
        if isinstance(syn_data[0], str):
            # Single synthetic dataset
            syn_dataset, syn_ratio = syn_data
            if syn_ratio > 0:
                load_dataset_chunked(syn_dataset, is_synthetic=True, ratio=syn_ratio)
        else:
            # Multiple synthetic datasets
            for syn_dataset, syn_ratio in syn_data:
                if syn_ratio > 0:
                    load_dataset_chunked(syn_dataset, is_synthetic=True, ratio=syn_ratio)
        
        # Combine all chunks
        print(f"\n  Combining {len(all_chunk_features)} chunks...")
        all_samples = []
        for chunk_list in all_chunk_samples:
            all_samples.extend(chunk_list)
        
        # Concatenate features (already normalized to same shape)
        mixed_features = np.concatenate(all_chunk_features, axis=0)
        print(f"  Final shape: {mixed_features.shape}, Total samples: {len(all_samples)}")
        
        # Shuffle
        indices = list(range(len(all_samples)))
        random.seed(self.random_seed)
        random.shuffle(indices)
        
        all_samples = [all_samples[i] for i in indices]
        mixed_features = mixed_features[indices]
        
        # Final cleanup
        del all_chunk_samples, all_chunk_features
        gc.collect()
        
        return all_samples, mixed_features


class SERDataset(Dataset):
    """PyTorch Dataset for SER with SHAP values"""
    
    def __init__(self, samples: List[Dict], features: np.ndarray, 
                 shap_loader: SHAPValueLoader, emotion_to_id: Dict[str, int]):
        self.samples = samples
        self.features = features
        self.shap_loader = shap_loader
        self.emotion_to_id = emotion_to_id
        
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        feature = self.features[idx]
        
        # Get labels
        emotion = sample['class']
        emotion_id = self.emotion_to_id[emotion]
        
        # Get SHAP values for this sample's dataset and emotion
        # Use fallback for dataset if key is missing (shouldn't happen, but defensive coding)
        dataset = sample.get('dataset', 'unknown')
        if dataset == 'unknown':
            # Try to infer dataset from file_path or use a default
            file_path = sample.get('file_path', '')
            if 'emodb' in file_path.lower():
                dataset = 'emodb'
            elif 'ravdess' in file_path.lower():
                dataset = 'ravdess'
            elif 'CE-EN' in file_path or 'CE/EN' in file_path:
                dataset = 'CE-EN'
            elif 'CE-JP' in file_path or 'CE/JP' in file_path:
                dataset = 'CE-JP'
            else:
                # Last resort: use first emotion as dataset (for SHAP lookup)
                print(f"[WARNING] Could not determine dataset for sample {idx}: {sample.keys()}")
                dataset = 'emodb'  # Default fallback
        
        shap_values = self.shap_loader.get_shap_values(dataset, emotion)
        
        return {
            'feature': torch.FloatTensor(feature),
            'label': torch.LongTensor([emotion_id])[0],
            'shap_values': torch.FloatTensor(shap_values),
            'dataset': dataset,
            'emotion': emotion
        }


def create_dataloaders(test_config: Dict, config, shap_loader: SHAPValueLoader,
                      batch_size: int = 32, use_chunked: bool = False,
                      chunk_size: int = 1000, num_workers: int = 4,
                      pin_memory: bool = True) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, val, test dataloaders for a test configuration
    
    Args:
        test_config: Test configuration dictionary
        config: Experiment configuration
        shap_loader: SHAP value loader
        batch_size: Batch size for dataloaders
        use_chunked: Use chunked loading for large datasets (saves memory)
        chunk_size: Size of each chunk when use_chunked=True
        num_workers: Number of worker processes for data loading
        pin_memory: Whether to pin memory for faster GPU transfer
    """
    feature_loader = FeatureLoader(config.data.feature_base_path)
    mixer = DatasetMixer(feature_loader, config.training.random_seed)
    
    # Mix datasets for each split
    print(f"\n[Data Loading] use_chunked={use_chunked}, chunk_size={chunk_size}")
    train_samples, train_features = mixer.mix_datasets(test_config, 'train', 
                                                       use_chunked=use_chunked, 
                                                       chunk_size=chunk_size)
    val_samples, val_features = mixer.mix_datasets(test_config, 'val',
                                                   use_chunked=use_chunked,
                                                   chunk_size=chunk_size)
    test_samples, test_features = mixer.mix_datasets(test_config, 'test',
                                                     use_chunked=use_chunked,
                                                     chunk_size=chunk_size)
    
    # Create datasets
    train_dataset = SERDataset(train_samples, train_features, 
                              shap_loader, config.data.emotion_to_id)
    val_dataset = SERDataset(val_samples, val_features, 
                            shap_loader, config.data.emotion_to_id)
    test_dataset = SERDataset(test_samples, test_features, 
                             shap_loader, config.data.emotion_to_id)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                             shuffle=True, num_workers=num_workers, 
                             pin_memory=pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                           shuffle=False, num_workers=num_workers, 
                           pin_memory=pin_memory)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, 
                            shuffle=False, num_workers=num_workers, 
                            pin_memory=pin_memory)
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Test data loading
    from configs.configs import get_config
    
    config = get_config("v1.0")
    shap_loader = SHAPValueLoader(config.data.shap_csv_path)
    
    # Test SHAP loading
    shap_vals = shap_loader.get_shap_values("ravdess", "happy")
    print(f"SHAP values shape: {shap_vals.shape}")
    print(f"SHAP values: {shap_vals[:5]}")
    
    # Test feature loading
    feature_loader = FeatureLoader(config.data.feature_base_path)
    data = feature_loader.load_dataset_split("ravdess", "train", is_synthetic=False)
    print(f"\nLoaded {len(data['samples'])} samples")
    print(f"Feature shape: {data['features'].shape}")
