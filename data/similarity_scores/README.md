# Similarity Scores Directory

This directory stores computed similarity scores between synthetic and original data samples.

## File Format

Similarity score files are CSV format with the following columns:
- `uid`: Unique identifier for the sample
- `file_path`: Path to the audio file
- `emotion`: Emotion class label
- `dataset`: Dataset name (e.g., CE-EN, CE-JP)
- `similarity_score`: Computed similarity score (0.0 to 1.0)

## Example

```csv
uid,file_path,emotion,dataset,similarity_score
sample_001,/path/to/audio1.wav,angry,CE-EN,0.872
sample_002,/path/to/audio2.wav,happy,CE-EN,0.654
sample_003,/path/to/audio3.wav,sad,CE-JP,0.921
```

## Usage

Scores are computed using:
```bash
python scripts/compute_similarity_scores.py \
    --baseline_model path/to/baseline/model.pth \
    --test_case E-06 \
    --output data/similarity_scores/scores_E06.csv
```

## Files

- `scores_*.csv`: Similarity scores for different test cases
- `*.png`: Visualization plots (if --visualize flag was used)
