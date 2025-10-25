#!/usr/bin/env python
"""
Quick test for E-72 (2 epochs only)
Tests synthetic combination with multiple languages
"""
import sys
import os

# Temporarily modify config to use 2 epochs
os.environ['QUICK_TEST'] = 'True'
os.environ['QUICK_TEST_EPOCHS'] = '2'

# Now import and run main
from main import main

if __name__ == "__main__":
    print("="*80)
    print("E-72 QUICK TEST (2 EPOCHS)")
    print("Testing: EmoDb + Multi-language Synthetic (EN+KO+CH+JP)")
    print("="*80)
    print()
    
    main(test_case="E-72", version="v1.3")
