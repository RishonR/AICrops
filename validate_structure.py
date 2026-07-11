#!/usr/bin/env python3
"""
Validation script to verify AICrops project structure.
"""

import os
import sys
import importlib

def check_module_imports():
    """Check that all modules can be imported."""
    print("Checking module imports...")
    
    # List of modules to check
    modules_to_check = [
        'config',
        'src.satellite', 
        'src.preprocessing',
        'src.embeddings',
        'src.finance',
        'src.weather', 
        'src.dataset',
        'src.model',
        'src.evaluation',
        'src.utils'
    ]
    
    success_count = 0
    for module in modules_to_check:
        try:
            importlib.import_module(module)
            print(f"✓ {module} - OK")
            success_count += 1
        except Exception as e:
            print(f"✗ {module} - FAILED: {e}")
            
    print(f"\nImport check complete: {success_count}/{len(modules_to_check)} modules imported successfully")
    return success_count == len(modules_to_check)

def check_directories():
    """Check that all required directories exist."""
    print("\nChecking directory structure...")
    
    # Get the current working directory
    current_dir = os.getcwd()
    
    required_dirs = [
        f'{current_dir}/data',
        f'{current_dir}/data/raw', 
        f'{current_dir}/data/sentinel',
        f'{current_dir}/data/patches',
        f'{current_dir}/data/embeddings',
        f'{current_dir}/data/finance',
        f'{current_dir}/data/weather',
        f'{current_dir}/data/processed',
        f'{current_dir}/data/metadata',
        f'{current_dir}/data/cache',
        f'{current_dir}/models',
        f'{current_dir}/results',
        f'{current_dir}/figures',
        f'{current_dir}/paper',
        f'{current_dir}/docs', 
        f'{current_dir}/notebooks',
        f'{current_dir}/tests',
        f'{current_dir}/logs',
        f'{current_dir}/checkpoints',
        f'{current_dir}/experiments',
        f'{current_dir}/benchmarks',
        f'{current_dir}/temp'
    ]
    
    success_count = 0
    for directory in required_dirs:
        try:
            if os.path.exists(directory):
                print(f"✓ {directory} - Exists")
                success_count += 1
            else:
                print(f"✗ {directory} - Missing")
        except Exception as e:
            print(f"✗ {directory} - Error: {e}")
            
    print(f"\nDirectory check complete: {success_count}/{len(required_dirs)} directories exist")
    return success_count == len(required_dirs)

def check_files():
    """Check that key files exist."""
    print("\nChecking key files...")
    
    # Get the current working directory
    current_dir = os.getcwd()
    
    required_files = [
        f'{current_dir}/config.py',
        f'{current_dir}/pipeline.py',
        f'{current_dir}/requirements.txt',
        f'{current_dir}/README.md'
    ]
    
    success_count = 0
    for file in required_files:
        try:
            if os.path.exists(file) and os.path.isfile(file):
                print(f"✓ {file} - Exists")
                success_count += 1
            else:
                print(f"✗ {file} - Missing or not a file")
        except Exception as e:
            print(f"✗ {file} - Error: {e}")
            
    print(f"\nFile check complete: {success_count}/{len(required_files)} files exist")
    return success_count == len(required_files)

def main():
    """Run all validation checks."""
    print("Validating AICrops project structure...")
    
    # Run checks
    import_ok = check_module_imports()
    dirs_ok = check_directories() 
    files_ok = check_files()
    
    print("\n" + "="*50)
    print("VALIDATION SUMMARY")
    print("="*50)
    print(f"Module imports: {'PASS' if import_ok else 'FAIL'}")
    print(f"Directory structure: {'PASS' if dirs_ok else 'FAIL'}")
    print(f"Key files: {'PASS' if files_ok else 'FAIL'}")
    
    if import_ok and dirs_ok and files_ok:
        print("\n✓ ALL CHECKS PASSED - Project structure is valid!")
        return 0
    else:
        print("\n✗ SOME CHECKS FAILED - Please review the above issues")
        return 1

if __name__ == "__main__":
    sys.exit(main())