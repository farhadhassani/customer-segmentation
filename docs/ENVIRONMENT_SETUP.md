# Python Environment Setup Guide

## Current Environment Status

**Current Setup**: Using **Anaconda Base Environment**

- **Python Version**: 3.10.13
- **Python Executable**: `C:\Users\F\anaconda3\python.exe`
- **Conda Environment**: `base` (default)
- **Virtual Environment**: None detected

---

## Recommended: Create Dedicated Conda Environment

For better isolation and reproducibility, create a dedicated conda environment for this project.

### Option 1: Create from requirements.txt (Recommended)

```bash
# Create new conda environment
conda create -n customer-segmentation python=3.10 -y

# Activate environment
conda activate customer-segmentation

# Install packages
pip install -r requirements.txt
```

### Option 2: Create with conda (Faster for scientific packages)

```bash
# Create environment with key packages
conda create -n customer-segmentation python=3.10 \
    pandas>=2.0.0 \
    numpy>=1.24.0 \
    scikit-learn>=1.3.0 \
    matplotlib>=3.7.0 \
    seaborn>=0.12.0 \
    scipy>=1.10.0 \
    jupyter \
    -y

# Activate
conda activate customer-segmentation

# Install remaining packages from requirements.txt
pip install -r requirements.txt
```

### Option 3: Create environment.yml (Best Practice)

Create `environment.yml`:

```yaml
name: customer-segmentation
channels:
  - conda-forge
  - defaults
dependencies:
  - python=3.10
  - pandas>=2.0.0
  - numpy>=1.24.0
  - scikit-learn>=1.3.0
  - matplotlib>=3.7.0
  - seaborn>=0.12.0
  - scipy>=1.10.0
  - jupyter
  - pip
  - pip:
    - scikit-learn-extra>=0.3.0
    - flask>=2.3.0
    - flask-cors>=4.0.0
    - joblib>=1.3.0
    - plotly>=5.17.0
    - kneed>=0.8.0
    - openpyxl>=3.1.0
    - statsmodels>=0.14.0
    - hdbscan>=0.8.33
    - shap>=0.43.0
    - kagglehub>=0.2.0
    - scikit-uplift>=0.1.0
    - econml>=0.14.0
```

Then create environment:

```bash
conda env create -f environment.yml
conda activate customer-segmentation
```

---

## Verify Installation

After creating the environment, verify all packages:

```bash
# Activate environment
conda activate customer-segmentation

# Check Python version
python --version

# Verify key packages
python -c "import pandas, numpy, sklearn, sklearn_extra, hdbscan, shap, statsmodels; print('All packages imported successfully!')"

# Run a quick test
python -c "from src.data_loader import load_data; df = load_data(); print(f'Data loaded: {len(df)} customers')"
```

---

## For Google Colab

If running in Google Colab, install packages in the first cell:

```python
!pip install pandas>=2.0.0 numpy>=1.24.0 scikit-learn>=1.3.0 scikit-learn-extra>=0.3.0
!pip install matplotlib>=3.7.0 seaborn>=0.12.0 scipy>=1.10.0
!pip install statsmodels>=0.14.0 hdbscan>=0.8.33 shap>=0.43.0
!pip install kagglehub>=0.2.0 openpyxl>=3.1.0
!pip install scikit-uplift>=0.1.0 econml>=0.14.0
```

---

## Current Package Versions (Base Environment)

Check what's currently installed:

```bash
python -c "
import pandas as pd
import numpy as np
import sklearn
print('Current Versions:')
print(f'  pandas: {pd.__version__}')
print(f'  numpy: {np.__version__}')
print(f'  scikit-learn: {sklearn.__version__}')
"
```

---

## Troubleshooting

### If packages are missing:

```bash
# Install from requirements.txt
pip install -r requirements.txt

# Or install individually
pip install scikit-learn-extra hdbscan shap statsmodels kagglehub
```

### If conda environment creation fails:

```bash
# Update conda
conda update conda

# Try with mamba (faster)
conda install mamba -c conda-forge
mamba env create -f environment.yml
```

### For Windows-specific issues:

```powershell
# Use PowerShell
conda activate customer-segmentation
python -m pip install -r requirements.txt
```

---

## Project Requirements

See `requirements.txt` for complete list of dependencies:

- **Core ML**: pandas, numpy, scikit-learn, scikit-learn-extra
- **Visualization**: matplotlib, seaborn, plotly
- **Advanced ML**: hdbscan, statsmodels, shap
- **Data**: openpyxl (Excel), kagglehub
- **Production**: flask, joblib
- **Advanced Features**: scikit-uplift, econml

---

## Quick Start

```bash
# 1. Create and activate environment
conda create -n customer-segmentation python=3.10 -y
conda activate customer-segmentation

# 2. Install dependencies
pip install -r requirements.txt

# 3. Verify
python -c "from src.data_loader import load_data; print('Setup complete!')"

# 4. Run analysis
python run_complete_pipeline.py
```

---

**Current Status**: Using Anaconda Base Environment (Python 3.10.13)  
**Recommendation**: Create dedicated environment for better isolation

