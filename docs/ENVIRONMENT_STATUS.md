# Environment Status

## Current Setup

**Environment**: `customer-segmentation` (Conda)  
**Python**: 3.10.19  
**Location**: `C:\Users\F\anaconda3\envs\customer-segmentation`

## Package Versions

### Core Packages
- **pandas**: 2.3.3
- **numpy**: 1.26.4 (pinned to < 2.0 for compatibility)
- **scikit-learn**: 1.6.1 (pinned to < 1.7 for econml compatibility)
- **scikit-learn-extra**: 0.3.0

### Advanced Packages
- **hdbscan**: 0.8.40
- **shap**: 0.48.0
- **statsmodels**: 0.14.5
- **econml**: 0.16.0
- **scikit-uplift**: 0.5.1

## Known Compatibility Issues

### Resolved
- ✅ **numpy < 2.0**: Required for scikit-learn-extra binary compatibility
- ✅ **scikit-learn < 1.7**: Required for econml compatibility

### Note
- `scikit-learn-extra` requires numpy < 2.0 (binary compatibility)
- `econml` requires scikit-learn < 1.7
- All packages are now compatible

## Activation

```bash
conda activate customer-segmentation
```

## Verification

```bash
python -c "from src.clustering import main; print('OK')"
```

---

**Status**: ✅ Environment ready for use

