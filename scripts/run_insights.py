"""Main entry point for business insights"""
import os, sys
project_root = os.path.dirname(os.path.abspath(__file__))
os.chdir(project_root)
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from src.business_insights import main
if __name__ == "__main__":
    main()

