import os
import sys

# allow metrics.py to resolve local sacrebleu.py and Rouge.py via bare import
sys.path.insert(0, os.path.dirname(__file__))
