

import os  
import sys  
from pathlib import Path  


os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  

app_dir = Path(__file__).parent  
parent_dir = app_dir.parent  
sys.path.insert(0, str(parent_dir))  
sys.path.insert(0, str(app_dir))  


from interface.ui import process_workflow  

if __name__ == "__main__":  
    process_workflow()  
