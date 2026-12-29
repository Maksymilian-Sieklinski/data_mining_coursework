"""Loads the functions and classes of Meyer's notebook unchanged, without running its experiments.
Only the training file is read. The path to the data folder is the only difference."""
import ast, json, warnings
from pathlib import Path
warnings.filterwarnings('ignore')
HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE.parents[1] / 'meyer_solution' / 'meyer_code.ipynb'
DATA_FOLDER = HERE.parents[2] / 'Dataset'
CONSTANTS = {'SEED', 'CLASSES', 'DEVICE', 'DIED', 'HOSPICE', 'DIAGNOSES', 'DIAGNOSIS_GROUPS', 'OTHER_DRUGS', 'X', 'y', 'FOLDS'}
SKIP = {'load', 'saved'}

def load(name):
    assert 'test' not in name
    return pd.read_csv(DATA_FOLDER / name, na_values='?', keep_default_na=False, low_memory=False)

def keep(node):
    if isinstance(node, (ast.Import, ast.ImportFrom)): return 'matplotlib' not in ast.unparse(node)     # nothing is drawn here
    if isinstance(node, ast.ClassDef): return True
    if isinstance(node, ast.FunctionDef): return node.name not in SKIP
    if isinstance(node, ast.Assign):
        return {n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)} <= CONSTANTS
    return False

import pandas as pd
BLUE = AMBER = RED = INK = GREY = None     # plotting colours, used only as default values
train = load('diabetic_data_training.csv')
for cell in json.load(open(NOTEBOOK))['cells']:
    if cell['cell_type'] == 'code':
        for node in ast.parse(''.join(cell['source'])).body:
            if keep(node):
                exec(compile(ast.Module([node], []), str(NOTEBOOK), 'exec'), globals())
