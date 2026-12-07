# ENTC_Team_11_FA_2026_COSC_3337
The repo of Group 1 in MATH 3337 during the 2026 fall semester at the University of Houston.

This project preprocesses the medical insurance dataset, trains a multiple linear
regression model, and compares 144 multilayer perceptron (MLP) configurations.

## Project files

- `dataset/mirichoi0218/insurance.csv` - source insurance dataset
- `Preprocessing.ipynb` - cleans data and creates the train, validation, and test splits
- `Linear_Regression.ipynb` - runs full and stepwise-AIC linear regression models
- `Scripts/ENTC_Insure_Neural_Interactive.ipynb` - interactive MLP grid search notebook
- `Scripts/ENTC_Insure_Nueral.py` - terminal and GUI version of the MLP grid search
- `prepared_data/` - generated CSV splits used by both model notebooks and the MLP script
- `logs/` - generated MLP run summaries
- `figures/Nueral Network Graphs/` - generated MLP loss and prediction plots

## Requirements

- Python 3.10 or newer
- Jupyter Notebook or VS Code with the Jupyter extension
- A desktop environment for the MLP GUI
- Tkinter support for the MLP GUI

## Setup

Open a terminal at the repository root.

### macOS and Linux

```bash
cd /path/to/ENTC_Team_11_FA_2026_COSC_3337
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name entc3337 --display-name "Python (ENTC 3337)"
```

### Windows PowerShell

```powershell
cd C:\path\to\ENTC_Team_11_FA_2026_COSC_3337
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name entc3337 --display-name "Python (ENTC 3337)"
```

If PowerShell prevents virtual-environment activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

## Run the project

Run every notebook from the repository root. In VS Code, open a notebook and select
the **Python (ENTC 3337)** kernel.

### 1. Preprocess the data

Open and run all cells in `Preprocessing.ipynb`. This cleans the source data and
creates these six files in `prepared_data/`:

- `X_train.csv`
- `X_val.csv`
- `X_test.csv`
- `y_train.csv`
- `y_val.csv`
- `y_test.csv`

The splits use a fixed seed and the six CSV files are shared by the model runs.
The preprocessing step does not need to be rerun unless the source data or
preprocessing procedure changes.

### 2. Run linear regression

Open `Linear_Regression.ipynb` and run all cells with the ENTC 3337 kernel.
The notebook requires `prepared_data/` and reports the full and stepwise-AIC
model results.

### 3. Run the MLP interactive notebook

Open `Scripts/ENTC_Insure_Neural_Interactive.ipynb` and run all cells with the
ENTC 3337 kernel. It trains 144 MLP configurations, selects the best model using
validation RMSE, evaluates it on the held-out test set, and saves plots.

### 4. Run the MLP Python GUI

From the repository root, with the virtual environment activated:

```bash
python Scripts/ENTC_Insure_Nueral.py
```

On Windows, either command is valid:

```powershell
python Scripts\ENTC_Insure_Nueral.py
py Scripts\ENTC_Insure_Nueral.py
```

The script also runs the 144-model grid search. It prints a summary in the terminal,
writes a timestamped result file to `logs/`, saves plots to
`figures/Nueral Network Graphs/`, and opens a tabbed Tkinter window. Close the GUI
window after reviewing the figures.

If Tkinter or the GUI backend is unavailable, run the MLP interactive notebook
instead. The script's current GUI requires a local desktop session; it cannot
produce an interactive window in a headless environment.

## Run notebooks from the terminal

To open the Jupyter Notebook interface:

```bash
python -m jupyter notebook
```

The browser interface lets you open `Preprocessing.ipynb`,
`Linear_Regression.ipynb`, and `Scripts/ENTC_Insure_Neural_Interactive.ipynb`.
Run cells in order and restart the kernel before rerunning a notebook if needed.

<table>
	<tr>
		<td>Name</td><td>GitHub Username</td><td>Role</td>
	</tr>
	<tr>
		<td>Elvis Noel Trujillo Chairez</td><td>Elvi5-40-NTC-TWP</td><td>Creator/Repo Owner</td>
	</tr>
    <tr>
        <td>Luis Arceo</td><td>Luis A</td><td>Collaborator</td>
    </tr>
    <tr>
        <td>Ebadur Rehman</td><td>Ebad Rehman</td><td>Collaborator</td>
    </tr>
</table>
