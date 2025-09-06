# Create subfolders
mkdir src notebooks data results

# Create top-level files
touch README.md requirements.txt .gitignore LICENSE

# Create files inside src
touch src/fdm_solver.py src/nn_model.py src/train.py src/plot_results.py src/utils.py

# Create notebook
touch notebooks/coffee_rust_demo.ipynb

# Create placeholder data files
touch data/fdm_output.csv data/nn_predictions.csv

# Create results files (placeholders)
touch results/population_dynamics.png results/trained_model.pth