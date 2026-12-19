## Learning objectives
- Run Jupyter and understand cells and the kernel

## Introduction
A notebook keeps code, graphs and notes in one file. It is excellent for experiments.

## Analogy
It is a lab notebook where the method and the result of every experiment are written side by side.

## Real-life example
A data scientist at a phone company tries three ideas for predicting customer churn in one notebook, keeping the graphs and notes beside each attempt, and then shows the notebook to the manager.

## Steps
```
pip install notebook
jupyter notebook
```
Create a new Python notebook in the browser. Press `Shift+Enter` to run a cell. Press `Esc` then `B` to add a cell below, and `M` to turn a cell into a Markdown cell.

## Code
```python
x = 5
x * 2    # the last expression of a cell is printed automatically
```

## Common mistakes
- Running cells out of order and then getting confused. Use `Kernel > Restart & Run All` to check that everything still works.
- Leaving secrets (API keys) inside a notebook.

## Key takeaways
Use notebooks to explore and experiment. Keep your final code in `.py` files.

## Practice
1. Create a new notebook and make the Matplotlib graph in it.
2. Run Restart & Run All and check that everything works.
