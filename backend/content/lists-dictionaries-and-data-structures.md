## Learning objectives
- Know the difference between lists, tuples, dictionaries and sets
- Write list comprehensions

## Introduction
Keeping data in the right container makes code cleaner and faster. Configs, results and datasets are all stored in these structures.

## Analogy
A list is a numbered line of items. A dictionary looks up a meaning from a word (key to value). A set is a bag that never holds duplicates.

## Real-life example
A weather app keeps today's hourly temperatures in a list and the user's settings in a dictionary like `{'city': 'Karachi', 'unit': 'C'}`. Training scripts keep losses in lists and settings in dictionaries.

## Code
```python
losses = [0.9, 0.5, 0.3]
config = {"lr": 0.01, "epochs": 3}
labels = set(["cat", "dog", "cat"])      # {'cat', 'dog'}
doubled = [x * 2 for x in losses]        # list comprehension
print(losses[-1], config["lr"], len(labels), doubled)
```
Line by line: `[-1]` returns the last item. `config["lr"]` looks up a value by key. A set drops duplicates. A comprehension is a short way to write a loop.

## Common mistakes
- Asking a dictionary for a missing key raises `KeyError`; use `config.get("x", default)` instead.
- Changing a list while looping over it.

## Key takeaways
Hyperparameters go in a dictionary and metrics go in a list. Almost every training script does exactly this.

## Practice
1. Update the `epochs` value in the dictionary.
2. Use a comprehension to keep only the losses smaller than 0.4.
