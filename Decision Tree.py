import pandas as pd
import numpy as np
from math import log2

data = None
tree = None

# ------------------ BASIC FUNCTIONS ------------------

def entropy(y):
    values, counts = np.unique(y, return_counts=True)
    return sum([- (counts[i]/sum(counts)) * log2(counts[i]/sum(counts)) for i in range(len(values))])

def gini(y):
    values, counts = np.unique(y, return_counts=True)
    return 1 - sum([(counts[i]/sum(counts))**2 for i in range(len(values))])

def info_gain(data, feature, target):
    total_entropy = entropy(data[target])
    values, counts = np.unique(data[feature], return_counts=True)

    weighted_entropy = sum([
        (counts[i]/sum(counts)) *
        entropy(data[data[feature] == values[i]][target])
        for i in range(len(values))
    ])

    return total_entropy - weighted_entropy

def gain_ratio(data, feature, target):
    ig = info_gain(data, feature, target)
    split_info = entropy(data[feature])
    return ig / split_info if split_info != 0 else 0

# ------------------ TREE BUILDING ------------------

def build_tree(data, features, target, method="id3"):
    # stop conditions
    if len(np.unique(data[target])) == 1:
        return np.unique(data[target])[0]

    if len(features) == 0:
        return data[target].mode()[0]

    # choose best feature
    if method == "id3":
        scores = [info_gain(data, f, target) for f in features]
    elif method == "c45":
        scores = [gain_ratio(data, f, target) for f in features]
    elif method == "cart":
        scores = [-gini(data[data[f] == v][target]) 
                  for f in features for v in np.unique(data[f])]
    else:
        raise ValueError("Invalid method")

    best_feature = features[np.argmax(scores)]

    tree = {best_feature: {}}

    for value in np.unique(data[best_feature]):
        subset = data[data[best_feature] == value]
        subtree = build_tree(subset, [f for f in features if f != best_feature], target, method)
        tree[best_feature][value] = subtree

    return tree

# ------------------ PRINT TREE ------------------

def print_tree(tree, indent=""):
    if not isinstance(tree, dict):
        print(indent + "->", tree)
        return

    for key in tree:
        print(indent + key)
        for val in tree[key]:
            print(indent + "  ", val)
            print_tree(tree[key][val], indent + "    ")

# ------------------ PREDICT ------------------

def predict(query, tree):
    if not isinstance(tree, dict):
        return tree

    root = next(iter(tree))
    value = query.get(root)

    if value in tree[root]:
        return predict(query, tree[root][value])
    else:
        return "Unknown"

# ------------------ LOAD DATA ------------------

def load_data():
    global data
    path = input("Enter CSV file path: ")
    data = pd.read_csv(path)
    print("Dataset Loaded!\n", data.head())

# ------------------ MENU ------------------

while True:
    print("\n==== DECISION TREE MENU ====")
    print("1. Load Dataset")
    print("2. Build ID3 Tree (Classification)")
    print("3. Build C4.5 Tree")
    print("4. Build CART Tree")
    print("5. Display Tree")
    print("6. Predict")
    print("7. Exit")

    choice = int(input("Enter choice: "))

    if choice == 1:
        load_data()

    elif choice in [2, 3, 4]:
        target = input("Enter target column: ")
        features = list(data.columns)
        features.remove(target)

        if choice == 2:
            method = "id3"
        elif choice == 3:
            method = "c45"
        else:
            method = "cart"

        tree = build_tree(data, features, target, method)
        print("Tree Built Successfully!")

    elif choice == 5:
        print_tree(tree)

    elif choice == 6:
        query = {}
        for col in data.columns[:-1]:
            query[col] = input(f"Enter {col}: ")
        print("Prediction:", predict(query, tree))

    elif choice == 7:
        break

    else:
        print("Invalid choice")