# step 1 instal required libraries
# 

# step 2 extract prominant color features

# step 3
from datasets import load_dataset, Image
import albumentations as A
from PIL import Image
import os
from torchvision import transforms
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import f1_score, classification_report

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# -----------------------------------------------------------------------------------------------------------
#                                   DATASET PREPARATION
# -----------------------------------------------------------------------------------------------------------

# function to add new features (pokemon type) to dataset
def addTypeFeature(dataset):
    # Open PokemonNamesToType.csv
    pokemonCSV = pd.read_csv(
        os.path.join(script_dir, "PokemonNamesToType.csv")
    )

    # Create dictionary: Pokemon name -> types
    type_mapping = {
        row["name"]: (row["type1"], row["type2"])
        for _, row in pokemonCSV.iterrows()
    }

    # Get Pokemon names from Hugging Face ClassLabel
    pokemon_names = dataset.features["label"].names

    def map_types(example):
        # Convert numeric label into Pokemon name
        pokemon_name = pokemon_names[example["label"]]

        # Look up types using Pokemon name
        type1, type2 = type_mapping.get(
            pokemon_name, (None, None)
        )

        example["type1"] = type1
        example["type2"] = type2

        return example

    updated_dataset = dataset.map(map_types)

    return updated_dataset

# Get data on types
def get_type_distribution(data, types):
    counts = {}

    for t in types:
        counts[t] = (
            (data["type1"] == t) |
            (data["type2"] == t)
        ).sum()

    return pd.Series(counts)

# create script to open files
script_dir = os.path.dirname(os.path.abspath(__file__))

# Load the entire dataset
dataset = load_dataset("Dusduo/1stGen-Pokemon-Images")


# Getting the dataset ready ------------------------------------------------------

# Make sure we are working with a Dataset, not DatasetDict
if hasattr(dataset, "keys") and "train" in dataset:
    dataset = dataset["train"]


# Add Pokemon types --------------------------------------------------------------

dataset = addTypeFeature(dataset)

# Identify Pokemon that failed to match
hf_names = dataset.features["label"].names

pokemonCSV = pd.read_csv(
    os.path.join(script_dir, "PokemonNamesToType.csv")
)

csv_names = set(pokemonCSV["name"])

missing_names = [
    name for name in hf_names
    if name not in csv_names
]

print("Pokemon missing from CSV:", missing_names)

# Check for missing type information
missing_types = dataset.filter(
    lambda example: pd.isna(example["type1"])
)

print("Images missing type information:", len(missing_types))


# Convert metadata into a Pandas DataFrame ---------------------------------------

pokemon_data = pd.DataFrame({
    "label": dataset["label"],
    "type1": dataset["type1"],
    "type2": dataset["type2"]
})

# Get one row per Pokemon
pokemonIDs = pokemon_data.drop_duplicates(
    subset="label"
).reset_index(drop=True)


# Check Pokemon type information -------------------------------------------------

print("Unique Pokemon:", pokemonIDs["label"].nunique())

print("Unique type 1 values:",
      set(pokemonIDs["type1"].dropna()))

print("Unique type 2 values:",
      set(pokemonIDs["type2"].dropna()))



# Create multilabel binary encoding of types -------------------------------------

types = sorted(
    set(pokemonIDs["type1"].dropna()) |
    set(pokemonIDs["type2"].dropna())
)

type_labels = pd.DataFrame(index=pokemonIDs.index)

for t in types:
    type_labels[t] = (
        (pokemonIDs["type1"] == t) |
        (pokemonIDs["type2"] == t)
    ).astype(int)



# Split so some pokemon are not present in training data


# First split: 60% training, 40% remaining
split1 = MultilabelStratifiedShuffleSplit(
    n_splits=1,
    test_size=0.40,
    random_state=42
)

train_idx, remaining_idx = next(
    split1.split(pokemonIDs, type_labels)
)

train_pokemonIDs = pokemonIDs.iloc[train_idx]
remaining_pokemon = pokemonIDs.iloc[remaining_idx]

# Second split: 50% validation, 50% test
split2 = MultilabelStratifiedShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=42
)

val_idx, test_idx = next(
    split2.split(
        remaining_pokemon,
        type_labels.iloc[remaining_idx]
    )
)

val_pokemonIDs = remaining_pokemon.iloc[val_idx]
test_pokemonIDs = remaining_pokemon.iloc[test_idx]

# Get Pokemon IDs in each split
train_IDs = set(train_pokemonIDs["label"])
val_IDs = set(val_pokemonIDs["label"])
test_IDs = set(test_pokemonIDs["label"])

# Filter the original Hugging Face dataset
train_dataset = dataset.filter(
    lambda example: example["label"] in train_IDs
)

val_dataset = dataset.filter(
    lambda example: example["label"] in val_IDs
)

test_dataset = dataset.filter(
    lambda example: example["label"] in test_IDs
)

print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Test images:", len(test_dataset))

# Check for species leakage
assert train_IDs.isdisjoint(val_IDs)
assert train_IDs.isdisjoint(test_IDs)
assert val_IDs.isdisjoint(test_IDs)

print("No species leakage detected!")

# Get type distributions for each dataset
distribution = pd.DataFrame({
    "Train": get_type_distribution(train_pokemonIDs, types),
    "Validation": get_type_distribution(val_pokemonIDs, types),
    "Test": get_type_distribution(test_pokemonIDs, types)
})

print("\nPokemon Type Distribution:")
print(distribution)

# Training transformations
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# -----------------------------------------------------------------------------------------------------------
#                                   EXTRACT COLORS
# -----------------------------------------------------------------------------------------------------------

def extract_dominant_colors(image, k=3):
    # 1. Convert the Hugging Face image into a NumPy RGB array
    img = np.array(image.convert("RGB"))

    # 2. Resize to reduce computation time
    img = cv2.resize(img, (100, 100))

    # 3. Convert RGB to HSV
    img_hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    pixels = img_hsv.reshape(-1, 3).astype(np.float32)

    # 4. Use K-Means to identify the three dominant colors
    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )
    kmeans.fit(pixels)

    # 5. Sort colors from most common to least common
    counts = np.bincount(kmeans.labels_)
    sorted_indices = np.argsort(-counts)

    dominant_colors = kmeans.cluster_centers_[sorted_indices]
    proportions = counts[sorted_indices] / len(pixels)

    # 6. Combine color values and proportions
    features = np.hstack((
        dominant_colors,
        proportions.reshape(-1, 1)
    )).flatten()

    return features

# Test dominant color extraction
sample_image = train_dataset[0]["image"]

sample_features = extract_dominant_colors(sample_image)



def extract_dataset_features(dataset, cache_name):

    cache_path = os.path.join(script_dir, cache_name)

    if os.path.exists(cache_path):
        print(f"Loading cached features: {cache_name}")

        features = np.load(cache_path)
        index_path = cache_path.replace(".npy", "_indices.npy")
        valid_indices = np.load(index_path)

        return features, valid_indices

    print(f"Extracting features: {cache_name}")

    features = []
    valid_indices = []

    for i, example in enumerate(dataset):
        image = example["image"]

        try:
            color_features = extract_dominant_colors(
                image,
                k=3
            )

            # Check that every image produces exactly 12 features
            if color_features.shape != (12,):
                print(
                    f"Unexpected feature shape at image {i}: "
                    f"{color_features.shape}"
                )
                continue

            features.append(color_features)
            valid_indices.append(i)

        except Exception as e:
            print(f"Error processing image {i}: {e}")
            continue

        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{len(dataset)} images")

    features = np.array(features)
    valid_indices = np.array(valid_indices)

    np.save(cache_path, features)

    index_path = cache_path.replace(".npy", "_indices.npy")
    np.save(index_path, valid_indices)

    print(f"Saved features to {cache_name}")
    print("Final feature shape:", features.shape)
    print("Valid images:", len(valid_indices))

    return features, valid_indices



# Extract dominant colors from each dataset
# X_train, train_valid_indices = extract_dataset_features(
#     train_dataset, "X_train_colors.npy"
# )

# X_val, val_valid_indices = extract_dataset_features(
#     val_dataset, "X_val_colors.npy"
# )

# X_test, test_valid_indices = extract_dataset_features(
#     test_dataset, "X_test_colors.npy"
# )

# Training
X_train = np.load(os.path.join(script_dir, "X_train_colors.npy"))
train_valid_indices = np.load(os.path.join(script_dir, "X_train_colors_indices.npy"))

# Validation
X_val = np.load(os.path.join(script_dir, "X_val_colors.npy"))
val_valid_indices = np.load(os.path.join(script_dir, "X_val_colors_indices.npy"))

# Testing
X_test = np.load(os.path.join(script_dir, "X_test_colors.npy"))
test_valid_indices = np.load(os.path.join(script_dir, "X_test_colors_indices.npy"))

print("Training features:", X_train.shape)
# print("Validation features:", X_val.shape)
# print("Test features:", X_test.shape)

# -----------------------------------------------------------------------------------------------------------
#                                   TARGET CREATATION
# -----------------------------------------------------------------------------------------------------------

def create_targets(dataset, valid_indices, types):

    targets = []

    for i in valid_indices:
        example = dataset[int(i)]

        target = np.zeros(len(types), dtype=np.float32)

        type1 = example["type1"]
        type2 = example["type2"]

        if type1 in types:
            target[types.index(type1)] = 1.0

        if type2 in types:
            target[types.index(type2)] = 1.0

        targets.append(target)

    return np.array(targets)


y_train = create_targets(train_dataset, train_valid_indices, types)
y_val = create_targets(val_dataset, val_valid_indices, types)
y_test = create_targets(test_dataset, test_valid_indices, types)



# -----------------------------------------------------------------------------------------------------------
#                                   TRAIN RANDOM FOREST
# -----------------------------------------------------------------------------------------------------------

# Create the base Random Forest
random_forest = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

# Create multilabel classifier
model = MultiOutputClassifier(random_forest)

# Train model
print("Training Random Forest...")

model.fit(X_train, y_train)

print("Training complete!")

# -----------------------------------------------------------------------------------------------------------
#                                   EVALUATE ON VALIDATION DATA
# -----------------------------------------------------------------------------------------------------------

# Predict probabilities for each type
val_probabilities = np.column_stack([
    estimator.predict_proba(X_val)[:, 1]
    for estimator in model.estimators_
])

# Apply a universal threshold
val_predictions = (val_probabilities >= 0.5).astype(int)

# Calculate F1 scores
micro_f1 = f1_score(
    y_val, val_predictions, average="micro", zero_division=0
)

macro_f1 = f1_score(
    y_val, val_predictions, average="macro", zero_division=0
)

print(f"Validation Micro F1: {micro_f1:.4f}")
print(f"Validation Macro F1: {macro_f1:.4f}")


# -----------------------------------------------------------------------------------------------------------
#                                   EVALUATION FUNCTION
# -----------------------------------------------------------------------------------------------------------

def evaluate_color_model(
    model,
    dataset,
    X,
    valid_indices,
    types,
    split_name="test",
    threshold=0.5
):

    # --------------------------------------------------
    # 1. Get prediction probabilities for every image
    # --------------------------------------------------

    probabilities = []

    for estimator in model.estimators_:

        class_probabilities = estimator.predict_proba(X)

        # Handle cases where an estimator only learned one class
        if 1 in estimator.classes_:
            positive_index = np.where(estimator.classes_ == 1)[0][0]
            probabilities.append(
                class_probabilities[:, positive_index]
            )
        else:
            probabilities.append(np.zeros(len(X)))

    probabilities = np.column_stack(probabilities)

    # --------------------------------------------------
    # 2. Group predictions by Pokemon
    # --------------------------------------------------

    pokemon_results = {}

    for i, dataset_index in enumerate(valid_indices):

        example = dataset[int(dataset_index)]
        pokemon_id = example["label"]

        if pokemon_id not in pokemon_results:
            pokemon_results[pokemon_id] = {
                "probabilities": [],
                "actual": np.array([
                    int(example["type1"] == t or example["type2"] == t)
                    for t in types
                ])
            }

        pokemon_results[pokemon_id]["probabilities"].append(
            probabilities[i]
        )

    # --------------------------------------------------
    # 3. Average probabilities and make predictions
    # --------------------------------------------------

    all_actual = []
    all_predicted = []
    results = []

    pokemon_names = dataset.features["label"].names

    for pokemon_id, data in pokemon_results.items():

        avg_probabilities = np.mean(
            data["probabilities"],
            axis=0
        )

        # Display the highest two predicted type probabilities
        top_two = np.argsort(avg_probabilities)[-2:][::-1]

        print(
            f"{pokemon_names[pokemon_id]}: "
            f"{types[top_two[0]]} ({avg_probabilities[top_two[0]]:.3f}), "
            f"{types[top_two[1]]} ({avg_probabilities[top_two[1]]:.3f})"
        )

        actual = data["actual"]

        # Apply threshold
        predicted = (avg_probabilities >= threshold).astype(int)

        # Always predict at least one type
        if predicted.sum() == 0:
            predicted[np.argmax(avg_probabilities)] = 1

        # Predict no more than two types
        if predicted.sum() > 2:
            top_two = np.argsort(avg_probabilities)[-2:]
            predicted = np.zeros(len(types), dtype=int)
            predicted[top_two] = 1

        all_actual.append(actual)
        all_predicted.append(predicted)

        # Convert binary vectors into type names
        actual_types = [
            types[i] for i in range(len(types)) if actual[i] == 1
        ]

        predicted_types = [
            types[i] for i in range(len(types)) if predicted[i] == 1
        ]

        correct = np.array_equal(actual, predicted)

        results.append({
            "Pokemon": pokemon_names[pokemon_id],
            "Actual Types": ", ".join(actual_types),
            "Predicted Types": ", ".join(predicted_types),
            "Correct": correct
        })

    all_actual = np.array(all_actual)
    all_predicted = np.array(all_predicted)

    # --------------------------------------------------
    # 4. Calculate accuracy
    # --------------------------------------------------

    exact_accuracy = np.mean(
        np.all(all_actual == all_predicted, axis=1)
    ) * 100

    single_mask = all_actual.sum(axis=1) == 1
    dual_mask = all_actual.sum(axis=1) == 2

    single_accuracy = (
        np.mean(np.all(
            all_actual[single_mask] == all_predicted[single_mask],
            axis=1
        )) * 100
        if single_mask.any() else 0
    )

    dual_accuracy = (
        np.mean(np.all(
            all_actual[dual_mask] == all_predicted[dual_mask],
            axis=1
        )) * 100
        if dual_mask.any() else 0
    )

    micro_f1 = f1_score(
        all_actual, all_predicted,
        average="micro", zero_division=0
    )

    macro_f1 = f1_score(
        all_actual, all_predicted,
        average="macro", zero_division=0
    )

    # --------------------------------------------------
    # 5. Calculate individual type F1 scores
    # --------------------------------------------------

    type_f1 = f1_score(
        all_actual,
        all_predicted,
        average=None,
        zero_division=0
    )

    type_results = pd.DataFrame({
        "Type": types,
        "F1 Score": type_f1
    })

    # --------------------------------------------------
    # 6. Save results
    # --------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        os.path.join(script_dir, f"{split_name}_pokemon_predictions.csv"),
        index=False
    )

    type_results.to_csv(
        os.path.join(script_dir, f"{split_name}_type_f1.csv"),
        index=False
    )

    # Save accuracy summary
    with open(
        os.path.join(script_dir, f"{split_name}_accuracy_summary.txt"),
        "w"
    ) as file:

        file.write(f"Overall Exact-Match Accuracy: {exact_accuracy:.2f}%\n")
        file.write(f"Single-Type Accuracy: {single_accuracy:.2f}%\n")
        file.write(f"Dual-Type Accuracy: {dual_accuracy:.2f}%\n")
        file.write(f"Micro F1: {micro_f1:.4f}\n")
        file.write(f"Macro F1: {macro_f1:.4f}\n")

    # --------------------------------------------------
    # 7. Display results
    # --------------------------------------------------

    print(f"\n{split_name.upper()} RESULTS")
    print("--------------------------------")
    print(f"Pokémon evaluated: {len(results_df)}")
    print(f"Exact-Match Accuracy: {exact_accuracy:.2f}%")
    print(f"Single-Type Accuracy: {single_accuracy:.2f}%")
    print(f"Dual-Type Accuracy: {dual_accuracy:.2f}%")
    print(f"Micro F1: {micro_f1:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nIndividual Type F1 Scores:")
    print(type_results.to_string(index=False))

    print("\nPokémon Predictions:")
    print(results_df.to_string(index=False))

    return results_df, type_results, all_actual, all_predicted


# -----------------------------------------------------------------------------------------------------------
#                                   RUN EVALUATION
# -----------------------------------------------------------------------------------------------------------

# val_results = evaluate_color_model(
#     model,
#     val_dataset,
#     X_val,
#     val_valid_indices,
#     types,
#     split_name="validation",
#     threshold=0.5
# )

# -----------------------------------------------------------------------------------------------------------
#                                   RUN TEST EVALUATION
# -----------------------------------------------------------------------------------------------------------

test_results = evaluate_color_model(
    model,
    test_dataset,
    X_test,
    test_valid_indices,
    types,
    split_name="test",
    threshold=0.5
)

# --- Example Workflow ---
# Replace with your actual image file paths and labels (e.g., 'ripe', 'unripe', 'forest', 'desert')
# image_paths = [] 
# labels = []

# # Extract features for all images
# X = np.array([extract_dominant_colors(path, k=3) for path in image_paths])
# y = np.array(labels)

# # Split data and train the classifier
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# model = RandomForestClassifier(n_estimators=100, random_state=42)
# model.fit(X_train, y_train)

# # Predict on new images
# predictions = model.predict(X_test)
# print(f"Accuracy: {accuracy_score(y_test, predictions):.2f}")
