# Machine Learning
# Final Project
# Riley Tate and Harrison Niswander
# Generation One Pokemon Type Classifier

from datasets import load_dataset, Image as dsImage
import albumentations as A
import numpy as np
from PIL import Image
import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


# -----------------------------------------------------------------------------------------------------------
#                                   CLASSES
# -----------------------------------------------------------------------------------------------------------

class PokemonDataset(Dataset):

    def __init__(self, hf_dataset, types, transform=None, return_name=False):
        self.dataset = hf_dataset
        self.types = types
        self.transform = transform
        self.return_name = return_name

        # Get the name from the hugging face dataset
        self.pokemon_names = self.dataset.features["label"].names

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):

        example = self.dataset[index]

        # Get image
        image = example["image"].convert("RGB")

        if self.transform:
            image = self.transform(image)

        # Create binary target vector
        target = torch.zeros(len(self.types))

        type1 = example["type1"]
        type2 = example["type2"]

        if type1 in self.types:
            target[self.types.index(type1)] = 1.0

        if type2 in self.types:
            target[self.types.index(type2)] = 1.0

        # If return_name isn't false, return the pokemon's name with the image and target
        if self.return_name:
            pokemon_name = self.pokemon_names[example["label"]]
            return image, target, pokemon_name

        return image, target

# -----------------------------------------------------------------------------------------------------------
#                                   FUNCTIONS
# -----------------------------------------------------------------------------------------------------------

# Transform function explained by huggingface at 
# https://huggingface.co/docs/datasets/en/use_dataset#apply-data-augmentations
def albumentations_transforms(examples):
    # Apply Albumentations transforms
    transformed_images = []
    for image in examples["image"]:
        # Convert PIL to numpy array (OpenCV format)
        image_np = np.array(image.convert("RGB"))
        
        # Apply Albumentations transforms
        transformed_image = transform(image=image_np)["image"]
        
        # Convert back to PIL Image
        pil_image = Image.fromarray(transformed_image)
        transformed_images.append(pil_image)
    
    examples["pixel_values"] = transformed_images
    return examples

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

# -----------------------------------------------------------------------------------------------------------
#                                   CODE STARTS
# -----------------------------------------------------------------------------------------------------------


# -----------------------------------------------------------------------------------------------------------
#                                   DATASET PREPARATION
# -----------------------------------------------------------------------------------------------------------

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
#                                   CNN ARCHITECTURE
# -----------------------------------------------------------------------------------------------------------

# Create PyTorch datasets
train_data = PokemonDataset(
    train_dataset,
    types,
    transform=train_transform
)

val_data = PokemonDataset(
    val_dataset,
    types,
    transform=test_transform,
    return_name=True
)

test_data = PokemonDataset(
    test_dataset,
    types,
    transform=test_transform,
    return_name=True
)

# Create DataLoaders
train_loader = DataLoader(
    train_data,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_data,
    batch_size=32,
    shuffle=False
)

test_loader = DataLoader(
    test_data,
    batch_size=32,
    shuffle=False
)

images, labels = next(iter(train_loader))

print("Image batch shape:", images.shape)
print("Label batch shape:", labels.shape)

print("Example label:", labels[0])
print("Types:", types)

# -----------------------------------------------------------------------------------------------------------
#                                   CNN MODEL
# -----------------------------------------------------------------------------------------------------------

import torch.nn as nn
import torch.optim as optim
from torchvision import models
from torchvision.models import ResNet18_Weights

class PokemonResNet18(nn.Module):

    def __init__(self, num_types):
        super().__init__()

        self.resnet = models.resnet18(
            weights=ResNet18_Weights.DEFAULT
        )

        # Freeze the entire pretrained network
        for param in self.resnet.parameters():
            param.requires_grad = False

        # Unfreeze the final convolutional block
        for param in self.resnet.layer4.parameters():
            param.requires_grad = True

        # Replace the final classification layer
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(num_features, num_types)

    def forward(self, x):
        return self.resnet(x)


# Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Create model
model = PokemonResNet18(
    num_types=len(types)
).to(device)

print(model)
print("Using device:", device)

# -----------------------------------------------------------------------------------------------------------
#                                   LOSS AND OPTIMIZER
# -----------------------------------------------------------------------------------------------------------


# -----------------------------------------------------------------------------------------------------------
#                                   WEIGHTED LOSS FUNCTION
# -----------------------------------------------------------------------------------------------------------

# Count Pokemon with each type in training set
type_counts = np.array([
    (
        (train_pokemonIDs["type1"] == t) |
        (train_pokemonIDs["type2"] == t)
    ).sum()
    for t in types
])

# Calculate positive weights
num_train_pokemon = len(train_pokemonIDs)

pos_weights = (
    (num_train_pokemon - type_counts) /
    np.maximum(type_counts, 1)
)

# Prevent excessively large weights
pos_weights = np.minimum(pos_weights, 10.0)

# Convert to PyTorch tensor
pos_weights = torch.tensor(
    pos_weights,
    dtype=torch.float32
).to(device)

# Weighted binary cross entropy
criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weights
)

print("Type weights:")
for t, weight in zip(types, pos_weights):
    print(f"{t}: {weight.item():.2f}")


optimizer = optim.AdamW(
    [
        {
            "params": model.resnet.layer4.parameters(),
            "lr": 0.0001
        },
        {
            "params": model.resnet.fc.parameters(),
            "lr": 0.001
        }
    ],
    weight_decay=0.0001
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2
)

# criterion = nn.BCEWithLogitsLoss()

# optimizer = optim.Adam(
#     model.parameters(),
#     lr=0.001
# )

# -----------------------------------------------------------------------------------------------------------
#                                   TRAINING FUNCTION
# -----------------------------------------------------------------------------------------------------------

def train_model(model, train_loader, criterion, optimizer, device):

    model.train()

    running_loss = 0.0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    epoch_loss = running_loss / len(train_loader.dataset)

    return epoch_loss

# -----------------------------------------------------------------------------------------------------------
#                                   VALIDATION FUNCTION
# -----------------------------------------------------------------------------------------------------------

from sklearn.metrics import f1_score


from collections import defaultdict
from sklearn.metrics import f1_score

def evaluate_model(model, data_loader, criterion, device,
                   types, threshold=0.45):

    model.eval()

    running_loss = 0.0

    pokemon_results = defaultdict(lambda: {
        "probabilities": [],
        "actual_labels": []
    })

    with torch.no_grad():

        for images, labels, pokemon_names in data_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            probabilities = torch.sigmoid(outputs).cpu().numpy()
            labels = labels.cpu().numpy()

            for i, name in enumerate(pokemon_names):

                pokemon_results[name]["probabilities"].append(
                    probabilities[i]
                )

                pokemon_results[name]["actual_labels"].append(
                    labels[i]
                )

    epoch_loss = running_loss / len(data_loader.dataset)

    all_actual = []
    all_predicted = []
    results = []

    for name, data in pokemon_results.items():

        avg_probabilities = np.mean(
            data["probabilities"],
            axis=0
        )

        actual_labels = data["actual_labels"][0]

        predicted_labels = (
            avg_probabilities >= threshold
        ).astype(int)

        # At least one predicted type
        if predicted_labels.sum() == 0:
            predicted_labels[np.argmax(avg_probabilities)] = 1

        # No more than two predicted types
        if predicted_labels.sum() > 2:
            top_two = np.argsort(avg_probabilities)[-2:]

            predicted_labels = np.zeros(len(types), dtype=int)
            predicted_labels[top_two] = 1

        actual_types = [
            types[i] for i in range(len(types))
            if actual_labels[i] == 1
        ]

        predicted_types = [
            types[i] for i in range(len(types))
            if predicted_labels[i] == 1
        ]

        result = {
            "Pokemon": name,
            "Actual Types": " / ".join(actual_types),
            "Predicted Types": " / ".join(predicted_types),
            "Number of Actual Types": int(actual_labels.sum()),
            "Correct Prediction": np.array_equal(
                actual_labels,
                predicted_labels
            )
        }

        for i, pokemon_type in enumerate(types):
            result[f"{pokemon_type} Probability"] = float(
                avg_probabilities[i]
            )

        results.append(result)

        all_actual.append(actual_labels)
        all_predicted.append(predicted_labels)

    all_actual = np.array(all_actual)
    all_predicted = np.array(all_predicted)

    micro_f1 = f1_score(
        all_actual,
        all_predicted,
        average="micro",
        zero_division=0
    )

    macro_f1 = f1_score(
        all_actual,
        all_predicted,
        average="macro",
        zero_division=0
    )

    results_df = pd.DataFrame(results)

    return (
        epoch_loss,
        micro_f1,
        macro_f1,
        results_df,
        all_actual,
        all_predicted
    )

# -----------------------------------------------------------------------------------------------------------
#                                   TRAINING LOOP
# -----------------------------------------------------------------------------------------------------------

num_epochs = 10

best_val_f1 = -1.0

train_losses = []
val_losses = []
val_f1_scores = []

best_micro_f1 = 0
best_macro_f1 = 0
best_micro_epoch = 0
best_macro_epoch = 0

for epoch in range(num_epochs):

    # Train
    model.train()

    # Keep the frozen pretrained backbone in evaluation mode
    #model.resnet.eval()

    train_loss = train_model(
        model,
        train_loader,
        criterion,
        optimizer,
        device
    )

    # Validate
    (
        val_loss,
        micro_f1,
        macro_f1,
        _,
        _,
        _
    ) = evaluate_model(
        model,
        val_loader,
        criterion,
        device,
        types,
        threshold=0.45
    )

    # Save model with the best validation Micro F1
    if micro_f1 > best_micro_f1:
        best_micro_f1 = micro_f1
        best_micro_epoch = epoch
        torch.save(model.state_dict(), "best_micro_model.pth")

    # Save model with the best validation Macro F1
    if macro_f1 > best_macro_f1:
        best_macro_f1 = macro_f1
        best_macro_epoch = epoch
        torch.save(model.state_dict(), "best_macro_model.pth")

    scheduler.step(val_loss)

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    val_f1_scores.append(macro_f1)

    print(
        f"Epoch [{epoch + 1}/{num_epochs}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Micro F1: {micro_f1:.4f} | "
        f"Macro F1: {macro_f1:.4f}"
    )

    # Save best model
    if macro_f1 > best_val_f1:

        best_val_f1 = macro_f1

        torch.save(
            model.state_dict(),
            "best_pokemon_resnet18.pth"
        )

print("\nTraining complete!")
print("Best validation Macro F1:", best_val_f1)

print(f"Best Micro F1: {best_micro_f1:.4f} at epoch {best_micro_epoch}")
print(f"Best Macro F1: {best_macro_f1:.4f} at epoch {best_macro_epoch}")


model.load_state_dict(
    torch.load(
        "best_pokemon_resnet18.pth",
        map_location=device
    )
)

# (
#     val_loss,
#     micro_f1,
#     macro_f1,
#     val_results_df,
#     val_actual,
#     val_predicted
# ) = evaluate_model(
#     model,
#     val_loader,
#     criterion,
#     device,
#     types,
#     threshold=0.45
# )



# print("\nBest Model Validation Results")
# print("Micro F1:", micro_f1)
# print("Macro F1:", macro_f1)

# -----------------------------------------------------------------------------------------------------------
#                                   TESTING FUNCTION
# -----------------------------------------------------------------------------------------------------------

from collections import defaultdict
from sklearn.metrics import (
    f1_score,
    precision_recall_fscore_support
)


optimized_thresholds = {
    "bug": 0.35,
    "dragon": 0.10,
    "electric": 0.35,
    "fighting": 0.60,
    "fire": 0.70,
    "flying": 0.35,
    "ghost": 0.20,
    "grass": 0.75,
    "ground": 0.60,
    "ice": 0.25,
    "normal": 0.35,
    "poison": 0.30,
    "psychic": 0.45,
    "rock": 0.40,
    "water": 0.50
}

def test_model(model, test_loader, types, device, threshold=0.45):

    model.eval()

    # Store predictions grouped by Pokemon
    pokemon_results = defaultdict(lambda: {
        "probabilities": [],
        "actual_labels": []
    })

    with torch.no_grad():

        for images, labels, pokemon_names in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            # Get model predictions
            outputs = model(images)

            # Convert logits to probabilities
            probabilities = torch.sigmoid(outputs)

            # Move results to CPU
            probabilities = probabilities.cpu().numpy()
            labels = labels.cpu().numpy()

            # Group predictions by Pokemon
            for i, name in enumerate(pokemon_names):

                pokemon_results[name]["probabilities"].append(
                    probabilities[i]
                )

                pokemon_results[name]["actual_labels"].append(
                    labels[i]
                )

    # Store final results for each Pokemon
    results = []

    all_actual = []
    all_predicted = []

    for name, data in pokemon_results.items():

        # Average predictions across all images of this Pokemon
        avg_probabilities = np.mean(
            data["probabilities"],
            axis=0
        )

        # Get actual labels
        actual_labels = data["actual_labels"][0]

        # Confirm all images have the same actual types
        assert all(
            np.array_equal(actual_labels, labels)
            for labels in data["actual_labels"]
        )

        # Convert probabilities into predictions
        predicted_labels = (
            avg_probabilities >= 0.45
        ).astype(int)

        # Ensure every Pokemon has at least one predicted type
        if predicted_labels.sum() == 0:
            highest_prob_index = np.argmax(avg_probabilities)
            predicted_labels[highest_prob_index] = 1

        # Limit predictions to a maximum of two types
        if predicted_labels.sum() > 2:
            top_two_indices = np.argsort(avg_probabilities)[-2:]

            predicted_labels = np.zeros(len(types), dtype=int)
            predicted_labels[top_two_indices] = 1

        # Get actual and predicted type names
        actual_types = [
            types[i]
            for i in range(len(types))
            if actual_labels[i] == 1
        ]

        predicted_types = [
            types[i]
            for i in range(len(types))
            if predicted_labels[i] == 1
        ]

        # Determine if the complete type prediction is correct
        correct = np.array_equal(
            actual_labels,
            predicted_labels
        )

        # Store results
        result = {
            "Pokemon": name,
            "Actual Types": " / ".join(actual_types),
            "Predicted Types": " / ".join(predicted_types),
            "Number of Actual Types": int(actual_labels.sum()),
            "Correct Prediction": correct
        }

        # Include probability for each type
        for i, pokemon_type in enumerate(types):
            result[f"{pokemon_type} Probability"] = round(
                float(avg_probabilities[i]), 4
            )

        results.append(result)

        all_actual.append(actual_labels)
        all_predicted.append(predicted_labels)

    # Convert predictions into arrays
    all_actual = np.array(all_actual)
    all_predicted = np.array(all_predicted)

    # Create results DataFrame
    results_df = pd.DataFrame(results)

    return results_df, all_actual, all_predicted


# -----------------------------------------------------------------------------------------------------------
#                                   RUN TESTING
# -----------------------------------------------------------------------------------------------------------




# Get validation predictions and probabilities
# val_results_df, val_actual, val_predicted, val_loss, micro_f1, macro_f1 = evaluate_model(
#     model,
#     val_loader,
#     criterion,
#     device,
#     types,
#     threshold=0.45
# )



# Run testing
results_df, all_actual, all_predicted = test_model(
    model,
    test_loader,
    types,
    device,
    threshold=0.45
)

# Save Pokemon predictions to CSV
results_df.to_csv(
    "pokemon_test_predictions.csv",
    index=False
)

print("Test predictions saved!")
print("Total Pokemon tested:", len(results_df))


# Generate confusion matrices for each Pokémon type
fig, axes = plt.subplots(3, 5, figsize=(15, 10))
axes = axes.flatten()

for i, pokemon_type in enumerate(types):
    cm = confusion_matrix(
        all_actual[:, i],
        all_predicted[:, i],
        labels=[0, 1]
    )

    axes[i].imshow(cm, cmap="Blues")

    axes[i].set_title(pokemon_type)
    axes[i].set_xlabel("Predicted")
    axes[i].set_ylabel("Actual")

    # Add values inside each cell
    for row in range(2):
        for col in range(2):
            axes[i].text(
                col, row, cm[row, col],
                ha="center",
                va="center",
                fontsize=12
            )

    axes[i].set_xticks([0, 1])
    axes[i].set_yticks([0, 1])
    axes[i].set_xticklabels(["No", "Yes"])
    axes[i].set_yticklabels(["No", "Yes"])

plt.tight_layout()
plt.show()


# Display results
print(results_df[
    [
        "Pokemon",
        "Actual Types",
        "Predicted Types",
        "Correct Prediction"
    ]
].to_string(index=False))


# -----------------------------------------------------------------------------------------------------------
#                                   RESULTS
# -----------------------------------------------------------------------------------------------------------


# Extract probabilities
test_probabilities = results_df[
    [f"{t} Probability" for t in types]
].to_numpy()

# Examine predicted probabilities

test_probability_columns = [
    f"{t} Probability" for t in types
]

test_probabilities = results_df[
    test_probability_columns
]

print("\nPREDICTED PROBABILITY DISTRIBUTION")
print(test_probabilities.describe())

print("\nHighest probability for each Pokemon:")

print(
    test_probabilities.max(axis=1).describe()
)

print("\nNumber of Pokemon with maximum probability above:")

for threshold in [0.1, 0.2, 0.3, 0.4, 0.5]:
    count = (
        test_probabilities.max(axis=1) >= threshold
    ).sum()

    print(f"{threshold}: {count}")



import numpy as np
from sklearn.metrics import f1_score

# Get validation probabilities
test_probabilities = results_df[
    [f"{t} Probability" for t in types]
].to_numpy()

# Start with 0.45 for every type
# best_thresholds = np.full(len(types), 0.45)

# Apply thresholds and your existing prediction rules
def make_predictions(probabilities, thresholds):
    predictions = (probabilities >= thresholds).astype(int)

    for i in range(len(predictions)):
        # If no type passes its threshold, select the highest probability
        if predictions[i].sum() == 0:
            predictions[i, np.argmax(probabilities[i])] = 1

        # If more than two types pass, keep the two highest probabilities
        elif predictions[i].sum() > 2:
            top_two = np.argsort(probabilities[i])[-2:]
            predictions[i] = 0
            predictions[i, top_two] = 1

    return predictions


# # Optimize each type's threshold
# threshold_options = np.arange(0.10, 0.81, 0.05)

# for iteration in range(3):
#     for i, pokemon_type in enumerate(types):
#         best_score = -1
#         best_threshold = best_thresholds[i]

#         for threshold in threshold_options:
#             test_thresholds = best_thresholds.copy()
#             test_thresholds[i] = threshold

#             predictions = make_predictions(
#                 all_predicted,
#                 test_thresholds
#             )

#             score = f1_score(
#                 all_actual,
#                 predictions,
#                 average="macro",
#                 zero_division=0
#             )

#             if score > best_score:
#                 best_score = score
#                 best_threshold = threshold

#         best_thresholds[i] = best_threshold


# # Display optimized thresholds
# print("\nOptimized thresholds:")

# for pokemon_type, threshold in zip(types, best_thresholds):
#     print(f"{pokemon_type}: {threshold:.2f}")


# Evaluate final predictions
# final_predictions = make_predictions(
#     all_probabilities,
#     best_thresholds
# )

final_micro = f1_score(
    all_actual,
    all_predicted,
    average="micro",
    zero_division=0
)

final_macro = f1_score(
    all_actual,
    all_predicted,
    average="macro",
    zero_division=0
)

print("\nPer-Type Threshold Results:")
print(f"Micro F1: {final_micro:.4f}")
print(f"Macro F1: {final_macro:.4f}")


# # Test different thresholds
# thresholds = np.arange(0.05, 0.81, 0.05)

# threshold_results = []

# for threshold in thresholds:

#     # Recalculate predictions using the same rules
#     predictions = []

#     for probabilities in val_probabilities.to_numpy():

#         predicted_labels = (
#             probabilities >= threshold
#         ).astype(int)

#         # Ensure at least one predicted type
#         if predicted_labels.sum() == 0:
#             predicted_labels[np.argmax(probabilities)] = 1

#         # Limit to two predicted types
#         if predicted_labels.sum() > 2:
#             top_two = np.argsort(probabilities)[-2:]

#             predicted_labels = np.zeros(len(types), dtype=int)
#             predicted_labels[top_two] = 1

#         predictions.append(predicted_labels)

    # predictions = np.array(predictions)

    # macro = f1_score(
    #     val_actual,
    #     predictions,
    #     average="macro",
    #     zero_division=0
    # )

    # micro = f1_score(
    #     val_actual,
    #     predictions,
    #     average="micro",
    #     zero_division=0
    # )

    # threshold_results.append({
    #     "Threshold": threshold,
    #     "Macro F1": macro,
    #     "Micro F1": micro
    # })

# threshold_df = pd.DataFrame(threshold_results)

# print(threshold_df.to_string(index=False))

# best_index = threshold_df["Macro F1"].idxmax()

# print("\nBest threshold:")
# print(threshold_df.loc[best_index])


# import matplotlib.pyplot as plt

# plt.plot(
#     threshold_df["Threshold"],
#     threshold_df["Macro F1"],
#     marker="o",
#     label="Macro F1"
# )

# plt.plot(
#     threshold_df["Threshold"],
#     threshold_df["Micro F1"],
#     marker="o",
#     label="Micro F1"
# )

# plt.xlabel("Classification Threshold")
# plt.ylabel("F1 Score")
# plt.title("F1 Score vs Classification Threshold")

# plt.legend()
# plt.grid()
# plt.show()



# Load best model ----------------------------------------------------------------------
# model.load_state_dict(
#     torch.load(
#         "best_pokemon_resnet.pth",
#         map_location=device
#     )
# )

# model.eval()



# -----------------------------------------------------------------------------------------------------------
#                                   ACCURACY ANALYSIS
# -----------------------------------------------------------------------------------------------------------

# Overall accuracy
overall_accuracy = results_df["Correct Prediction"].mean()

# Separate single-type and dual-type Pokemon
single_type = results_df[
    results_df["Number of Actual Types"] == 1
]

dual_type = results_df[
    results_df["Number of Actual Types"] == 2
]

# Calculate accuracy
single_accuracy = single_type["Correct Prediction"].mean()

dual_accuracy = dual_type["Correct Prediction"].mean()

# Display results
print("\nPOKEMON TYPE CLASSIFICATION ACCURACY")
print("-------------------------------------------")

print(f"Overall Accuracy: {overall_accuracy:.4f}")
print(f"Overall Accuracy (%): {overall_accuracy * 100:.2f}%")

print("\nSingle-Type Pokemon:")
print(f"Total: {len(single_type)}")
print(f"Accuracy: {single_accuracy:.4f}")
print(f"Accuracy (%): {single_accuracy * 100:.2f}%")

print("\nDual-Type Pokemon:")
print(f"Total: {len(dual_type)}")
print(f"Accuracy: {dual_accuracy:.4f}")
print(f"Accuracy (%): {dual_accuracy * 100:.2f}%")


# -----------------------------------------------------------------------------------------------------------
#                                   INDIVIDUAL TYPE F1 SCORES
# -----------------------------------------------------------------------------------------------------------

precision, recall, f1, support = precision_recall_fscore_support( #CHANGED THIS!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! all_actual -> val_actual -> final_predictions
    all_actual,
    all_predicted,
    average=None,
    zero_division=0
)

# Create DataFrame
type_metrics = pd.DataFrame({
    "Type": types,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "Support": support
})

# Sort by F1 score
type_metrics = type_metrics.sort_values(
    by="F1 Score",
    ascending=False
)

# Display results
print("\nINDIVIDUAL POKEMON TYPE PERFORMANCE")
print("-------------------------------------------")

print(type_metrics.to_string(index=False))

# Save results
type_metrics.to_csv(
    "pokemon_type_f1_scores.csv",
    index=False
)


# -----------------------------------------------------------------------------------------------------------
#                                   OVERALL F1 SCORES
# -----------------------------------------------------------------------------------------------------------

micro_f1 = f1_score( #----------------------------------------------------val & all --------------------
    all_actual,
    all_predicted,
    average="micro",
    zero_division=0
)

macro_f1 = f1_score( # -------------------------------------------------- val & all ---------------------------
    all_actual,
    all_predicted,
    average="macro",
    zero_division=0
)

print("\nOVERALL F1 SCORES")
print("-------------------------------------------")
print(f"Micro F1: {micro_f1:.4f}")
print(f"Macro F1: {macro_f1:.4f}")
