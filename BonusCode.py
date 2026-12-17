# 2. Define the columns you want to keep
desired_columns = ["label", "typel", "type2"]

# 3. Process each split in the DatasetDict
for split_name, ds in dataset.items():
  # Identify columns to remove
  cols_to_remove = [col for col in ds.column_names if col not in desired_columns]
  filtered_ds = ds.remove_columns(cols_to_remove)

  # Option A: Save as CSV
  filtered_ds.to_csv(f"{split_name}_filtered.csv", index=False)